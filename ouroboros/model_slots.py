"""Tells which model, account, window and processing tier each role uses, and the order of fallbacks.

``MODEL_ROLE_SETTINGS`` owns the slots. Live bindings follow ``route_choice``,
including an explicitly empty fallback chain. Old slot names migrate on read.
Imported by both ``provider_models`` and ``config``, so this module reads no settings file itself.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import logging
import re
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import AbstractSet, Mapping

from ouroboros.settings_defaults import SETTINGS_DEFAULTS
from ouroboros.settings_integrity import runtime_setting


log = logging.getLogger(__name__)
MODEL_ACCOUNTS_KEY = "OUROBOROS_MODEL_ACCOUNTS"
MODEL_CONTEXT_WINDOWS_KEY = "OUROBOROS_MODEL_CONTEXT_WINDOWS"
PROCESSING_PREFERENCE_KEY = "OUROBOROS_PROCESSING_PREFERENCE"
MODEL_PROCESSING_PREFERENCES_KEY = "OUROBOROS_MODEL_PROCESSING_PREFERENCES"
MODEL_ROLE_OPTION_KEYS = (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_PROCESSING_PREFERENCES_KEY)
PROCESSING_PREFERENCES = ("standard", "fast", "economy")  # independently configured rows and legacy env fallback
# Main's role option and the tiers carried by rooms, work and calls also accept Ultrafast.
CALL_TIERS = (*PROCESSING_PREFERENCES, "ultrafast")
ACCELERATED_TIERS = ("fast", "ultrafast")  # paid acceleration: asked only where it was chosen (``tier_on_route``)
MODEL_ROLE_SETTINGS = {
    "main": "OUROBOROS_MODEL",
    "light": "OUROBOROS_MODEL_LIGHT",
    "safety": "OUROBOROS_MODEL_SAFETY",
    "vision": "OUROBOROS_MODEL_VISION",
    "consciousness": "OUROBOROS_MODEL_CONSCIOUSNESS",
    "deep_review": "OUROBOROS_MODEL_DEEP_SELF_REVIEW",
    "websearch": "OUROBOROS_WEBSEARCH_MODEL",
    "fallback": "OUROBOROS_MODEL_FALLBACKS",
}
# Empty single-model roles and the role whose route they follow when blank
# (``route_choice.model_role_slot_override``). ``main``, ``fallback``, ``websearch``,
# ``lead``, ``subagent:*`` and ``reviewer:*`` do not follow another role here.
ROLE_FOLLOWS: dict[str, str] = {
    "light": "main",
    "vision": "main",
    "consciousness": "main",
    "safety": "light",
}
_ENV_RETIRED_PROCESSING_WARNED = False


def normalize_processing_preference(value: object) -> str:
    """Validate the global default or an independently configured row's preference."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Processing preference must be a string")
    result = value.strip().lower()
    if result and result not in PROCESSING_PREFERENCES:
        raise ValueError("Processing preference must be standard, fast, economy, or empty to inherit")
    return result


def normalize_call_tier(value: object) -> str:
    """Validate Main's own tier or a tier carried by a room, work, helper snapshot or call."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("A processing tier must be a string")
    result = value.strip().lower()
    if result and result not in CALL_TIERS:
        raise ValueError("A processing tier must be standard, fast, economy, ultrafast, or empty for Default")
    return result


def tier_on_route(tier: str, place: object, route: object, *, portable: bool = True) -> str:
    """``tier`` as a send on ``route`` asks it, else ``""``; accelerated tiers stay on their payment source."""
    if not tier or route is None or (portable and tier not in ACCELERATED_TIERS):
        return tier
    from ouroboros.provider_models import same_payment_source

    chosen, acting = (said() if callable(said) else said for said in (place, route))
    return tier if same_payment_source(chosen, acting) else ""


def valid_processing_revision(revision: object, tier: str, place: tuple | list) -> bool:
    """Validate even expired evidence. Only Fast accepts a generation witness."""
    from ouroboros.provider_connections import api_connection_for_model, connection_account_matches

    if len(place) != 2 or not isinstance(revision, str):
        return False
    if connection_account_matches(revision, *place):
        return True
    if tier != "fast":
        return False
    name = api_connection_for_model(*place)
    return bool(name and re.fullmatch(rf"proc:[0-9a-f]{{12}}:{re.escape(name)}:(?:env|document:\d+:\d+:\d+)", revision))


def _current_revision(model: str, tier: str, revision: str | None) -> bool:
    from ouroboros.provider_connections import (
        connection_account_matches, live_connection_account, live_processing_revision, processing_revision,
    )

    if isinstance(revision, str) and revision.startswith("proc:"):
        return tier == "fast" and revision == live_processing_revision(model)
    if not connection_account_matches(revision, model, False):
        return False
    account = live_connection_account(model)
    return revision == processing_revision(account)


def captured_tier(tier: str, place: tuple | list | None, route: object, connection: str | None = None, *,
                  recipient: str | None = None, settings: Mapping | None = None) -> str:
    """Resolve a stored choice against the payer now using that name."""
    active = tier_on_route(tier, place, route)
    if route is not None and active in ACCELERATED_TIERS and place:
        from ouroboros.provider_connections import api_connection_for_model
        from ouroboros.provider_models import payment_source

        source = payment_source(*place)
        if source and source[0] == "claudexor" and source[1]:
            from ouroboros.remote_placement import processing_recipient

            return active if recipient and recipient == processing_recipient(source[1], settings=settings) else ""
        if api_connection_for_model(*place) and not _current_revision(place[0], tier, connection):
            return ""
    return active


def normalize_model_role_options(key: str, raw: object) -> tuple[dict, str]:
    """Validate role-owned options (Auto account/window, inherit/standard processing, ordered fallback arrays)."""
    if key not in MODEL_ROLE_OPTION_KEYS:
        raise ValueError(f"Unknown model role option: {key}")
    if raw is None or raw == "":
        raw = {}
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{key} must be a JSON object") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{key} must be a JSON object")
    unknown_roles = [ascii(role) for role in raw if role not in MODEL_ROLE_SETTINGS]
    if unknown_roles:
        raise ValueError(
            f"{key}: unknown model role(s): {', '.join(unknown_roles)}. "
            f"Supported roles: {', '.join(MODEL_ROLE_SETTINGS)}. "
            "Check the role spelling or use a compatible application version; "
            "do not reset your settings. Packaged startup recovery: "
            "docs/DEPLOYMENT.md#unknown-model-role-at-startup"
        )
    def value(item: object) -> str | int:
        if key == MODEL_PROCESSING_PREFERENCES_KEY:
            return normalize_processing_preference(item)
        if key == MODEL_ACCOUNTS_KEY:
            if not isinstance(item, str):
                raise ValueError(f"{key}: an account must be a profile name or an empty Auto value")
            return item.strip()
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            raise ValueError(f"{key}: a context window must be a nonnegative integer")
        return item
    parsed = {}
    for role, option in raw.items():
        if role == "fallback":
            if not isinstance(option, list):
                raise ValueError(f"{key}: fallback must be an ordered array")
            parsed[role] = [value(item) for item in option]
        elif key == MODEL_PROCESSING_PREFERENCES_KEY and role == "main":
            parsed[role] = normalize_call_tier(option)
        else:
            parsed[role] = value(option)
    return parsed, json.dumps(parsed, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def role_tier_document(document, *, for_disk: bool = False, legacy=None, keep=()):
    """A declaration is not its payer proof. Older readers interpret null as Default.

    Only a present null can take its matching declaration back: a removed entry
    or an older writer's explicit Default must never revive one. Bound chat
    choices have their own storage spelling.
    """
    marker = "_role_acceleration"
    if not isinstance(document, dict) or (not for_disk and marker not in document):
        return document
    from ouroboros.safety_config import SAFETY_RECHECK_PROCESSING_KEY

    result = dict(document)
    saved = result.pop(marker, None)
    hidden = {}

    def translate(role, value, old):
        choice = saved.get(role) if value is None and isinstance(saved, dict) else value
        tier = choice.strip().lower() if isinstance(choice, str) else ""
        if tier != "fast" and not (role == "main" and tier == "ultrafast"):
            return value
        if for_disk:
            if role in keep and old == value:
                return value
            hidden[role] = tier
            return None
        return tier

    legacy = legacy or {}
    for key, role in ((SAFETY_RECHECK_PROCESSING_KEY, "safety_recheck"),
                      (PROCESSING_PREFERENCE_KEY, "legacy"), ("OUROBOROS_MAIN_CHAT_PROCESSING", "main_chat")):
        if key in result:
            result[key] = translate(role, result[key], legacy.get(key))
    key = MODEL_PROCESSING_PREFERENCES_KEY
    raw = result.get(key)
    try:
        rows = json.loads(raw) if isinstance(raw, str) and raw else raw
    except ValueError:
        rows = None  # preserve malformed input for the ordinary role validator
    if isinstance(rows, dict):
        try:
            old_rows = normalize_model_role_options(key, legacy.get(key))[0] if keep else {}
        except ValueError:
            old_rows = {}
        old_fallbacks = old_rows.get("fallback", [])
        choices = dict(rows)
        for role, value in rows.items():
            if role == "fallback" and isinstance(value, list):
                choices[role] = [translate(f"fallback:{i}", item, old_fallbacks[i] if i < len(old_fallbacks) else None)
                                 for i, item in enumerate(value)]
            elif role in MODEL_ROLE_SETTINGS:
                choices[role] = translate(role, value, old_rows.get(role))
        if choices != rows:
            result[key] = (json.dumps(choices, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
                           if isinstance(raw, str) else choices)
    if hidden:
        result[marker] = dict(sorted(hidden.items()))
    return result


def processing_tiers(settings: dict, route: tuple | None = None) -> dict:
    """Show only what Main could request. The retired global default stays blank on the wire."""
    try:
        model, local = route or _configured_option_route("main", settings)
        main, _ = model_role_option_with_owner(MODEL_PROCESSING_PREFERENCES_KEY, "main", settings=settings,
                                               model=model, use_local=local, options={})
    except ValueError:
        main = ""
    return {"main": main, "default": ""}


def model_role_option(key: str, role: str, *, settings: dict | None = None, model: str | None = None,
                      use_local: bool | None = None) -> str | int:
    """Read the declaration alone; no account's catalog evidence is used here."""
    return model_role_option_with_owner(key, role, settings=settings, model=model, use_local=use_local)[0]


def model_role_option_with_owner(key: str, role: str, *, settings: dict | None = None, model: str | None = None,
                                 use_local: bool | None = None, options: dict | None = None) -> tuple[str | int, str]:
    """Read the option and its owning role. With a send route, refuse a pin on another subscription
    source or engine. API/local routes have no subscription pins; a window from another subscription reads Auto.
    Inherited tiers and windows apply only on the owning role's physical route, a role's own Fast on its payment source."""
    from ouroboros.route_choice import live_route_scope

    with live_route_scope() if settings is None else nullcontext():
        value, owner = _authored_role_option_with_owner(key, role, settings=settings)
        if (model is not None and value and owner != role
                and key in (MODEL_PROCESSING_PREFERENCES_KEY, MODEL_CONTEXT_WINDOWS_KEY)):
            if str(model).strip() and not _same_physical_route(owner, str(model), use_local, settings):
                return ("" if key == MODEL_PROCESSING_PREFERENCES_KEY else 0), role
        if key == MODEL_PROCESSING_PREFERENCES_KEY and model is not None:
            value = _row_tier_on_route(owner, str(value), (model, use_local), settings=settings, options=options)
        if model is None or key == MODEL_PROCESSING_PREFERENCES_KEY or not value:
            return value, owner
        from ouroboros.provider_models import parse_model_route, subscription_binding_mismatch

        actual = parse_model_route(model, use_local=use_local)
        configured, local = _configured_option_route(owner, settings)
        declared = parse_model_route(configured, use_local=local)
        if key == MODEL_ACCOUNTS_KEY:
            if actual.kind != "claudexor":
                return "", role
            if reason := subscription_binding_mismatch(actual, declared):
                from ouroboros.llm_attempt import ConnectionUnavailable

                raise ConnectionUnavailable(model[:120], reason)
        elif "claudexor" in (actual.kind, declared.kind) and subscription_binding_mismatch(actual, declared):
            return 0, role
        return value, owner


def _configured_option_route(role: str, settings: dict | None) -> tuple[str, bool]:
    """A chain entry uses its own configured route; a single slot uses the route it follows."""
    from ouroboros.route_choice import box_checked, following_route

    def read(key: str) -> str:
        default = SETTINGS_DEFAULTS.get(key, "")
        return str((settings.get(key, default) if settings is not None else runtime_setting(key, default)) or "").strip()

    family, separator, position = role.partition(":")
    if family == "safety_recheck":
        from ouroboros.safety_config import SAFETY_RECHECK_MODEL_KEY

        model = read(SAFETY_RECHECK_MODEL_KEY)
        return model.removesuffix(" (local)"), model.endswith(" (local)")
    if family == "websearch":
        from ouroboros.search_routes import resolve_web_search_route

        return resolve_web_search_route(settings=settings, primary_only=True).get("primary", ""), False
    if family == "fallback" and separator:
        chain = _parse_model_list(read("OUROBOROS_MODEL_FALLBACKS")) if settings is not None else parse_fallback_chain()
        index = int(position) if position.isdigit() else -1
        model = chain[index] if 0 <= index < len(chain) else ""
        local = box_checked(read("USE_LOCAL_FALLBACK"), typed=settings is None)
        return (model, local) if model else ("", False)
    if family not in MODEL_ROLE_SETTINGS or (family == "deep_review" and not read(MODEL_ROLE_SETTINGS[family])):
        return "", False
    return following_route(family) if settings is None else following_route(family, read=settings.get)


def fast_roles(settings: Mapping) -> set[str]:
    """Only direct declarations. Inheritance always consults the declaring row's choice."""
    from ouroboros.safety_config import SAFETY_RECHECK_PROCESSING_KEY

    key = MODEL_PROCESSING_PREFERENCES_KEY
    tiers = normalize_model_role_options(key, settings.get(key))[0]
    roles = {role for role, tier in tiers.items() if tier == "fast"}
    roles.update(f"fallback:{i}" for i, tier in enumerate(tiers.get("fallback", [])) if tier == "fast")
    if settings.get(SAFETY_RECHECK_PROCESSING_KEY) == "fast":
        roles.add("safety_recheck")
    return roles


def launch_fast_roles(document: Mapping, environ: Mapping | None = None, *, tier: str = "fast") -> set[str]:
    """Operator declarations only where a saved choice leaves room for them, including partial role maps."""
    from ouroboros.safety_config import SAFETY_RECHECK_PROCESSING_KEY as second
    from ouroboros.settings_integrity import skill_environ
    from ouroboros.settings_launch_inputs import has_role_map_layer

    key, launch = MODEL_PROCESSING_PREFERENCES_KEY, skill_environ() if environ is None else environ
    if not (launch.get(key) or (tier == "fast" and launch.get(second))):
        return set()
    try:
        saved = normalize_model_role_options(key, document.get(key))[0]
        raw = launch.get(key) if key not in document or has_role_map_layer(document, key) else ""
        rows = ({"main"} if normalize_model_role_options(key, raw)[0].get("main") == "ultrafast" else set()
                ) if tier == "ultrafast" else fast_roles({key: raw, second: launch.get(second) if second not in document else ""})
    except ValueError:
        return set()
    return {role for role in rows if role.partition(":")[0] not in saved}


def _witnessed_payer(proof: list | None) -> list:
    """A choice id distinguishes saves. An echoed launch row still depends on the operator's input."""
    if not proof:
        return []
    if proof[0].startswith("launch:"):
        if proof[0].removeprefix("launch:") not in launch_fast_roles({}):
            return []
        return proof[1:]
    return proof[1:] if proof[0].startswith("choice:") else proof


FAST_BIND_PREFIX = "choice:bind:"


def fast_bind_target(role: str, settings: Mapping) -> tuple | None:
    """A direct subscription assignment. A fallback position depends on the ordered list, including repeats."""
    from ouroboros.provider_models import parse_claudexor_model, payment_source

    family = role.partition(":")[0]
    key = MODEL_ROLE_SETTINGS.get(family)
    if not key or family in ("websearch", "deep_review"):
        return None
    route = settings.get(key)
    if not isinstance(route, str) or not route.strip():
        return None  # a follower's destination is not a saved assignment of its own
    model, local = _configured_option_route(role, settings)
    if local or payment_source(model)[:2] != ("claudexor", ""):
        return None
    try:
        parse_claudexor_model(model)  # a harness default without a concrete model cannot identify a previous row
    except ValueError:
        return None
    return (route, *(normalize_model_role_options(option, settings.get(option))[0].get(family)
                     for option in (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY)))


def carried_role_fast(prior: dict, stored: set, before: dict, after: dict, revisions: dict, *,
                      previous: Mapping, written: Mapping, environ: Mapping,
                      order: list | None = None, launch=()) -> dict:
    """Move only existing choices with their rows and payer. Only the editor can supply a positional move."""
    kept = {}
    if ((proof := prior.get("main")) and proof[0] == "ultrafast" and not launch_fast_roles(written, environ, tier="ultrafast")
            and proof == ProfileUltrafast.proof(before, revisions=revisions, document=previous, environ=environ)
            == ProfileUltrafast.proof(after, revisions=revisions, document=written, environ=environ)):
        kept["main"] = proof
    if not stored or not (prior or launch):
        return kept
    from ouroboros.provider_connections import _saved_fields, api_connection_for_model, fast_payer
    from ouroboros.provider_models import parse_model_route

    key = MODEL_ROLE_SETTINGS["fallback"]
    if order is None and before.get(key) != after.get(key):
        from collections import Counter

        old, new = (_parse_model_list(view.get(key)) for view in (before, after))
        # Without lineage, keep untouched positions on a single edit. A deletion cannot
        # identify which copy survived, and a new duplicate cannot borrow its neighbour's proof.
        single_edit = len(old) == len(new) and sum(a != b for a, b in zip(old, new)) == 1
        positions = {model: i for i, model in enumerate(old)}
        prior_counts, counts = Counter(old), Counter(new)
        order = [positions[model] if prior_counts[model] == counts[model] == 1 else
                 i if len(old) == len(new) and (model == old[i] and (single_edit or counts[model] == prior_counts[model])
                                                or model not in positions and old[i] not in counts) else -1
                 for i, model in enumerate(new)]
    active = fast_roles(before)
    for role in stored:
        source = role
        if role.startswith("fallback:") and order is not None:
            index = int(role.partition(":")[2])
            source = f"fallback:{order[index]}" if index < len(order) else ""
        elif role == "safety" and role not in active:
            # Only an accepted Keep pins the checker it followed, including that row's payer.
            # An ordinary edit giving Safety its own Fast still needs its own confirmation.
            from ouroboros.remote_recipients import current_answer

            if (current_answer() or {}).get("checker") == "keep":
                _, source = _authored_role_option_with_owner(MODEL_PROCESSING_PREFERENCES_KEY, role, settings=before)
        if source not in active or (source not in prior and source not in launch):
            continue
        place = _configured_option_route(role, after)
        payer = fast_payer(place, revisions=revisions, settings=after, document=written, environ=environ)
        if not payer or payer != fast_payer(_configured_option_route(source, before), revisions=revisions,
                                            settings=before, document=previous, environ=environ):
            continue
        if source in launch:
            route = parse_model_route(place[0], use_local=place[1])
            if api_connection_for_model(*place) and _saved_fields(before, route) != _saved_fields(after, route):
                continue
            kept[role] = [f"launch:{source}", *payer]
        elif _witnessed_payer(prior[source]) == payer:
            kept[role] = prior[source]
            if prior[source][0].startswith(FAST_BIND_PREFIX):
                # Fast follows its payer. The right to undo this particular save stays at its original address.
                from uuid import uuid4

                moved = role != source or (role.startswith("fallback:") and order is not None and order != list(range(len(order))))
                target = fast_bind_target(role, before)
                if moved or not target or any(fast_bind_target(role, view) != target for view in (after, written)):
                    kept[role] = [f"choice:{uuid4().hex}", *payer]
    return kept


def _fast_witness(proof: list | None, place: tuple, snapshot: tuple | None, settings: Mapping | None = None,
                  document: Mapping | None = None, *, environ: Mapping | None = None) -> list:
    from ouroboros.provider_connections import fast_payer

    payer = _witnessed_payer(proof)
    return payer if payer and payer == fast_payer(
        place, snapshot=snapshot, settings=settings, document=document, environ=environ) else []


def withheld_role_fast(settings: dict, document: Mapping, snapshot: tuple | None, proofs: dict) -> list[str]:
    return sorted(role for role in fast_roles(settings) - launch_fast_roles(document)
                  if not _fast_witness(proofs.get(role), _configured_option_route(role, settings),
                                       snapshot, settings, document))


def _role_fast(owner: str, place: tuple, options: dict | None, *, declared: bool) -> str:
    from ouroboros.provider_connections import api_connection_for_model, recorded_role_fast, settings_snapshot
    from ouroboros.route_choice import role_fast_from_launch, route_settings_view, witnessed_settings_snapshot
    from ouroboros.settings_integrity import skill_environ

    view, snapshot = route_settings_view(), witnessed_settings_snapshot()
    if view is None:
        return ""
    # A review projection does not carry the stamp. It may use the live witness only for the same payer.
    if snapshot is None and (declared or view[0]):
        snapshot = settings_snapshot()
    if not snapshot and options is None and (declared or view[0]):
        return "fast"  # stateless, read-only projection of a supplied configuration
    proof = environ = None
    if not role_fast_from_launch(owner):
        recorded = recorded_role_fast(snapshot).get(owner)
        if recorded and api_connection_for_model(*place):
            environ = skill_environ()  # one reading for both the payer and the physical send condition
        proof = _fast_witness(recorded, place, snapshot, environ=environ)
        if not proof:
            return ""
    return _bind_fast(place, snapshot, options, proof, environ=environ)


def _bind_fast(place: tuple, snapshot: tuple | None, options: dict | None, proof: list | None = None, *,
               environ: Mapping | None = None, tier: str = "fast") -> str:
    """Bind the send to the payer of this reading. Only Fast accepts a temporary API revision."""
    from ouroboros.provider_connections import (
        api_connection_for_model, connection_dispatch_account, launch_connection_inputs, processing_revision, temporary_fast_revision,
    )
    from ouroboros.provider_models import claudexor_engine, parse_model_route

    if engine := claudexor_engine(place[0], use_local=place[1]):
        from ouroboros.remote_placement import processing_recipient

        recipient = proof[-1] if proof else processing_recipient(engine)
        revision = "remote:" + recipient if recipient else ""
    elif (options is not None or tier == "ultrafast") and api_connection_for_model(*place):
        route = parse_model_route(place[0], use_local=False)
        if proof:
            # A worker can still carry a superseded launch key. History conservatively has no
            # dispatch account there, so bind that send to the exact document just witnessed.
            revision = proof[-1] if proof[-1].startswith("api:") and not launch_connection_inputs(route, environ) else ""
        else:
            revision = connection_dispatch_account(route, snapshot) if snapshot else ""
            revision = processing_revision(revision)
        if not revision and tier == "fast":
            revision = temporary_fast_revision(place[0], snapshot, proof)
    else:
        return tier
    if not revision:
        return ""
    if options is not None:
        options["processing_connection"] = (revision, "")
    return tier


class ProfileUltrafast(str):
    """A call-local condition like a Settings pin. A new confirmation cannot move an already prepared request."""

    def __new__(cls, route):
        value = super().__new__(cls, "ultrafast")
        value.route = tuple(route)
        return value

    def __getnewargs__(self):
        return (self.route,)

    @staticmethod
    def proof(settings: Mapping | None, *, revisions: Mapping | None = None, snapshot: tuple | None = None,
              document: Mapping | None = None, environ: Mapping | None = None) -> list[str]:
        """Main's confirmed destination and durable payer: ``["ultrafast", model, local, account, *payer]``."""
        from ouroboros.provider_connections import api_connection_for_model, fast_payer, launch_connection_inputs
        from ouroboros.provider_models import parse_model_route

        try:
            if _authored_role_option(MODEL_PROCESSING_PREFERENCES_KEY, "main", settings=settings) != "ultrafast":
                return []
            model, local = place = _configured_option_route("main", settings)
            route = parse_model_route(model, use_local=local)
            if not (model and route.valid):
                return []
            account = str(_authored_role_option(MODEL_ACCOUNTS_KEY, "main", settings=settings) or "") if route.kind == "claudexor" else ""
        except ValueError:
            return []
        api = api_connection_for_model(model, local)
        if api and launch_connection_inputs(route, environ):
            return []
        payer = fast_payer(place, revisions=revisions, snapshot=snapshot, settings=settings, document=document, environ=environ)
        if not payer or (api and (not any(p.startswith("api:") for p in payer[2:]) or any(p.startswith("proc:") for p in payer[2:]))):
            return []
        return ["ultrafast", model, "local" if local else "", account, *payer]

    @classmethod
    def destination(cls, tier, metadata):
        """A plain tier may still be subject to the Main chat's exact work confirmation."""
        if isinstance(tier, cls):
            return tier.route
        from ouroboros.route_choice import PROCESSING_KEY, logical_processing

        choice = logical_processing(metadata.get(PROCESSING_KEY)) if isinstance(metadata, Mapping) else None
        return tuple((choice or {}).get("route", ()))


def _row_tier_on_route(owner: str, tier: str, route: object, *, settings: dict | None = None,
                       options: dict | None = None, portable: bool = True) -> str:
    """Ask accelerated tiers only on the row's proven payment source (and Main Ultrafast's confirmed destination)."""
    if route is None or not tier or (portable and tier not in ACCELERATED_TIERS):
        return tier
    place = _configured_option_route(owner, settings)
    acting = route() if callable(route) else route
    if not acting or not tier_on_route(tier, place, acting, portable=portable):
        return ""
    if tier == "fast":
        return _role_fast(owner, place, options, declared=settings is not None)
    if tier == "ultrafast":
        if owner != "main":
            return ""
        from ouroboros.provider_connections import api_connection_for_model, recorded_role_fast, settings_snapshot
        from ouroboros.provider_models import parse_model_route
        from ouroboros.route_choice import role_fast_from_launch, route_settings_view, witnessed_settings_snapshot
        from ouroboros.settings_integrity import skill_environ

        target = parse_model_route(acting[0], use_local=acting[1] if len(acting) > 1 else None)
        if (acting[0], target.local) != place:
            return ""
        confirmed = ""
        if target.kind == "claudexor":
            pin = acting[2] if len(acting) > 2 else (options or {}).get("model_account_override")
            confirmed = _authored_role_option(MODEL_ACCOUNTS_KEY, owner, settings=settings)
            if (len(acting) > 2 or pin is not None) and pin != confirmed:
                return ""
        view, snapshot = route_settings_view(), witnessed_settings_snapshot()
        if view is None:
            return ""
        if snapshot is None and settings is not None:
            snapshot = settings_snapshot()
        proof = environ = None
        is_api = bool(api_connection_for_model(*place))
        if not role_fast_from_launch(owner, tier="ultrafast"):
            recorded = recorded_role_fast(snapshot).get(owner)
            if recorded and is_api:
                environ = skill_environ()
            expected = ProfileUltrafast.proof(settings, snapshot=snapshot, environ=environ) if recorded else []
            if not expected or recorded != expected:
                return ""
            proof = recorded
        if target.kind == "claudexor" and options is not None:
            tier = ProfileUltrafast((*place, confirmed))
        return _bind_fast(place, snapshot, options, proof, environ=environ, tier=tier)
    return tier


def _role_breaks_follow(role: str, *, settings: dict | None = None) -> bool:
    """Whether ``role`` stops following ``ROLE_FOLLOWS[role]`` because it names an explicit model
    or switches to the local lane under a cloud Main (matching ``route_choice.model_role_slot_override``)."""
    from ouroboros.route_choice import box_checked

    read = runtime_setting if settings is None else settings.get
    setting = MODEL_ROLE_SETTINGS.get(role)
    if not setting or str(read(setting, "") or "").strip():
        return True
    box = model_role_local_key(role)
    typed = settings is None
    return bool(box) and box_checked(read(box, ""), typed=typed) and not box_checked(read("USE_LOCAL_MAIN", ""), typed=typed)


def _follow_chain(role: str, *, settings: dict | None = None) -> tuple[str, ...]:
    """Ordered roles consulted for an empty single-model role, stopping at the first explicit model or local-lane break."""
    chain = [role]
    while role in ROLE_FOLLOWS and not _role_breaks_follow(role, settings=settings):
        role = ROLE_FOLLOWS[role]
        if role in chain:
            break
        chain.append(role)
    return tuple(chain)


def _same_physical_route(owner_role: str, model: str, use_local: bool | None, settings: dict | None) -> bool:
    """Whether physical destination ``(model, use_local)`` matches ``owner_role``'s configured route."""
    from ouroboros.provider_models import parse_model_route

    cfg_model, cfg_local = _configured_option_route(owner_role, settings)
    if not cfg_model and not cfg_local:
        return True
    actual = parse_model_route(model, use_local=use_local)
    configured = parse_model_route(cfg_model, use_local=cfg_local)
    if actual.local or configured.local:
        return actual.local == configured.local
    return (actual.kind, actual.connection, actual.model) == (configured.kind, configured.connection, configured.model)


def _authored_role_option_with_owner(key: str, role: str, *, settings: dict | None = None) -> tuple[str | int, str]:
    """The role's authored or inherited option plus the owning role that supplied it."""
    default: str | int = 0 if key == MODEL_CONTEXT_WINDOWS_KEY else ""
    raw = (settings or {}).get(key, "") if settings is not None else runtime_setting(key, "")
    options, _canonical = normalize_model_role_options(key, raw)
    family, separator, position = role.partition(":")
    if family == "fallback" and separator:
        try:
            index = int(position)
        except ValueError:
            raise ValueError("Fallback model role requires its ordered index") from None
        rows = options.get("fallback", [])
        return (rows[index] if 0 <= index < len(rows) else default), role
    if role == "fallback":
        return default, role
    # Empty single-model roles follow ROLE_FOLLOWS for ordinary processing tier and manual context window;
    # subscription account pins stay role-owned (Auto) except Safety, which keeps its extended inheritance.
    if role in ROLE_FOLLOWS and (key != MODEL_ACCOUNTS_KEY or role == "safety"):
        for candidate in _follow_chain(role, settings=settings):
            val = options.get(candidate)
            if not val:
                continue
            if (key == MODEL_PROCESSING_PREFERENCES_KEY
                    and candidate != role and role != "safety" and val == "ultrafast"):
                continue
            return val, candidate
        return default, role
    return options.get(role, default), role


def _authored_role_option(key: str, role: str, *, settings: dict | None = None) -> str | int:
    """The role's authored option as saved (``model_role_option`` without a route)."""
    return _authored_role_option_with_owner(key, role, settings=settings)[0]


def _effective_slot_view(loaded: Mapping[str, object]) -> dict:
    """Pure read-only slot view with legacy aliases promoted and unauthored provider proposals overlaid."""
    from ouroboros.server_runtime import authored_model_slots, propose_unauthored_model_slots

    slot_view = migrate_legacy_slot_keys(dict(loaded))
    effective = {**SETTINGS_DEFAULTS, **slot_view}
    propose_unauthored_model_slots(effective, authored_model_slots(slot_view))
    return effective


def _fill_retired_processing(prefs: dict, legacy: str, slots: Mapping[str, object], chosen=()) -> bool:
    """Put ``legacy`` on Main and on single-model roles with an explicit/proposed model or local-lane break in
    ``slots``, each only where ``prefs`` leaves it blank; Fallbacks and Subagents keep caller/route defaults."""
    blank = [role for role in ("main", *ROLE_FOLLOWS, "websearch") if role not in chosen and not prefs.get(role)
             and (role == "main" or _role_breaks_follow(role, settings=slots))]
    prefs.update(dict.fromkeys(blank, legacy))
    return bool(blank)


def _whole_tier_map(document: Mapping[str, object]) -> bool:
    from ouroboros.settings_launch_inputs import has_role_map_layer

    key = MODEL_PROCESSING_PREFERENCES_KEY
    return key in document and not has_role_map_layer(document, key)


def retained_processing_pair(document: Mapping[str, object]) -> str:
    """The retired common tier remains for untouched roles until a whole map replaces it."""
    if _whole_tier_map(document):
        return ""
    try:
        return normalize_processing_preference(document.get(PROCESSING_PREFERENCE_KEY))
    except ValueError:
        return ""


def chat_takes_retired_processing(document: Mapping[str, object]) -> bool:
    """Whether a concrete Main Chat inherits the retired common tier (blank beside a saved map, absent beside none)."""
    if not str(document.get("OUROBOROS_MAIN_CHAT_MODEL") or "").strip():
        return False
    if _whole_tier_map(document):
        return not str(document.get("OUROBOROS_MAIN_CHAT_PROCESSING") or "").strip()
    return "OUROBOROS_MAIN_CHAT_PROCESSING" not in document


def migrate_retired_processing_preference(loaded: dict) -> bool:
    """Consume a valid or empty retired ``OUROBOROS_PROCESSING_PREFERENCE`` on read, filling blank roles on saved maps."""
    if PROCESSING_PREFERENCE_KEY not in loaded:
        return False
    try:
        legacy = normalize_processing_preference(loaded.get(PROCESSING_PREFERENCE_KEY))
    except ValueError:
        return False
    if legacy and chat_takes_retired_processing(loaded):
        loaded["OUROBOROS_MAIN_CHAT_PROCESSING"] = legacy
    if legacy and not _whole_tier_map(loaded):
        return False
    loaded.pop(PROCESSING_PREFERENCE_KEY, None)
    try:
        prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, loaded.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
    except ValueError:
        return True
    if legacy and _fill_retired_processing(prefs, legacy, _effective_slot_view(loaded)):
        loaded[MODEL_PROCESSING_PREFERENCES_KEY] = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, prefs,
        )[1]
    return True


def fill_retained_processing(settings: dict, legacy: str, *, chosen=()) -> None:
    """A retained pair's tier on a read's final view, after the launch map: on blank Main and independent roles (the
    Main Chat, read from the document alone, took its own at the read seam)."""
    key = MODEL_PROCESSING_PREFERENCES_KEY
    prefs = normalize_model_role_options(key, settings.get(key))[0]
    if _fill_retired_processing(prefs, legacy, settings, chosen):
        settings[key] = normalize_model_role_options(key, prefs)[1]


def apply_retired_processing_for_env_slots(settings: dict, raw: object, env_authored: AbstractSet[str]) -> None:
    """Extend retired ``OUROBOROS_PROCESSING_PREFERENCE`` migration to role slots authored via environment variables."""
    if (not env_authored or not isinstance(raw, Mapping) or PROCESSING_PREFERENCE_KEY not in raw
            or MODEL_PROCESSING_PREFERENCES_KEY in env_authored):
        return
    slot_keys = (*MODEL_ROLE_SETTINGS.values(), "OUROBOROS_MAIN_CHAT_MODEL",
                 *(f"USE_LOCAL_{r.upper()}" for r in ("main", *ROLE_FOLLOWS, "websearch")))
    if not any(key in env_authored for key in slot_keys):
        return
    try:
        legacy = normalize_processing_preference(raw.get(PROCESSING_PREFERENCE_KEY))
        raw_prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, raw.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
        prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, settings.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
    except ValueError:
        return
    if not legacy:
        return
    changed = False
    for role in (*ROLE_FOLLOWS, "websearch"):
        if _role_breaks_follow(role, settings=settings) and not raw_prefs.get(role) and not prefs.get(role):
            prefs[role] = legacy
            changed = True
    if changed:
        settings[MODEL_PROCESSING_PREFERENCES_KEY] = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, prefs,
        )[1]
    if ("OUROBOROS_MAIN_CHAT_MODEL" in env_authored
            and str(settings.get("OUROBOROS_MAIN_CHAT_MODEL") or "").strip()
            and not str(settings.get("OUROBOROS_MAIN_CHAT_PROCESSING") or "").strip()):
        settings["OUROBOROS_MAIN_CHAT_PROCESSING"] = legacy


def carry_env_slot_processing_migration(prepared: dict, stored: object, effective: Mapping[str, object], *,
                                        map_chosen: bool = False, chat_tier_chosen: bool = False) -> None:
    """Preserve env-slot retired processing tiers when purging ``OUROBOROS_PROCESSING_PREFERENCE`` beside a saved map."""
    if (not isinstance(stored, Mapping) or PROCESSING_PREFERENCE_KEY not in stored
            or not _whole_tier_map(stored)):
        return
    try:
        legacy = normalize_processing_preference(stored.get(PROCESSING_PREFERENCE_KEY))
        raw_prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, stored.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
        eff_prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, effective.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
        prep_prefs, _ = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, prepared.get(MODEL_PROCESSING_PREFERENCES_KEY),
        )
    except ValueError:
        return
    if not legacy:
        return
    changed = False
    for role in () if map_chosen else (*ROLE_FOLLOWS, "websearch"):
        if eff_prefs.get(role) == legacy and not raw_prefs.get(role) and not prep_prefs.get(role):
            prep_prefs[role] = legacy
            changed = True
    if changed:
        prepared[MODEL_PROCESSING_PREFERENCES_KEY] = normalize_model_role_options(
            MODEL_PROCESSING_PREFERENCES_KEY, prep_prefs,
        )[1]
    if (not chat_tier_chosen and effective.get("OUROBOROS_MAIN_CHAT_PROCESSING") == legacy
            and not str(stored.get("OUROBOROS_MAIN_CHAT_PROCESSING") or "").strip()
            and not str(prepared.get("OUROBOROS_MAIN_CHAT_PROCESSING") or "").strip()):
        prepared["OUROBOROS_MAIN_CHAT_PROCESSING"] = legacy


def _legacy_env_processing_preference(*, route: object = None, options: dict | None = None) -> str:
    """Stateless Docker/headless fallback for the retired ``OUROBOROS_PROCESSING_PREFERENCE`` env var."""
    global _ENV_RETIRED_PROCESSING_WARNED
    raw = runtime_setting(PROCESSING_PREFERENCE_KEY, "")
    if not str(raw or "").strip():
        return ""
    try:
        value = normalize_processing_preference(raw)
    except ValueError:
        return ""
    if value and not _ENV_RETIRED_PROCESSING_WARNED:
        _ENV_RETIRED_PROCESSING_WARNED = True
        log.warning(
            "OUROBOROS_PROCESSING_PREFERENCE is retired; using its environment value %r as a fallback "
            "below role inheritance. Configure per-role tiers in OUROBOROS_MODEL_PROCESSING_PREFERENCES.",
            value,
        )
    if value == "fast" and route is not None and options is not None:
        from ouroboros.route_choice import witnessed_settings_snapshot

        acting = route() if callable(route) else route
        return _bind_fast(acting[:2], witnessed_settings_snapshot(), options) if acting else ""
    return value


def resolve_processing_preference(role: str = "", *, override: str | None = None,
                                 settings: dict | None = None, strict_retired: bool = True,
                                 allow_env_fallback: bool | None = None,
                                 model: str | None = None, use_local: bool | None = None, options: dict | None = None) -> str:
    """Resolve a call's tier: explicit override, authored/inherited role, then retired-env fallback.

    An explicit empty call override stays empty. An empty role option inherits
    before capture. Native overrides belong to the transport boundary.
    """
    if override is not None:
        return override if isinstance(override, ProfileUltrafast) else normalize_call_tier(override)
    role_value, _ = model_role_option_with_owner(MODEL_PROCESSING_PREFERENCES_KEY, role, settings=settings,
                                                model=model, use_local=use_local, options=options)
    if role_value:
        return role_value  # already validated for its role, including a role that follows Main
    if settings is not None:
        raw = settings.get(PROCESSING_PREFERENCE_KEY, "")
        try:
            found = normalize_processing_preference(raw)
        except ValueError:
            if strict_retired:
                raise
            found = ""
        if found:
            return "" if model is not None and found == "fast" else found
        if allow_env_fallback is not True:
            return ""
    elif allow_env_fallback is False:
        return ""
    return _legacy_env_processing_preference(route=(model, use_local) if model else None, options=options)


def acting_model_role(ctx: object, *, model_role: str = "") -> str:
    """The explicit call, cold-restored actor, then live fit; never a pending tool choice."""
    return str(model_role or getattr(ctx, "_restored_context_model_role", "")
               or getattr(getattr(ctx, "context_fit_plan", None), "model_role", "") or "")


def _acting_task_role(task: dict, context_fit_plan: object = None) -> tuple[str, str, dict | None, dict]:
    from ouroboros.route_choice import LEAD_KEY, LEAD_ROLE, lead_snapshot
    from ouroboros.supervisor_route import supervisor_binding

    cognitive, supervisor_role = supervisor_binding(task)
    metadata = task.get("task_metadata", task.get("metadata", {}))
    metadata = metadata if isinstance(metadata, dict) else {}
    actor = task.get("configured_subagent", metadata.get("configured_subagent", {}))
    actor = actor if isinstance(actor, dict) else {}
    route = actor.get("route") or {}
    actor_id = str(actor.get("selected_subagent_id") or "")
    actor_role = supervisor_role or (f"subagent:{actor_id}" if actor_id and route.get("kind") == "api_model" else "main")
    delegated = str(task.get("delegation_role") or metadata.get("delegation_role") or "").lower() == "subagent"
    lead_snap = lead_snapshot(metadata.get(LEAD_KEY)) if not supervisor_role and actor_role == "main" and not delegated else None
    lead_role = ("main" if lead_snap["source"] == "main" else LEAD_ROLE) if lead_snap else ""
    actor_role = lead_role or actor_role
    metadata_role = metadata.get("model_role") if metadata.get("model_role") != LEAD_ROLE else ""
    role = str(task.get("model_role") or getattr(context_fit_plan, "model_role", "")
               or supervisor_role or lead_role or metadata_role or actor_role)
    return role, actor_role, cognitive, route


def task_model_role(task: dict, *, context_fit_plan: object = None) -> str:
    """Resolve the acting role alone, without reading accounts or checking subscription pins."""
    return _acting_task_role(task, context_fit_plan)[0]


def task_model_binding(task: dict, *, context_fit_plan: object = None,
                       overrides: dict | None = None, send_route: tuple[str, bool] | None = None,
                       settings: dict | None = None) -> tuple[str, str | None]:
    """Bind the acting call, never another task’s wait: lead uses Auto; pins follow the actual send."""
    from ouroboros.route_choice import LEAD_ROLE

    role, actor_role, cognitive, route = _acting_task_role(task, context_fit_plan)
    choice = (overrides or {}).get(role, {})
    pin = choice.get("model_account_override", task.get("credential_profile_id"))
    if pin is None and role == LEAD_ROLE:
        pin = ""
    elif pin is None and role == actor_role and (cognitive or actor_role != "main"):
        if followed := (cognitive or {}).get("follows_role"):
            from ouroboros.route_choice import following_route, live_route_scope

            with live_route_scope() if settings is None else nullcontext():
                model, local = (send_route if send_route is not None else (
                    following_route(followed) if settings is None else following_route(followed, read=lambda k: settings.get(k, ""))))
                raw_pin = str(model_role_option(MODEL_ACCOUNTS_KEY, followed, settings=settings, model=model, use_local=local) or "")
                from ouroboros.compatible_profiles import settings_pin; pin = settings_pin(raw_pin, (model, bool(local), raw_pin), acting_pin=True)
        else:
            pin = str((cognitive or route).get("credential_profile_id") or "")
            if pin and send_route is not None:
                _check_frozen_pin(*send_route, cognitive, route)
    return role, pin


def prepared_model_binding(task: dict, *, context_fit_plan: object = None,
                           overrides: dict | None = None, send_route: tuple[str, bool] | None = None,
                           settings: dict | None = None) -> tuple[str, str | None]:
    """``task_model_binding`` for sizing, restoration and pricing: an unfit pin prepares as Auto; sends still refuse."""
    from ouroboros.llm_attempt import ConnectionUnavailable

    try:
        return task_model_binding(task, context_fit_plan=context_fit_plan, overrides=overrides,
                                  send_route=send_route, settings=settings)
    except ConnectionUnavailable:
        return task_model_role(task, context_fit_plan=context_fit_plan), ""


def _check_frozen_pin(model: str, use_local: bool, cognitive: dict, route: dict) -> None:
    """A captured pin names an account of the subscription it was captured with. A switch check or send on another
    subscription source or engine refuses as a Settings pin does; it never becomes Auto. Other routes take no account."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.provider_models import parse_model_route, subscription_binding_mismatch

    actual = parse_model_route(model, use_local=use_local)
    captured = (parse_model_route(cognitive["model"], use_local=cognitive["use_local_model"]) if cognitive
                else parse_model_route(str(route.get("target_id") or "")))
    if actual.kind == "claudexor" and (reason := subscription_binding_mismatch(actual, captured)):
        raise ConnectionUnavailable(model[:120], reason)


def route_binding(model: str, use_local: bool, role: str, *,
                  overrides: dict | None = None) -> tuple[str, bool, str]:
    """Actual route after a wait-card switch, with its explicit account or the source-bound role pin.

    Empty means Auto for a subscription and no account for an API/local route; a receipt cannot pin Auto.
    """
    from ouroboros.provider_models import provider_for_model

    chosen = (overrides or {}).get(role) or {}
    model, use_local = str(chosen.get("model", model) or ""), bool(chosen.get("use_local", use_local))
    account = chosen.get("model_account_override")
    if account is None:
        account = model_role_option(MODEL_ACCOUNTS_KEY, role, model=model, use_local=use_local) if role else ""
    if provider_for_model(model, use_local=use_local) != "claudexor":
        account = ""
    return model, use_local, str(account or "").strip()


def kept_route_binding(model: str, use_local: bool, role: str, *, overrides: dict | None = None) -> tuple:
    """``route_binding`` of a refusal kept by value; ``()`` if the saved pin no longer applies."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    try: return route_binding(model, use_local, role, overrides=overrides)
    except ConnectionUnavailable: return ()


def task_processing_preference(task: dict, *, model_role: str = "", override: str | None = None,
                              route: object = None, primary_role: str = "", settings: dict | None = None,
                              allow_env_fallback: bool = False) -> str:
    """Read a choice, or resolve it for a destination. Only a full route can match Main Chat's confirmation.

    The work's applicable tier takes precedence, then the fallback row's, then the primary role's.
    A lead has no Main options. A held acceleration takes only the destination's own tier.
    Costs supplies its settings document to the same decision.
    """
    if override is not None:
        return resolve_processing_preference(override=override)
    from ouroboros.route_choice import live_route_scope

    # A fallback, its primary and the binding they are checked against share one reading.
    with live_route_scope() if settings is None else nullcontext():
        return _task_tier(task, model_role, route, primary_role, settings=settings, allow_env_fallback=allow_env_fallback)


def _task_tier(task: dict, model_role: str, route: object, primary_role: str, *,
               options: dict | None = None, settings: dict | None = None, allow_env_fallback: bool = False) -> str:
    from ouroboros.route_choice import PROCESSING_KEY, processing_for_send

    metadata = task.get("task_metadata", task.get("metadata", {}))
    metadata = metadata if isinstance(metadata, dict) else {}
    # A fallback may have been recorded as the acting role. Resolve its primary without that override.
    recorded = str(task.get("model_role") or "")
    origin = {**task, "model_role": ""} if recorded.startswith("fallback:") else task
    primary, actor_role, cognitive, _ = _acting_task_role(origin)
    role = model_role or recorded or primary
    fallback = role.startswith("fallback:") and not (cognitive and role == actor_role)
    actor = task.get("configured_subagent", metadata.get("configured_subagent"))
    frozen = cognitive or (actor if actor_role.startswith("subagent:") else None)
    # A session can name its own row explicitly, independently of its supervisor's role.
    actor_id = actor.get("selected_subagent_id") if isinstance(actor, dict) else ""
    if role != actor_role and actor_id and role == f"subagent:{actor_id}":
        actor_role, frozen = role, actor

    def on_profile(tier, chosen):
        # A card binds the payer. Only a triple binds a profile, including empty Auto.
        if options is not None and tier == "ultrafast" and chosen and len(chosen) == 3:
            from ouroboros.provider_models import provider_for_model
            if provider_for_model(chosen[0], use_local=chosen[1]) == "claudexor":
                return ProfileUltrafast(chosen)
        return tier

    # Only the winning choice supplies a revision. A role may have its own independent acceleration.
    own, connection = ("", "") if frozen else processing_for_send(metadata, route, settings=settings)
    if own and (not connection or options is None or connection.startswith("remote:")):
        if options is not None and connection:
            options["processing_connection"] = (connection, "")
        return on_profile(own, metadata[PROCESSING_KEY].get("route"))

    def row_tier(name: str, *, inherit: bool = False) -> str:
        tier, owner = _authored_role_option_with_owner(MODEL_PROCESSING_PREFERENCES_KEY, name, settings=settings)
        if tier:
            acting = (route() or ()) if tier == "ultrafast" and callable(route) else route
            if tier == "ultrafast" and acting and len(acting) == 2:
                acting = (*acting, "")  # an unnamed account cannot inherit Main's pinned Ultrafast
            return _row_tier_on_route(owner, str(tier), acting, settings=settings, portable=own == "",
                                      options=options if not own else None)
        if inherit and own == "":
            if settings is None:
                return _legacy_env_processing_preference(route=route, options=options)
            acting = route() if callable(route) else route
            return resolve_processing_preference(settings=settings, strict_retired=False,
                                                 allow_env_fallback=allow_env_fallback,
                                                 model=acting[0] if acting else None,
                                                 use_local=acting[1] if acting else None)
        return ""

    alternative = row_tier(role) if fallback else ""
    if fallback and not alternative:
        role = actor_role if frozen else primary_role or primary
        if not frozen and role.startswith("fallback:"):  # legacy record with no separate primary role
            role = "main"
    if frozen and role == actor_role:
        from ouroboros.supervisor_route import actor_processing

        tier = actor_processing(frozen, route, options=options, settings=settings)
        return on_profile(tier, frozen.get("processing_chosen_on"))
    alternative = alternative or row_tier(role, inherit=True)
    if connection and options is not None:
        # If the key changes between this decision and dispatch, the old row cannot accelerate its replacement.
        options["processing_connection"] = (connection, "" if alternative in ACCELERATED_TIERS else alternative)
    return own or alternative


def send_processing_preference(task_metadata: object, model: str, use_local: bool, role: str, *,
                               overrides: dict | None = None, account: str | None = None) -> str:
    """The tier one send of this work asks: its resolution (``task_processing_preference``) for the destination that
    send is bound to (``kept_route_binding``: a pin of another source binds none, and the send refuses it). The round's
    own call, its wrap-up and a letter's candidate all ask through here, so a tier confirmed for one destination is
    asked of that one alone."""
    return task_processing_preference({"task_metadata": task_metadata}, model_role=role,
                                      route=_send_route(model, use_local, role, overrides, account))


def _send_route(model, use_local, role, overrides, account):
    if account is not None:
        overrides = {role: {**((overrides or {}).get(role) or {}), "model_account_override": str(account)}}
    return lambda: kept_route_binding(str(model or ""), bool(use_local), role, overrides=overrides)


def served_work_role(task_metadata: object, role: str) -> str:
    """The role whose work a send of ``role`` serves: a fallback row's (``fallback:N``) is the work's own binding (a
    legacy record's: Main), any other is itself; the built-in lane's template switch follows it (``llm_local``). A fresh
    start's plan counts as that role by its task's own metadata (``context_fit.build_context_fit_plan``); a restored
    start, whose send reads ``ToolContext.task_metadata``, takes no count (``context_measurement.cold_start_witness``)."""
    if not str(role or "").startswith("fallback:"):
        return str(role or "")
    admitted = task_model_role({"task_metadata": task_metadata})
    return "main" if admitted.startswith("fallback:") else admitted


def send_processing_options(task_metadata: object, model: str, use_local: bool, role: str, *,
                            overrides: dict | None = None, account: str | None = None) -> dict:
    """Request options for one send. The API condition is checked on the exact target, not one resolved earlier.

    A fallback row's send (``fallback:N``) also names the role whose work it serves (``work_role``: the work's own
    binding, as its tier is), for the built-in lane's template switch (``llm_local.work_of_the_mind``)."""
    from ouroboros.route_choice import live_route_scope

    options = {}
    route = _send_route(model, use_local, role, overrides, account)
    with live_route_scope():
        options["processing_preference"] = _task_tier({"task_metadata": task_metadata}, role, route, "", options=options)
    if str(role or "").startswith("fallback:"):
        options["work_role"] = served_work_role(task_metadata, role)
    return options


def processing_on_target(target: Mapping, tier: str | None, connection: tuple[str, str] | None, *,
                         host_target: dict | None = None) -> str | None:
    """Check the resolved payer. Only the gateway can prove a remote engine, even on a rebuilt send."""
    if host_target is not None and (connection or tier not in ACCELERATED_TIERS):
        host_target.pop("_processing_recipient", None)
    if isinstance(tier, ProfileUltrafast) and target.get("provider") != "claudexor":
        return ""
    if not connection or tier not in ACCELERATED_TIERS:
        return tier
    expected, fallback = connection
    if isinstance(expected, str) and expected.startswith("remote:"):
        digest = expected.removeprefix("remote:")
        if (target.get("provider") != "claudexor" or not target.get("connection")
                or len(digest) != 64 or set(digest) - set("0123456789abcdef")):
            return ""
        if host_target is not None:
            host_target["_processing_recipient"] = digest
        return tier
    from ouroboros.provider_connections import fast_revision_on_target, processing_revision

    actual = (fast_revision_on_target(target) if tier == "fast"
              else processing_revision(target.get("dispatch_account") or "", target=target))
    return tier if expected and expected == actual else ("" if fallback == "fast" else fallback)


def send_binding_options(account: str | None, tier: str | None, connection: tuple[str, str] | None) -> dict:
    """Bind a logical send's account and tier together; their transport still verifies the actual recipient."""
    return {"model_account_override": account, "processing_preference": tier,
            **({"processing_connection": connection} if connection else {})}


def moved_send_processing_options(task_metadata: object, captured: object, model: str, use_local: bool, role: str, *,
                                  previous: object = None, connection: tuple[str, str] | None = None,
                                  overrides: dict | None = None, account: str | None = None) -> dict:
    """Recheck the frozen choice on a Switch, including a return from a route where it was withheld."""
    from ouroboros.provider_models import same_payment_source
    from ouroboros.route_choice import PROCESSING_KEY, logical_processing

    metadata = task_metadata if isinstance(task_metadata, Mapping) else {}
    carrier = logical_processing(metadata.get(PROCESSING_KEY))
    if (metadata.get("configured_subagent") or metadata.get("parent_cognitive_route")
            or PROCESSING_KEY in metadata and (carrier is None or carrier["tier"])):
        return send_processing_options(metadata, model, use_local, role, overrides=overrides, account=account)
    if captured != "ultrafast":
        if connection and captured == "fast":
            if WaitTier.matches(connection[0], model, use_local):
                return {"processing_preference": captured, "processing_connection": connection}
        elif captured in ("standard", "economy") or previous is None or same_payment_source(previous, (model, use_local)):
            return {"processing_preference": captured}
    options = send_processing_options(metadata, model, use_local, role, overrides=overrides, account=account)
    tier = options["processing_preference"]
    if captured == tier == "ultrafast" and (
            connection and options.get("processing_connection") != connection
            or isinstance(captured, ProfileUltrafast) and captured.route != getattr(tier, "route", None)):
        options["processing_preference"] = ""
        options.pop("processing_connection", None)
    return options


_CATALOG_MAIN_REVIEW_ROLE = "reviewer:catalog:main"  # ':' cannot occur in a stored catalog id


def reviewer_model_role(slot_id: str, subagent_id: str = "") -> str:
    """A frozen seat's send role; only the direct Main seat keeps the legacy ``reviewer:main`` spelling."""
    return _CATALOG_MAIN_REVIEW_ROLE if slot_id == subagent_id == "main" else f"reviewer:{slot_id}"


def _persisted_role(role: str) -> tuple[str, str]:
    """A wait card persists the configured row, or Main's role for the built-in reviewer without a row."""
    if role == _CATALOG_MAIN_REVIEW_ROLE:
        return "reviewer", "main"
    family, _, identity = role.partition(":")
    return ("main", "") if (family, identity) == ("reviewer", "main") else (family, identity)


def model_role_local_key(family: str) -> str:
    """A role family's separate locality setting, or empty when its slot text carries the lane."""
    key = f"USE_LOCAL_{family.upper()}"
    return key if key in SETTINGS_DEFAULTS else ""


def saved_model_role_binding(role: str, model: str, use_local: bool, pin: str) -> tuple[str, bool, str]:
    """A committed wait-card choice as the live slot watcher reads it, without changing the command."""
    from ouroboros.provider_models import parse_model_route

    if use_local and not model_role_local_key(_persisted_role(role)[0]):
        model = parse_model_route(model, use_local=True).model
    return model, use_local, pin


def model_role_setting_keys(role: str) -> tuple[str, ...]:
    """The settings keys a wait card's persistence of ``role`` authors, as ``apply_model_role_override`` sets them: the
    role's model, its own locality (the fallbacks share Settings' one) and its account choice, Auto too, in the account
    map with every other role's entry as in force; none for a catalog row's role."""
    family = _persisted_role(role)[0]
    key, local_key = MODEL_ROLE_SETTINGS.get(family, ""), model_role_local_key(family)
    local = (local_key,) if local_key and family != "fallback" else ()
    return (key, *local, MODEL_ACCOUNTS_KEY) if key else ()


def apply_model_role_override(settings: dict, *, role: str, model: str,
                              credential_profile_id: str, use_local: bool) -> dict:
    """Apply explicit wait-card persistence to one role; never infer it from a model.

    The gateway owns locking and writes. A ``reviewer:<id>`` or ``subagent:<id>``
    role names ONE catalog row by its stored id (a review pool seat's identity is
    its row), and the override changes that row's route — its mark, delivery,
    effort and other fields stay as saved. A row's Fast stays on its original payment source; one never
    confirmed stays declared and inactive: unset, the row would inherit another tier. A model on another
    computer is saved only for Main, as Settings saves it (``remote_placement.remote_route_error``,
    judged on this choice alone): an agent's computer is its own setting. A role or row without a local
    box keeps its lane in its label, so it cannot hold a network id that ends in that label.
    """
    from ouroboros.provider_models import provider_for_model, parse_claudexor_model
    from ouroboros.remote_placement import remote_route_error

    if not isinstance(model, str) or not model.strip():
        raise ValueError("A model is required")
    if not isinstance(credential_profile_id, str) or not isinstance(use_local, bool):
        raise ValueError("Account and local routing must be explicit")
    model, pin = model.strip(), credential_profile_id.strip()
    subscription = provider_for_model(model, use_local=use_local) == "claudexor"
    if subscription:
        parse_claudexor_model(model)
    if pin and not subscription:
        raise ValueError("An account pin requires a managed model source")
    result = copy.deepcopy(settings)
    family, identity = _persisted_role(role)
    local_key = model_role_local_key(family)
    routed_model = model if local_key else own_lane_text(model, use_local)
    if not routed_model:
        raise ValueError(f"{model!r} ends in “ (local)”, which this setting reads as this computer's runtime; "
                         "change the model for this task only.")
    if family in MODEL_ROLE_SETTINGS:
        key = MODEL_ROLE_SETTINGS[family]
        route_settings = {key: model, local_key: use_local} if local_key else {key: model}
        if error := remote_route_error(route_settings):
            raise ValueError(error)
        accounts, _ = normalize_model_role_options(MODEL_ACCOUNTS_KEY, result.get(MODEL_ACCOUNTS_KEY))
        if family == "fallback":
            values = _parse_model_list(result.get(key, ""))
            if not identity.isdigit() or int(identity) >= len(values):
                raise ValueError("The selected fallback role no longer exists")
            shared_local = result.get("USE_LOCAL_FALLBACK", SETTINGS_DEFAULTS["USE_LOCAL_FALLBACK"])
            if use_local != (shared_local is True or shared_local == "true"):
                raise ValueError("Local applies to all fallbacks in Settings. Change it only for this task, or edit Models.")
            index = int(identity)
            values[index] = model
            pins = list(accounts.get("fallback", []))
            pins.extend([""] * max(0, len(values) - len(pins)))
            pins[index] = pin
            result[key], accounts[family] = ", ".join(values), pins
        else:
            if identity:
                raise ValueError("Unknown model role")
            result[key], accounts[family] = routed_model, pin
        if local_key and family != "fallback":
            result[local_key] = use_local
        result[MODEL_ACCOUNTS_KEY] = normalize_model_role_options(MODEL_ACCOUNTS_KEY, accounts)[1]
        return result
    from ouroboros.configured_subagents import normalize_configured_subagents, configured_subagents_dict

    if family == "lead":
        raise ValueError("This work's model has no Settings slot; change the model for this work only.")
    if family not in ("reviewer", "subagent"):
        raise ValueError("Unknown waiting model role")
    from ouroboros.remote_placement import agent_catalog_view

    # Normalize the editor's view so the writer keeps every bound choice, including untouched rows.
    catalog = agent_catalog_view(result).get("OUROBOROS_SUBAGENTS")
    roster = configured_subagents_dict(normalize_configured_subagents(catalog)[0])
    actor = next((item for item in roster["items"] if item["subagent_id"] == identity), None)
    if actor is None:
        if family == "reviewer":
            from ouroboros.reviewer_slot_config import review_pool_rows

            handles = ", ".join(row.slot_id for row in review_pool_rows(result)) or "empty"
            raise ValueError(f"The selected reviewer no longer exists (the review pool is: {handles})")
        raise ValueError("The selected task agent no longer exists")
    if family == "subagent" and (actor.get("route") or {}).get("kind") == "agent_session":
        raise ValueError("This supervisor inherited cognition; switch for this task only, or select an API-model supervisor row to persist its model.")
    actor["route"] = {"kind": "api_model", "target_id": routed_model, "credential_profile_id": pin}
    if error := remote_route_error({"OUROBOROS_SUBAGENTS": {"enabled": True, "items": [actor]}}):
        raise ValueError(error)
    actor.pop("access", None)  # Native/API rows have no session access profile.
    result["OUROBOROS_SUBAGENTS"] = normalize_configured_subagents(roster)[1]
    return result


@dataclasses.dataclass(frozen=True, slots=True)
class ResolvedModelTarget:
    """One fully RESOLVED model destination — the output of route resolution (ABI-4).

    Constructed ONLY at the existing resolution seams (the cross-model fallback
    ladder, the reviewer model lists, the delegated-route parse) — see
    ``provider_models.resolve_model_target`` — and consumed downstream as a
    value, never re-parsed from a comma/at string. Absent facts are typed
    sentinels (``""`` / ``0``), never None-vs-missing ambiguity. Deliberately
    NO pricing fields: cost stays with the provider-route pricing SSOT
    (hardcoded price tables remain banned).
    """

    # Exact provider model id, e.g. "anthropic/claude-sonnet-4.6" or "openai::gpt-5.6-sol".
    model_id: str
    # Resolved transport lane: "openrouter" | "openai" | ... | "local" for API
    # routes (``provider_for_model`` vocabulary), or the OPAQUE harness route id
    # on delegated agent-session lanes (never interpreted — AGENTS.md).
    provider_route: str
    # Which configured credential/profile serves the call ("" = the provider default).
    credential_ref: str = ""
    # Normalized reasoning-effort label ("" when N/A at this seam).
    effort: str = ""
    # Tokens; 0 = unknown (fail-open per the cost-unknown rule — windows stay
    # Capability Evidence's fact, this seam never probes for one).
    context_window: int = 0


def _parse_model_list(value: str) -> list[str]:
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _main_model() -> str:
    return (
        str(runtime_setting("OUROBOROS_MODEL", "") or "").strip()
        or str(SETTINGS_DEFAULTS["OUROBOROS_MODEL"])
    )


def get_light_model() -> str:
    """Light slot; empty falls back to Main (heavy/consciousness stay empty->main)."""
    return str(runtime_setting("OUROBOROS_MODEL_LIGHT", "") or "").strip() or _main_model()


def safety_route(read=None) -> tuple[str, bool]:
    """The Supervisor's effective model and lane, from the same choice for a document and a live send; a local
    lane's model goes without the label a followed slot may carry."""
    from ouroboros.route_choice import _runtime, following_route

    model, local = following_route("safety", read=_runtime if read is None else read)
    return (model.removesuffix(" (local)") if local else model), local


@dataclasses.dataclass
class SafetySlotWatch:
    """The selected or last applied Safety slot, distinct from a local fallback it might send to."""

    binding: tuple[str, bool, str]


SAFETY_SLOT_WATCH: ContextVar[SafetySlotWatch | None] = ContextVar("safety_slot_watch", default=None)


@contextmanager
def safety_slot_watch(watch: SafetySlotWatch | None):
    token = SAFETY_SLOT_WATCH.set(watch)
    try:
        yield
    finally:
        SAFETY_SLOT_WATCH.reset(token)


class WaitTier:
    """The interrupted call's original choice. Keep it in the retry loop, outside the request and the saved override."""

    def __init__(self, values: Mapping):
        self.tier = values.get("processing_preference")
        self.place = self._route(values)
        binding = values.get("processing_connection")
        self.revision = binding[0] if binding and self.tier in ACCELERATED_TIERS else ""
        self.can_bind = "processing_connection" in values

    @staticmethod
    def _route(values: Mapping) -> tuple:
        pin, tier = values.get("model_account_override"), values.get("processing_preference")
        if pin is None and isinstance(tier, ProfileUltrafast):
            pin = tier.route[2]  # Settings will resolve the send. Only an explicit "" means Auto here.
        return (values.get("model"), bool(values.get("use_local", values.get("use_local_model"))),
                str(pin or ""))

    def refused(self, error: Exception) -> WaitTier:
        """Only a physical attempt on the original connection can witness its revision."""
        from ouroboros.provider_connections import refused_dispatch_account

        if not self.revision and self.tier in ACCELERATED_TIERS:
            context = getattr(getattr(error, "physical_attempt_capture", None), "physical_context", None)
            payer = getattr(context, "processing_account", "")
            self.revision = (payer if valid_processing_revision(payer, self.tier, self.place[:2])
                             else refused_dispatch_account(error, *self.place[:2]))
        return self

    @staticmethod
    def matches(revision: str, model: str, local: bool, tier: str = "fast") -> bool:
        """A restored choice and its re-prepared send must still reach the witnessed payer."""
        if local:
            return False
        if isinstance(revision, str) and revision.startswith("remote:"):
            from ouroboros.provider_models import claudexor_engine
            from ouroboros.remote_placement import processing_recipient

            engine = claudexor_engine(model, use_local=False)
            recipient = processing_recipient(engine) if engine else ""
            return bool(recipient and revision == "remote:" + recipient)
        return _current_revision(model, tier, revision)

    def on(self, values: dict, *, passive: bool = False) -> dict:
        """A Switch back can use the original tier. Where known, the refused attempt's API revision must still stand."""
        if self.tier not in ACCELERATED_TIERS:
            return values
        route = self._route(values)
        binding = values.get("processing_connection")
        if passive:
            if values.get("processing_preference") != self.tier:
                return values
            if self.tier == "fast" and binding and binding[0] and binding[0] != self.revision:
                # A followed slot supplied its own choice. Check that payer even if the model stayed put.
                return values if self.matches(binding[0], *route[:2]) else {**values, "processing_preference": ""}
            if not self.revision or (route[:2] != self.place[:2] and not binding):
                from ouroboros.provider_models import payment_source

                source = payment_source(*route[:2])
                local = source == ("local",) or source[:2] == ("claudexor", "")
                if local and self.tier == "fast":
                    return values  # A fresh local or owned subscription choice has no revision.
                if not local and not self.revision:
                    return {**values, "processing_preference": ""}
        tier = tier_on_route(self.tier, self.place, route)
        if tier == "ultrafast" and (self.place != route or (passive and binding and binding[0] != self.revision)):
            tier = ""
        if tier and self.revision:
            if not self.matches(self.revision, *route[:2], tier=self.tier):
                tier = ""
            elif self.can_bind and (not binding or binding[0] != self.revision):
                values = {**values, "processing_connection": (self.revision, "")}
        return {**values, "processing_preference": tier}


def apply_wait_rebind(kwargs: Mapping, binding: tuple[str, bool, str], *, explicit: bool = False,
                      ignored_slot: tuple = ()) -> dict:
    """Refresh a moved slot. An explicit Switch retains only the options the call can take to its new destination."""
    from ouroboros.compatible_profiles import is_acting_round_call, merge_exclusions, settings_pin

    model, local, account = binding
    role = str(kwargs.get("model_role") or "")
    prev = kwargs.get("model_account_override")
    ignored = () if explicit else merge_exclusions(ignored_slot, getattr(prev, "ignored_slot", ()))
    restore_none = prev is None or bool(getattr(prev, "restore_none", False))
    updated = {**kwargs, "model": model, "use_local": local}
    if explicit:
        return WaitTier(kwargs).on({**updated, "model_account_override": str(account)})
    if "model_account_override" in updated or account or ignored:
        updated["model_account_override"] = settings_pin(
            account, (model, bool(local), account), restore_none=restore_none, ignored_slot=ignored,
            acting_pin=getattr(prev, "acting_pin", None) if getattr(prev, "acting_pin", None) is not None else (is_acting_round_call(role) if role else None))
    if "processing_preference" in updated:
        options = updated if "processing_connection" in updated else None
        if options is not None:
            options["processing_connection"] = None
        updated["processing_preference"] = resolve_processing_preference(role, model=model, use_local=local, options=options)
    if role == "safety" and (watch := SAFETY_SLOT_WATCH.get()) is not None:
        watch.binding = binding  # Advance the baseline only after preparing the replacement request.
    return updated


def get_safety_model() -> str:
    """The Safety Supervisor's model labelled for display; a sender takes the pair itself."""
    return local_lane_label(*safety_route())


def get_heavy_model() -> str:
    """Return the heavy (strong acting/coding) lane slot; empty falls back to
    OUROBOROS_MODEL. Renamed from the legacy code slot."""
    return str(runtime_setting("OUROBOROS_MODEL_HEAVY", "") or "").strip() or _main_model()


def get_vision_model() -> str:
    """Return the vision/caption model slot; empty falls back to OUROBOROS_MODEL."""
    return str(runtime_setting("OUROBOROS_MODEL_VISION", "") or "").strip() or _main_model()


def local_lane_label(model: object, use_local: bool) -> str:
    """``model`` as shown: labelled ``" (local)"`` once on our local lane."""
    text = str(model or "").strip()
    return f"{text} (local)" if text and use_local and not text.endswith(" (local)") else text


def own_lane_text(model: object, use_local: bool) -> str:
    """``model`` as a place without a local box saves it (an agent row, Vision's or the Supervisor's own slot), where
    the label is the lane: "" for a network id that itself ends in the label, which such a place would run locally."""
    text = local_lane_label(model, use_local)
    return text if use_local or not text.endswith(" (local)") else ""


def get_image_input_mode() -> str:
    raw = str(runtime_setting("OUROBOROS_IMAGE_INPUT_MODE", SETTINGS_DEFAULTS["OUROBOROS_IMAGE_INPUT_MODE"]) or "").strip().lower()
    return raw if raw in {"auto", "caption", "inline", "off"} else "auto"


def parse_fallback_chain() -> list[str]:
    """Read the ordered chain without deduplication or injection of default routes.

    A saved blank means no cross-model fallback. Only an absent modern key lets
    the legacy singular environment setting supply the chain.
    """
    modern = runtime_setting("OUROBOROS_MODEL_FALLBACKS")
    return _parse_model_list(runtime_setting("OUROBOROS_MODEL_FALLBACK", "") if modern is None else modern)


def get_fallback_models(active_model: str = "") -> list[str]:
    """Return the ordered cross-model resilience CHAIN (deduped, with the active model
    removed so a benchmark all-slots-one-model setup collapses the chain to a no-op)."""
    active = str(active_model or "").strip()
    return list(dict.fromkeys(model for model in parse_fallback_chain() if model and model != active))


# v6.39 slot rename-alias migration (same shape as the retention-key rename):
# OUROBOROS_MODEL_CODE -> _HEAVY, USE_LOCAL_CODE -> USE_LOCAL_HEAVY,
# OUROBOROS_MODEL_FALLBACK -> _FALLBACKS.
_LEGACY_SLOT_RENAMES = (
    ("OUROBOROS_MODEL_CODE", "OUROBOROS_MODEL_HEAVY"),
    ("OUROBOROS_VISION_MODEL", "OUROBOROS_MODEL_VISION"),
    ("USE_LOCAL_CODE", "USE_LOCAL_HEAVY"),
    ("OUROBOROS_MODEL_FALLBACK", "OUROBOROS_MODEL_FALLBACKS"),
)


def migrate_legacy_slot_keys(settings: dict) -> dict:
    """In-place settings migration before defaults merge: promote legacy slot keys without overwriting new ones."""
    for _old, _new in _LEGACY_SLOT_RENAMES:
        if _new not in settings and _old in settings:
            settings[_new] = settings[_old]
        settings.pop(_old, None)
    return settings


def get_consciousness_model() -> str:
    """Return the high-horizon background-consciousness model slot."""
    return str(runtime_setting("OUROBOROS_MODEL_CONSCIOUSNESS", "") or "").strip() or _main_model()
