"""Canonical ``OUROBOROS_SUBAGENTS`` parser, normalizer, and legacy reader."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from ouroboros.route_spec import (
    ROUTE_KIND_AGENT_SESSION,
    ROUTE_KIND_API_MODEL,
    RouteSpec,
    parse_route_spec,
    route_spec_dict,
    validate_compound_session_effort,
)

SUBAGENTS_SETTING = "OUROBOROS_SUBAGENTS"
SUBAGENTS_RECEIPT_KEY = "OUROBOROS_SUBAGENT_PRESET_RECEIPT"
# The one ceiling of the catalog AND of a review wave (the review pool IS the
# marked part of this catalog, so the former per-lane caps fold into it). Every
# saved row counts, switched off or not; web/modules/subagents_settings.js
# MAX_AVAILABLE_SUBAGENTS is the editor's copy and must equal it.
MAX_CONFIGURED_SUBAGENTS = 50
# Delivery of an ``api_model`` row when it reviews: ``native`` reads the subject
# with its own tool rounds, ``packet`` receives the assembled pack. A session row
# always retrieves, so the field is meaningless (and refused) there.
REVIEW_DELIVERY_NATIVE = "native"
REVIEW_DELIVERY_PACKET = "packet"
REVIEW_DELIVERIES = (REVIEW_DELIVERY_NATIVE, REVIEW_DELIVERY_PACKET)
# Birth marker of a row the runtime minted: from
# a former review lane (the one-time migration) or from the factory panel.
MINTED_FROM_REVIEW_LANE = "review_lane"
MINTED_FROM_FACTORY_DEFAULT = "factory_default"
MINTED_FROM_VALUES = (MINTED_FROM_REVIEW_LANE, MINTED_FROM_FACTORY_DEFAULT)
SESSION_ACCESS_PROFILES = ("workspace_write", "full")  # profiles with technical write access
SESSION_ACCESS_CHOICES = ("readonly", *SESSION_ACCESS_PROFILES)
SESSION_ACCESS_LOWERING = ("readonly", "workspace_write")
# Removal marker, not a runtime gate: the singleton/Heavy reader is intentionally
# one compatibility window rather than a permanent second configuration system.
LEGACY_SUBAGENT_COMPATIBILITY = "remove_after_next_minor_release"

SOURCE_CONFIGURED = "configured"
SOURCE_ONBOARDING_DEFAULT = "onboarding_default"
SOURCE_LEGACY_MIGRATED = "legacy_migrated"
SOURCE_UNDECIDED = "undecided"
SOURCE_INVALID = "invalid"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_TOP_KEYS = frozenset({"enabled", "items"})
_ROW_KEYS = frozenset({
    "subagent_id", "name", "recommended_use", "route", "effort", "processing_preference", "access", "enabled",
    "review_eligible", "rechecks_flags", "delivery", "minted_from",
    # `coupling_focus` (a row's standing coupling brief) is NOT a key yet: step R
    # decides whether it exists; the parser must refuse it until then.
})
_ROUTE_ALIASES = {
    ROUTE_KIND_API_MODEL: ROUTE_KIND_API_MODEL,
    ROUTE_KIND_AGENT_SESSION: ROUTE_KIND_AGENT_SESSION,
}

PRIMARY_RECOMMENDATION = (
    "Use for substantial implementation, difficult debugging, research synthesis, and "
    "end-to-end ownership. Prefer when overall quality and continuity matter more than speed."
)
SCOUT_RECOMMENDATION = (
    "Use for fast repository exploration, web research, test triage, and concise evidence "
    "gathering. Prefer when speed and low cost matter more than deep implementation."
)
INDEPENDENT_RECOMMENDATION = (
    "Use for alternative designs, ambiguous product decisions, adversarial critique, and a "
    "genuinely independent second opinion. Ask it to challenge the current approach rather "
    "than repeat it."
)
ALTERNATIVE_RECOMMENDATION = (
    "Use as an alternative capable agent when its model, availability, or perspective fits "
    "the task better than the primary choice. State why you are choosing it."
)


@dataclass(frozen=True)
class ConfiguredSubagent:
    # Hidden stored join key (reviewer-slot references, snapshots, custody and
    # history follow the ROW through it). What minds and owners are shown is
    # `subagent_handle`, a projection of the route: a role-shaped id rotted the
    # same way the retired `name` did once the owner re-pointed the row.
    subagent_id: str
    # Retired semantic field (owner decision 1=A, 2026-08-30): a second
    # human-facing label beside recommended_use rotted against route edits
    # (the shipped "Fast scout" incident). The parser accepts legacy values
    # and drops them; recommended_use is the ONE semantic field.
    name: str = ""
    recommended_use: str = ""
    route: RouteSpec = None  # type: ignore[assignment]
    effort: str = ""
    processing_preference: str = ""
    access: str = "full"
    # Owner's per-row switch, distinct from the list-level `enabled` and from
    # live availability: a disabled row keeps its complete configuration and
    # stays editable, but no NEW use (delegation or reviewer reference) may
    # select it. Absent in older saved bytes, which means enabled.
    enabled: bool = True
    # The owner's review mark: an enabled, marked row is a seat of the review
    # pool (every review surface reads the pool; nothing else configures a
    # reviewer). Absent in older saved bytes, which means unmarked.
    review_eligible: bool = False
    rechecks_flags: bool = False
    # ``native``/``packet`` on an api_model row (see REVIEW_DELIVERIES); "" on a
    # session row, which always retrieves. Absent in saved bytes means native.
    delivery: str = ""
    # ``review_lane``/``factory_default`` on some runtime-minted rows; empty does
    # not establish authorship. Round-trips as saved.
    minted_from: str = ""


@dataclass(frozen=True)
class ConfiguredSubagents:
    enabled: bool
    items: tuple[ConfiguredSubagent, ...]


@dataclass(frozen=True)
class ConfiguredSubagentsResolution:
    config: Optional[ConfiguredSubagents]
    source: str
    diagnostic: str = ""
    raw: Any = None


def _effort(raw: Any, where: str) -> str:
    if raw is None or raw == "":
        return ""
    if not isinstance(raw, str):
        raise ValueError(f"{SUBAGENTS_SETTING}: {where}.effort must be a string")
    effort = raw.strip().lower()
    from ouroboros.config import EFFORT_SCALE

    if effort not in EFFORT_SCALE:
        raise ValueError(
            f"{SUBAGENTS_SETTING}: {where} names an unknown effort {effort!r}; valid: {', '.join(EFFORT_SCALE)}"
        )
    return effort


def _validate_session_target(route: RouteSpec, where: str) -> None:
    """Validate the Available-subagent ``harness[=model]`` public grammar.

    Both actor and reviewer rows use the shared strict route shape. Task actors
    additionally validate executable target grammar: a legacy ``:effort``
    suffix, an empty side of ``=``, or multiple separators would otherwise be
    canonically persisted and fail only after dispatch.
    """
    if not route.is_session:
        return
    target = route.target_id
    if any(ch.isspace() for ch in target) or ":" in target:
        raise ValueError(
            f"{SUBAGENTS_SETTING}: {where} session target must use harness[=model] without whitespace or legacy ':effort'"
        )
    if target.count("=") > 1:
        raise ValueError(
            f"{SUBAGENTS_SETTING}: {where} session target must contain at most one '='"
        )
    harness, separator, model = target.partition("=")
    if not _ID_RE.fullmatch(harness):
        raise ValueError(
            f"{SUBAGENTS_SETTING}: {where} session harness must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}"
        )
    if separator and not model:
        raise ValueError(f"{SUBAGENTS_SETTING}: {where} session model is empty")


def _parse_payload(raw: Any) -> Mapping[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{SUBAGENTS_SETTING} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{SUBAGENTS_SETTING} must be a JSON object")
    return raw


def parse_configured_subagents(raw: Any) -> ConfiguredSubagents:
    """Strict parser for stored JSON strings and owner-supplied JSON objects.

    The list-level and per-row ``enabled`` must be booleans (a row omitting it is
    enabled). A session row's ``access`` defaults to ``full``; an API row has none
    and refuses the key.
    """
    from ouroboros.model_slots import normalize_processing_preference

    payload = _parse_payload(raw)
    unknown = sorted(set(payload) - _TOP_KEYS)
    if unknown:
        raise ValueError(f"{SUBAGENTS_SETTING} has unknown top-level keys: {unknown}")
    if not isinstance(payload.get("enabled"), bool):
        raise ValueError(f"{SUBAGENTS_SETTING}.enabled must be a boolean")
    rows = payload.get("items")
    if not isinstance(rows, list):
        raise ValueError(f"{SUBAGENTS_SETTING}.items must be an array")
    if len(rows) > MAX_CONFIGURED_SUBAGENTS:
        raise ValueError(f"{SUBAGENTS_SETTING}.items has {len(rows)} rows; maximum is {MAX_CONFIGURED_SUBAGENTS}")

    seen: set[str] = set()
    items: list[ConfiguredSubagent] = []
    for index, row in enumerate(rows):
        where = f"items[{index}]"
        if not isinstance(row, dict):
            raise ValueError(f"{SUBAGENTS_SETTING}: {where} is not an object")
        unknown = sorted(set(row) - _ROW_KEYS)
        if unknown:
            raise ValueError(f"{SUBAGENTS_SETTING}: {where} has unknown keys: {unknown}")
        row_id = row.get("subagent_id")
        if not isinstance(row_id, str) or not _ID_RE.fullmatch(row_id.strip()):
            raise ValueError(f"{SUBAGENTS_SETTING}: {where}.subagent_id must match [A-Za-z0-9][A-Za-z0-9_.-]{{0,63}}")
        row_id = row_id.strip()
        if row_id in seen:
            raise ValueError(f"{SUBAGENTS_SETTING}: subagent_id {row_id!r} appears twice")
        seen.add(row_id)
        raw_name = row.get("name", "")
        if not isinstance(raw_name, str):
            raise ValueError(f"{SUBAGENTS_SETTING}: {where}.name must be a string")
        if not isinstance(row.get("recommended_use"), str):
            raise ValueError(f"{SUBAGENTS_SETTING}: {where}.recommended_use must be a string")
        row_enabled = row.get("enabled", True)
        if not isinstance(row_enabled, bool):
            raise ValueError(f"{SUBAGENTS_SETTING}: {where}.enabled must be a boolean")
        # Legacy `name` values are accepted and DROPPED (retired field): the
        # next serialize omits the key, which is the whole migration.
        route = parse_route_spec(
            row.get("route"),
            setting=SUBAGENTS_SETTING,
            where=where,
            kind_aliases=_ROUTE_ALIASES,
            pin_key="credential_profile_id",
            reject_unknown=True,
            strict_strings=True,
            reject_api_pin=True,
        )
        _validate_session_target(route, where)
        access = row.get("access", "full") if route.is_session else ""
        if route.is_session and (not isinstance(access, str) or access not in SESSION_ACCESS_CHOICES):
            raise ValueError(f"{SUBAGENTS_SETTING}: {where}.access must be readonly, workspace_write or full")
        if "access" in row and not route.is_session:
            raise ValueError(f"{SUBAGENTS_SETTING}: {where}.access is meaningful only for agent_session")
        effort = _effort(row.get("effort"), where)
        validate_compound_session_effort(
            route, effort, setting=SUBAGENTS_SETTING, where=where,
        )
        review_eligible = row.get("review_eligible", False)
        if not isinstance(review_eligible, bool):
            raise ValueError(f"{SUBAGENTS_SETTING}: {where}.review_eligible must be a boolean")
        rechecks = row.get("rechecks_flags", False)
        if not isinstance(rechecks, bool):
            raise ValueError(f"{SUBAGENTS_SETTING}: {where}.rechecks_flags must be a boolean")
        delivery = _delivery(row, route, where)
        if rechecks and (route.kind != ROUTE_KIND_API_MODEL or delivery != REVIEW_DELIVERY_PACKET):
            raise ValueError(f"{SUBAGENTS_SETTING}: rechecks_flags requires an api_model row with packet delivery")
        if rechecks and any(item.rechecks_flags for item in items):
            raise ValueError(f"{SUBAGENTS_SETTING}: at most one row may recheck flags")
        items.append(
            ConfiguredSubagent(
                subagent_id=row_id,
                recommended_use=row["recommended_use"],
                route=route,
                effort=effort,
                processing_preference=normalize_processing_preference(row.get("processing_preference")),
                access=access,
                enabled=row_enabled,
                review_eligible=review_eligible,
                rechecks_flags=rechecks,
                delivery=delivery,
                minted_from=_minted_from(row.get("minted_from", ""), where),
            )
        )
    return ConfiguredSubagents(enabled=payload["enabled"], items=tuple(items))


def _delivery(row: Mapping[str, Any], route: RouteSpec, where: str) -> str:
    """``native``/``packet`` for an api row (absent = native); refused on a session row."""
    if route.is_session:
        if "delivery" in row:
            raise ValueError(
                f"{SUBAGENTS_SETTING}: {where}.delivery is meaningful only for api_model (a session row always retrieves)"
            )
        return ""
    raw = row.get("delivery", REVIEW_DELIVERY_NATIVE)
    if not isinstance(raw, str) or raw.strip().lower() not in REVIEW_DELIVERIES:
        raise ValueError(f"{SUBAGENTS_SETTING}: {where}.delivery must be native or packet")
    return raw.strip().lower()


def _minted_from(raw: Any, where: str) -> str:
    if raw is None or raw == "":
        return ""
    if not isinstance(raw, str) or raw.strip() not in MINTED_FROM_VALUES:
        raise ValueError(f"{SUBAGENTS_SETTING}: {where}.minted_from must be review_lane or factory_default")
    return raw.strip()


def configured_subagents_dict(config: ConfiguredSubagents) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for row in config.items:
        payload: dict[str, Any] = {
            "subagent_id": row.subagent_id,
            "recommended_use": row.recommended_use,
            "route": route_spec_dict(
                row.route,
                api_kind=ROUTE_KIND_API_MODEL,
                pin_key="credential_profile_id",
                placement=False,
            ),
        }
        if row.effort:
            payload["effort"] = row.effort
        if row.processing_preference:
            payload["processing_preference"] = row.processing_preference
        # A saved lower choice must not become the full default on its next read.
        if row.route.is_session:
            payload["access"] = row.access
        # Omitted while true: an existing roster's canonical bytes — and every
        # fingerprint, receipt and snapshot bound to them — are unchanged by
        # this field. Only an owner-disabled row writes it, and changing its
        # fingerprint is the honest consequence of a changed configuration.
        if not row.enabled:
            payload["enabled"] = False
        # The review fields follow the same rule: defaults (unmarked, native,
        # no birth marker) are not written, so a document saved before they
        # existed serializes to the same bytes.
        if row.review_eligible:
            payload["review_eligible"] = True
        if row.rechecks_flags:
            payload["rechecks_flags"] = True
        if row.delivery == REVIEW_DELIVERY_PACKET:
            payload["delivery"] = REVIEW_DELIVERY_PACKET
        if row.minted_from:
            payload["minted_from"] = row.minted_from
        items.append(payload)
    return {"enabled": config.enabled, "items": items}


def serialize_configured_subagents(config: ConfiguredSubagents) -> str:
    return json.dumps(
        configured_subagents_dict(config),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=False,
    )


def normalize_configured_subagents(raw: Any) -> tuple[ConfiguredSubagents, str]:
    config = parse_configured_subagents(raw)
    return config, serialize_configured_subagents(config)


def canonical_subagents(raw: Any) -> str:
    """A catalog's canonical text, posted object and stored text alike; ``""`` when nothing valid is there."""
    try:
        return normalize_configured_subagents(raw)[1]
    except ValueError:
        return ""


def configured_subagents_fingerprint(config: ConfiguredSubagents) -> str:
    return hashlib.sha256(serialize_configured_subagents(config).encode("utf-8")).hexdigest()


def engine_identity(row: ConfiguredSubagent, settings: Mapping[str, Any]) -> dict[str, str]:
    """EFFECTIVE execution-affecting facts of ONE saved row under ``settings``.

    Exactly what ``subagent_runtime.select_subagent_snapshot`` freezes and
    ``subagent_history.execution_identity`` reads back: processing is resolved
    (the row's own value, else the inherited one) and a session's access is
    explicit, so a live row, its snapshot and its history row share one identity.
    """
    from ouroboros.model_slots import resolve_processing_preference

    return {
        "kind": row.route.kind,
        "target_id": row.route.target_id,
        "credential_profile_id": row.route.credential_profile_id,
        "effort": row.effort,
        "processing_preference": resolve_processing_preference(
            override=row.processing_preference or None, settings=dict(settings)),
        **({"access": row.access} if row.route.is_session else {}),
        # Where a session runs is execution identity; a local row's identity keeps its old shape.
        **{key: value for key, value in (("engine", row.route.engine), ("workspace", row.route.workspace)) if value},
    }


def engine_handle(identity: Mapping[str, Any]) -> str:
    """The ONE name of an engine on every surface: its route target plus its facets.

    A pure function of one identity (a live row, a frozen snapshot or a history
    record), so a neighbour row can never rename it and the past is never
    relabelled from the live roster. Facets, in fixed order: a remote session's
    place (``on:<engine>[:<workspace>]``), effort, session access, account pin
    as ``@<profile>``, processing — each omitted at its baseline (the owned
    engine, ``full`` access, ``standard`` processing). Compared, never parsed.
    """
    access = str(identity.get("access") or "") if identity.get("kind") == ROUTE_KIND_AGENT_SESSION else ""
    pin = str(identity.get("credential_profile_id") or "")
    processing = str(identity.get("processing_preference") or "")
    engine, workspace = str(identity.get("engine") or ""), str(identity.get("workspace") or "")
    facets = (
        # Where a session runs: a named remote engine (``on:<engine>``), in one of its declared workspaces when set.
        f"on:{engine}" + (f":{workspace}" if workspace else "") if engine else "",
        str(identity.get("effort") or ""),
        "" if access == "full" else access,
        f"@{pin}" if pin else "",
        "" if processing == "standard" else processing,
    )
    return "/".join(part for part in (str(identity.get("target_id") or ""), *facets) if part)


def subagent_handle(row: ConfiguredSubagent, settings: Mapping[str, Any]) -> str:
    return engine_handle(engine_identity(row, settings))


def roster_handles(config: ConfiguredSubagents, settings: Mapping[str, Any]) -> dict[str, str]:
    """Stored id -> the handle the LIVE roster shows and the tools accept.

    Save-time uniqueness keeps handles distinct; rows that still share one
    (twins saved before that rule) are told apart by their stored key as
    ``<handle>~<subagent_id>`` — never by list order, which is not durable.
    """
    base = {row.subagent_id: subagent_handle(row, settings) for row in config.items}
    counts = Counter(base.values())
    return {
        row_id: f"{handle}~{row_id}" if counts[handle] > 1 else handle
        for row_id, handle in base.items()
    }


def resolve_roster_selector(
    config: ConfiguredSubagents, selector: str, settings: Mapping[str, Any],
) -> tuple[Optional[ConfiguredSubagent], str, str]:
    """``(row, "", "")`` for a handle, else a stored id; ``(None, code, detail)`` otherwise.

    Stored ids stay accepted forever, silently (cached prompts, old habits). A
    selector that is one row's handle AND a different row's stored id is refused
    naming both — never a silent pick. The row switch is NOT consulted here: a
    switched-off row still resolves, so its caller can refuse it as itself
    rather than as unknown; only the choice set an unknown selector is offered
    lists enabled rows.
    """
    handles = roster_handles(config, settings)
    named = next((row for row in config.items if handles[row.subagent_id] == selector), None)
    stored = next((row for row in config.items if row.subagent_id == selector), None)
    if named is not None and stored is not None and named is not stored:
        return None, "subagent_selector_conflict", (
            f"{selector!r} is ambiguous: it is the handle of the row stored as "
            f"{named.subagent_id!r} and the stored id of the row whose handle is "
            f"{handles[stored.subagent_id]!r}; pass one of those two values instead.")
    row = named or stored
    if row is None:
        offered = ", ".join(repr(handles[item.subagent_id]) for item in config.items if item.enabled)
        return None, "unknown_subagent_id", (
            f"No configured subagent is named {selector!r}. Available: {offered or 'none enabled'}.")
    return row, "", ""


def roster_engine_keys(config: ConfiguredSubagents, settings: Mapping[str, Any], *,
                       review: bool = False) -> tuple[Optional[tuple[str, str]], ...]:
    """Compare effective assignments in row order; a review seat does not inherit the session default."""
    from ouroboros.remote_placement import assignment_facets, with_computers

    def key(row):
        facets = assignment_facets(row.subagent_id, row.route, settings, review=review)
        return None if facets is None else (row.route.kind, engine_handle({**engine_identity(row, settings), **facets}))

    return tuple(key(row) for row in with_computers(config, settings, for_comparison=True).items)


def validate_unique_engines(config: ConfiguredSubagents, settings: Mapping[str, Any]) -> None:
    """SAVE-path rule: two rows of one kind may not share a handle (reads stay tolerant).

    The handle IS the engine with baselines folded, so an unset row and an
    explicit row with the same effective value are one engine, and no two saved
    rows without a birth marker can carry the same name. Two deliberate exceptions,
    both about the review pool (THESIS: a reviewer's two seats are the owner's
    honest choice): the twins are BOTH marked review-eligible (the same engine
    judging twice, e.g. once by packet and once natively), or at least one of
    them is a row the runtime minted (``minted_from``) — the migration kept
    what a lane ran beside the owner's own row of that engine, or beside its
    own reviewer row (a former direct advisory or deep-review seat that
    coincided with a direct triad seat: one marked reviewer, one unmarked
    helper, both minted). Such a pair must survive an ordinary description edit
    without deleting a row or changing an engine; twins share a handle as
    ``<handle>~<id>``.
    """
    seen: dict[tuple[str, str], tuple[int, ConfiguredSubagent]] = {}
    for index, (row, key) in enumerate(zip(config.items, roster_engine_keys(config, settings))):
        if key is None:
            continue
        if key in seen:
            first_index, first = seen[key]
            if (row.review_eligible and first.review_eligible) or row.minted_from or first.minted_from:
                continue
            raise ValueError(
                f"{SUBAGENTS_SETTING}: items[{index}] runs the same engine as items[{first_index}] "
                f"({key[1]}); change its model, effort, access, account or processing, or remove it"
            )
        seen[key] = (index, row)


def roster_save_error(raw: Any, stored_settings: Mapping[str, Any], body: Mapping[str, Any]) -> str:
    """The one SAVE-path judge of engine uniqueness; ``""`` means acceptable.

    Judge a changed roster or a changed Engine assignment. Reposting unchanged
    rows and assignments never blocks an unrelated save on older twins.
    """
    from ouroboros.remote_placement import PLACEMENT_KEYS

    if raw in (None, ""):
        return ""
    try:
        config = parse_configured_subagents(raw)
        # Nothing valid stored ("") means this save authors the roster.
        changed = serialize_configured_subagents(config) != canonical_subagents(stored_settings.get(SUBAGENTS_SETTING))
        if not changed and any(key in body for key in PLACEMENT_KEYS):
            changed = roster_engine_keys(config, stored_settings) != roster_engine_keys(config, {**stored_settings, **body})
        if changed:
            validate_unique_engines(config, {**stored_settings, **body})
    except ValueError as exc:
        return str(exc)
    return ""


def _materialized_source(
    settings: Mapping[str, Any], config: ConfiguredSubagents,
) -> str:
    """Recover endpoint-authored provenance only for the exact saved bytes.

    The preset receipt is evidence, never an alternate actor setting.  Its
    source remains meaningful only while its canonical fingerprint still
    matches ``OUROBOROS_SUBAGENTS``; any owner edit makes the materialized
    value ordinary configured intent without needing to delete old evidence.
    """
    raw = settings.get(SUBAGENTS_RECEIPT_KEY)
    try:
        receipt = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return SOURCE_CONFIGURED
    if not isinstance(receipt, Mapping):
        return SOURCE_CONFIGURED
    source = str(receipt.get("source") or "")
    if source not in {SOURCE_ONBOARDING_DEFAULT, SOURCE_LEGACY_MIGRATED}:
        return SOURCE_CONFIGURED
    current = configured_subagents_fingerprint(config)
    if str(receipt.get("available_subagents_fingerprint") or "") != current:
        # Receipts written before the `name` retirement fingerprinted a
        # serialization that still carried that key; those exact bytes are
        # unrecoverable after parse (names are dropped), so the stored hash
        # can never match again on an UNTOUCHED install. The receipt also
        # embeds the rows it shipped: re-read them through the CURRENT parser
        # and compare canonical forms — provenance survives the migration,
        # while any owner edit still downgrades to configured intent.
        embedded = receipt.get("available_subagents")
        if not isinstance(embedded, Mapping):
            return SOURCE_CONFIGURED
        try:
            embedded_config = parse_configured_subagents(dict(embedded))
        except (TypeError, ValueError):
            return SOURCE_CONFIGURED
        if configured_subagents_fingerprint(embedded_config) != current:
            return SOURCE_CONFIGURED
    return source


def _legacy_session(raw: str, profile_id: str) -> ConfiguredSubagent:
    text = raw.strip()
    if any(ch.isspace() for ch in text) or "::" in text:
        raise ValueError("legacy session route contains whitespace or provider syntax")
    route_part, sep, effort = text.rpartition(":")
    if sep and effort.lower() not in _legacy_efforts():
        raise ValueError(f"legacy session effort {effort!r} is invalid")
    if not sep:
        route_part, effort = text, ""
    harness = route_part.partition("=")[0]
    if not _ID_RE.fullmatch(harness) or route_part.count("=") > 1:
        raise ValueError("legacy session route is malformed")
    if "=" in route_part and not route_part.partition("=")[2]:
        raise ValueError("legacy session model is empty")
    return ConfiguredSubagent(
        subagent_id="legacy-session",
        recommended_use=PRIMARY_RECOMMENDATION,
        route=RouteSpec(ROUTE_KIND_AGENT_SESSION, route_part, profile_id),
        effort=effort.lower(),
    )


def _legacy_efforts() -> set[str]:
    from ouroboros.config import EFFORT_SCALE

    return set(EFFORT_SCALE)


def resolve_configured_subagents(
    settings: Mapping[str, Any],
    *,
    default_candidate: Optional[ConfiguredSubagents] = None,
) -> ConfiguredSubagentsResolution:
    """Read new config first, then the bounded singleton/Heavy/Light migration."""
    raw_new = settings.get(SUBAGENTS_SETTING)
    if raw_new not in (None, ""):
        try:
            from ouroboros.remote_placement import with_computers

            config = with_computers(parse_configured_subagents(raw_new), settings)
            return ConfiguredSubagentsResolution(
                config,
                _materialized_source(settings, config),
                raw=raw_new,
            )
        except ValueError as exc:
            return ConfiguredSubagentsResolution(
                None,
                SOURCE_INVALID,
                str(exc),
                raw=raw_new,
            )

    raw_legacy = str(settings.get("OUROBOROS_SUBAGENT_HARNESS") or "").strip()
    if raw_legacy.lower() == "off":
        items: list[ConfiguredSubagent] = []
        _append_legacy_model_rows(items, settings)
        return ConfiguredSubagentsResolution(
            ConfiguredSubagents(enabled=False, items=tuple(items[:MAX_CONFIGURED_SUBAGENTS])),
            SOURCE_LEGACY_MIGRATED,
            raw=raw_legacy,
        )
    if raw_legacy:
        try:
            primary = _legacy_session(
                raw_legacy,
                str(settings.get("OUROBOROS_SUBAGENT_PROFILE") or "").strip(),
            )
        except ValueError as exc:
            return ConfiguredSubagentsResolution(
                None,
                SOURCE_INVALID,
                f"OUROBOROS_SUBAGENT_HARNESS migration failed: {exc}",
                raw=raw_legacy,
            )
        if default_candidate is not None:
            # The Settings preview composes this candidate through the same
            # linear compiler as onboarding.  Keep its canonical ids/order and
            # append only a distinct custom legacy Heavy actor.
            items = list(default_candidate.items)
            primary_identity = (
                primary.route.kind,
                primary.route.target_id,
                primary.route.credential_profile_id,
            )
            if not any(
                (
                    row.route.kind,
                    row.route.target_id,
                    row.route.credential_profile_id,
                ) == primary_identity
                for row in items
            ):
                items.insert(0, primary)
            _append_legacy_model_rows(items, settings, include_ids={"legacy-heavy"})
        else:
            items = [primary]
            _append_legacy_model_rows(items, settings, include_ids={"legacy-heavy"})
            _append_legacy_model_rows(items, settings, include_ids={"fast-scout"})
        return ConfiguredSubagentsResolution(
            ConfiguredSubagents(enabled=True, items=tuple(items[:MAX_CONFIGURED_SUBAGENTS])),
            SOURCE_LEGACY_MIGRATED,
            raw=raw_legacy,
        )

    items: list[ConfiguredSubagent] = []
    _append_legacy_model_rows(items, settings, include_ids={"legacy-heavy"})
    if default_candidate is not None:
        _append_candidate_rows(items, default_candidate.items)
    if items:  # the Light stand-in joins another actor, never in place of a Main without access
        _append_legacy_model_rows(items, settings, include_ids={"fast-scout"})
    if items:
        return ConfiguredSubagentsResolution(
            make_configured_subagents(
                items[:MAX_CONFIGURED_SUBAGENTS],
                enabled=default_candidate.enabled if default_candidate is not None else True,
            ),
            SOURCE_UNDECIDED,
            raw=raw_legacy,
        )
    return ConfiguredSubagentsResolution(None, SOURCE_UNDECIDED, raw=raw_legacy)


def resolve_settings_subagent_candidate(
    settings: Mapping[str, Any],
) -> tuple[ConfiguredSubagentsResolution, tuple[dict[str, Any], ...]]:
    """Resolve the read-only Settings draft, including pure API/local defaults.

    This is presentation-time candidate construction, not runtime enablement:
    ``SOURCE_UNDECIDED`` remains unsaved and invisible to new-ID dispatch until
    an Agents edit saved in Settings or onboarding completion materializes it.
    """
    default_candidate = None
    diagnostics: list[dict[str, Any]] = []
    legacy = str(settings.get("OUROBOROS_SUBAGENT_HARNESS") or "").strip()
    if settings.get(SUBAGENTS_SETTING) in (None, "") and legacy.lower() != "off":
        from ouroboros.subscription_install_presets import compile_available_subagents

        session_rows: tuple[dict[str, Any], ...] = ()
        migration_valid = True
        if legacy:
            try:
                primary = _legacy_session(
                    legacy,
                    str(settings.get("OUROBOROS_SUBAGENT_PROFILE") or "").strip(),
                )
            except ValueError:
                # ``resolve_configured_subagents`` below owns the precise
                # fail-closed diagnostic and preserves the malformed bytes.
                migration_valid = False
            else:
                session_rows = ({
                    "harness": primary.route.target_id.partition("=")[0],
                    "target_id": primary.route.target_id,
                    "credential_profile_id": primary.route.credential_profile_id,
                    "effort": primary.effort,
                },)
        if migration_valid:
            default_candidate, compiler_diagnostics = compile_available_subagents(
                session_rows,
                settings,
            )
            diagnostics.extend(compiler_diagnostics)
    resolution = resolve_configured_subagents(settings, default_candidate=default_candidate)
    if resolution.diagnostic:
        diagnostics.insert(0, {
            "code": "configured_subagents_invalid",
            "message": resolution.diagnostic,
        })
    return resolution, tuple(diagnostics)


def _append_legacy_model_rows(
    items: list[ConfiguredSubagent],
    settings: Mapping[str, Any],
    *,
    include_ids: Optional[set[str]] = None,
) -> None:
    from ouroboros.provider_models import model_has_credentials_in_settings

    # A legacy row is an unpinned stand-in for its model: a row already running that model,
    # in whatever binding (a compiled role row carries its role's pin), covers it.
    seen = {(row.route.kind, row.route.target_id) for row in items}
    heavy = _legacy_model_target(settings, "HEAVY", "OUROBOROS_MODEL_HEAVY")
    if str(settings.get("OUROBOROS_MODEL_LIGHT") or "").strip():
        light = _legacy_model_target(settings, "LIGHT", "OUROBOROS_MODEL_LIGHT")
    else:  # an empty Light is Main's model on the lane the one rule gives it (its own box under a cloud Main)
        from ouroboros.model_slots import local_lane_label
        from ouroboros.route_choice import following_route

        light = local_lane_label(settings.get("OUROBOROS_MODEL"), following_route("light", read=settings.get)[1])
    for row_id, recommendation, model, effort in (  # Auto rows: the owner's effort range decides
        ("legacy-heavy", PRIMARY_RECOMMENDATION, heavy, ""),
        ("fast-scout", SCOUT_RECOMMENDATION, light, ""),
    ):
        if include_ids is not None and row_id not in include_ids:
            continue
        identity = (ROUTE_KIND_API_MODEL, model)
        if (
            not model
            or identity in seen
            or (row_id == "fast-scout" and not model_has_credentials_in_settings(model, dict(settings)))
        ):
            continue
        used_ids = {row.subagent_id for row in items}
        safe_id = row_id
        suffix = 2
        while safe_id in used_ids:
            safe_id = f"{row_id}-{suffix}"
            suffix += 1
        items.append(
            ConfiguredSubagent(
                subagent_id=safe_id,
                recommended_use=recommendation,
                route=RouteSpec(ROUTE_KIND_API_MODEL, model),
                effort=effort,
            )
        )
        seen.add(identity)


def _append_candidate_rows(
    items: list[ConfiguredSubagent],
    candidates: Sequence[ConfiguredSubagent],
) -> None:
    """Merge compiler defaults after preserved legacy intent, each as compiled (its whole
    binding; the compiler already made them distinct). A model a preserved legacy row runs
    stays that row's, as for ``_append_legacy_model_rows``."""
    legacy = {(row.route.kind, row.route.target_id) for row in items}
    used_ids = {row.subagent_id for row in items}
    for candidate in candidates:
        if (candidate.route.kind, candidate.route.target_id) in legacy:
            continue
        row_id = candidate.subagent_id
        suffix = 2
        while row_id in used_ids:
            row_id = f"{candidate.subagent_id}-{suffix}"
            suffix += 1
        items.append(
            ConfiguredSubagent(
                subagent_id=row_id,
                recommended_use=candidate.recommended_use,
                route=candidate.route,
                effort=candidate.effort,
                processing_preference=candidate.processing_preference,
                access=candidate.access,
                enabled=candidate.enabled,
            )
        )
        used_ids.add(row_id)


def _legacy_model_target(settings: Mapping[str, Any], slot: str, key: str) -> str:
    model = str(settings.get(key) or "").strip()
    local = str(settings.get(f"USE_LOCAL_{slot}") or "").strip().lower()
    if local not in {"1", "true", "yes", "on"}:
        return model
    if not model:
        return ""
    return model if model.endswith(" (local)") else f"{model} (local)"


def make_configured_subagents(
    rows: Sequence[ConfiguredSubagent],
    *,
    enabled: bool = True,
) -> ConfiguredSubagents:
    """Compiler helper that still validates through the public strict parser."""
    candidate = ConfiguredSubagents(enabled=enabled, items=tuple(rows))
    return parse_configured_subagents(configured_subagents_dict(candidate))


__all__ = [
    "ALTERNATIVE_RECOMMENDATION",
    "ConfiguredSubagent",
    "ConfiguredSubagents",
    "ConfiguredSubagentsResolution",
    "INDEPENDENT_RECOMMENDATION",
    "LEGACY_SUBAGENT_COMPATIBILITY",
    "MAX_CONFIGURED_SUBAGENTS",
    "MINTED_FROM_FACTORY_DEFAULT",
    "MINTED_FROM_REVIEW_LANE",
    "MINTED_FROM_VALUES",
    "PRIMARY_RECOMMENDATION",
    "REVIEW_DELIVERIES",
    "REVIEW_DELIVERY_NATIVE",
    "REVIEW_DELIVERY_PACKET",
    "SCOUT_RECOMMENDATION",
    "SESSION_ACCESS_PROFILES", "SESSION_ACCESS_CHOICES",
    "SESSION_ACCESS_LOWERING",
    "SOURCE_CONFIGURED",
    "SOURCE_INVALID",
    "SOURCE_LEGACY_MIGRATED",
    "SOURCE_ONBOARDING_DEFAULT",
    "SOURCE_UNDECIDED",
    "SUBAGENTS_RECEIPT_KEY",
    "SUBAGENTS_SETTING",
    "canonical_subagents",
    "configured_subagents_dict",
    "configured_subagents_fingerprint",
    "engine_handle",
    "engine_identity",
    "make_configured_subagents",
    "normalize_configured_subagents",
    "parse_configured_subagents",
    "resolve_configured_subagents",
    "resolve_roster_selector",
    "resolve_settings_subagent_candidate",
    "roster_handles",
    "roster_save_error",
    "serialize_configured_subagents",
    "subagent_handle",
    "validate_unique_engines",
]
