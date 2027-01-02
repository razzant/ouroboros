#!/usr/bin/env python3
"""Shared single-model benchmark helper.

A single-model benchmark run pins every model slot to one model and gives the
review pool ``review_slots`` identical seats on that model (default 1), reading
their subject as an ordinary install's reviewer does. The pool is the marked rows
of ``OUROBOROS_SUBAGENTS`` — the host never multiplies a seat, so N seats are N
identical catalog rows written here.
Three identical reviewers add latency/cost but no diversity, and a single-model
run cannot achieve reviewer-model diversity anyway; the loud
``single_reviewer_no_diversity`` signal stays on. This is a BENCHMARK
convenience, NOT a claim that review got more reliable.

Delegation has the same purity boundary: the run gets one explicit ``api_model``
Available-subagent row on the measured model. It never inherits install defaults,
an API scout, or a session route. Construction and serialization deliberately use
the runtime's canonical ``OUROBOROS_SUBAGENTS`` encoder rather than a benchmark copy.

Generalized here so the SWE-bench Pro adapter (which builds a settings DICT written
to the container's settings.json) and Terminal-Bench (which mutates ``os.environ``
for a harbor subprocess) can share one definition: pass ``target=<dict>`` for the
former, leave it ``None`` for the latter.
"""
from __future__ import annotations

import json
import os
import pathlib
from dataclasses import replace
from typing import Any, Callable, Mapping, MutableMapping, Optional, Sequence

from ouroboros.configured_subagents import (
    MINTED_FROM_FACTORY_DEFAULT,
    PRIMARY_RECOMMENDATION,
    REVIEW_DELIVERY_PACKET,
    SUBAGENTS_SETTING,
    ConfiguredSubagent,
    ConfiguredSubagents,
    configured_subagents_dict,
    make_configured_subagents,
    normalize_configured_subagents,
    parse_configured_subagents,
    serialize_configured_subagents,
)
from ouroboros.provider_models import provider_for_model
from ouroboros.reviewer_slot_config import ROUTE_KIND_API as REVIEWER_ROUTE_KIND_API
from ouroboros.reviewer_slot_config import review_pool_rows
from ouroboros.route_spec import (
    ROUTE_KIND_AGENT_SESSION,
    ROUTE_KIND_API_MODEL,
    RouteSpec,
    route_spec_dict,
)

from devtools.benchmarks.common.manifests import (
    ACTIVE_MODEL_SLOT_KEYS, MODEL_ROUTE_OPTION_KEYS, MODEL_SLOT_KEYS, SAFETY_RECHECK_KEYS, SAFETY_RECHECK_MODEL,
)

# Every model slot a single-model run pins. Superset that is correct for both the
# settings.json-profile path (SWE-bench Pro) and the forwarded-env path
# (Terminal-Bench); pinning a slot a given adapter ignores is a harmless no-op.
SINGLE_MODEL_SLOT_KEYS = (
    "OUROBOROS_MODEL",
    "OUROBOROS_MODEL_LIGHT",
    "OUROBOROS_MODEL_SAFETY",
    "OUROBOROS_MODEL_FALLBACKS",
    "OUROBOROS_MODEL_CONSCIOUSNESS",
    "OUROBOROS_MODEL_VISION",
    "OUROBOROS_WEBSEARCH_MODEL",
)

BENCHMARK_SUBAGENT_ID = "benchmark-model"
BENCHMARK_REVIEW_ID_PREFIX = "benchmark-review-"
BENCHMARK_REVIEW_RECOMMENDATION = "Fixed-model benchmark reviewer on the measured model"
# The text a packet series' committed settings carry, byte for byte.
BENCHMARK_PACKET_REVIEW_RECOMMENDATION = "Fixed-model benchmark reviewer: packet delivery on the measured model"
# For a benchmark that hides host files from the work. A file-reading reviewer brings its own tools, and they
# inherit neither the task's ``protected_artifacts`` nor its ``disabled_tools`` (``inspection_registry``).
CLEANROOM_REVIEW_DELIVERY = REVIEW_DELIVERY_PACKET
# Preserve the active manifest ordering, but compare only actual model-ID slots.
# Compare a configured Second check without enabling it in pin_single_model.
_ACTIVE_FIXED_MODEL_KEYS = tuple(
    key for key in ACTIVE_MODEL_SLOT_KEYS if key in SINGLE_MODEL_SLOT_KEYS or key == SAFETY_RECHECK_MODEL
)
_ACTIVE_LOCAL_ROUTE_KEYS = (
    "USE_LOCAL_MAIN",
    "USE_LOCAL_LIGHT",
    "USE_LOCAL_FALLBACK",
    "USE_LOCAL_CONSCIOUSNESS",
)


def _benchmark_actor(model: str) -> ConfiguredSubagent:
    """Canonical actor row shared by enabled and explicitly disabled benches."""
    target = str(model or "").strip()
    if not target:
        raise ValueError("single-model benchmark subagent requires a model")
    return ConfiguredSubagent(
        subagent_id=BENCHMARK_SUBAGENT_ID,
        recommended_use=PRIMARY_RECOMMENDATION,
        route=RouteSpec(ROUTE_KIND_API_MODEL, target),
    )


class InvalidBenchmarkRoster(ValueError):
    """A roster failed to parse, distinct from unreadable outer settings or a bad model pin."""


def _roster(raw: Any) -> ConfiguredSubagents:
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return make_configured_subagents(())
    try:
        return parse_configured_subagents(raw)
    except ValueError as exc:
        raise InvalidBenchmarkRoster(str(exc)) from exc


def read_benchmark_settings(path: pathlib.Path | None) -> dict[str, Any]:
    """An absent file contributes no settings. A broken file is not an empty profile."""
    if not path:
        return {}
    try:
        settings = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    if not isinstance(settings, dict):
        raise ValueError("benchmark settings must be a JSON object")
    return settings


def _reviewers(config: ConfiguredSubagents) -> tuple[ConfiguredSubagent, ...]:
    # As in reviewer_slot_config._pool_rows. Keep the actual catalog rows for forwarding,
    # including their route options. The list-level switch governs delegation alone.
    return tuple(row for row in config.items if row.enabled and row.review_eligible)


def declared_review_delivery(raw: Any) -> str:
    """Repeat packet only for a nonempty, unanimously packet active API panel."""
    declared = {row.delivery for row in _reviewers(_roster(raw)) if row.route.kind == ROUTE_KIND_API_MODEL}
    return REVIEW_DELIVERY_PACKET if declared == {REVIEW_DELIVERY_PACKET} else ""


def _benchmark_review_rows(
    model: str, review_slots: int, review_effort: str, review_models: Sequence[str] = (), review_delivery: str = "",
) -> tuple[ConfiguredSubagent, ...]:
    """``review_slots`` identical review-pool seats on the measured model — or
    one seat per model of an explicit ``review_models`` panel (a benchmark whose
    methodology declares a different-model panel, e.g. GAIA ``--review-models``).

    Every seat is an ``api_model`` row marked review-eligible. Without a
    ``review_delivery`` it states none, so the product's default applies and the
    benchmark measures the review an ordinary install runs. A caller names one to
    repeat a series (``declared_review_delivery``) or to keep a cleanroom
    (``CLEANROOM_REVIEW_DELIVERY``). The rows are minted by the benchmark
    compiler (``minted_from``), never authored by an owner, which is also what
    lets them share the actor row's engine under the save rule.
    """
    target = str(model or "").strip()
    if not target:
        raise ValueError("single-model benchmark reviewers require a model")
    effort = str(review_effort or "").strip().lower()
    targets = [str(m or "").strip() for m in review_models if str(m or "").strip()]
    if not targets:
        targets = [target] * max(1, int(review_slots))
    recommendation = (BENCHMARK_PACKET_REVIEW_RECOMMENDATION if review_delivery == REVIEW_DELIVERY_PACKET
                      else BENCHMARK_REVIEW_RECOMMENDATION)
    return tuple(
        ConfiguredSubagent(
            subagent_id=f"{BENCHMARK_REVIEW_ID_PREFIX}{index}",
            recommended_use=recommendation if seat_model == target else "Benchmark reviewer on an alternate model",
            route=RouteSpec(ROUTE_KIND_API_MODEL, seat_model),
            effort=effort,
            review_eligible=True,
            delivery=review_delivery,
            minted_from=MINTED_FROM_FACTORY_DEFAULT,
        )
        for index, seat_model in enumerate(targets, start=1)
    )


def single_model_subagents_setting(
    model: str, *, review_slots: int = 1, review_effort: str = "",
    review_models: Sequence[str] = (), review_delivery: str = "",
) -> str:
    """Canonical Available-subagents value for a fixed-model run: the one
    measured API actor plus ``review_slots`` identical review seats (or the
    explicit ``review_models`` panel, one seat per model)."""
    rows = (_benchmark_actor(model),
            *_benchmark_review_rows(model, review_slots, review_effort, review_models, review_delivery))
    return serialize_configured_subagents(make_configured_subagents(rows))


def disabled_subagents_setting(
    model: str = "", *, review_slots: int = 1, review_effort: str = "", review_delivery: str = "",
) -> str:
    """Canonical explicit-off value, optionally retaining the measured actor row.

    A disabled list still records which API actor the benchmark measured;
    ``enabled=false`` remains the DELEGATION authority. The review pool ignores
    that switch (a marked row reviews whether or not delegation is on), so the
    measured model's review seats ride the disabled document too. The empty
    form stays available for callers that truly have no measured model rather
    than inventing one.
    """
    rows: tuple[ConfiguredSubagent, ...] = ()
    if str(model or "").strip():
        rows = (_benchmark_actor(model),
                *_benchmark_review_rows(model, review_slots, review_effort, review_delivery=review_delivery))
    return serialize_configured_subagents(make_configured_subagents(rows, enabled=False))


def fixed_model_roster_mismatches(
    config: ConfiguredSubagents, model: str, review_delivery: str = "", *, require_delegation: bool = True,
) -> list[str]:
    """Why a parsed roster is NOT the exact fixed-model contract for ``model``.

    The canonical one-model API actor must be present even when the run permits
    switching delegation off. Each enabled marked row
    (the review pool) must be an ``api_model`` seat on the measured model, and of
    ``review_delivery`` where the benchmark requires one. Empty list means the
    roster is the contract (any seat count; ``review_pool`` records the delivery).
    """
    target = str(model or "").strip()
    actor = tuple(row for row in config.items if not row.review_eligible)
    expected = make_configured_subagents((_benchmark_actor(target),))
    mismatches: list[str] = []
    if (require_delegation and not config.enabled) or configured_subagents_dict(
        make_configured_subagents(actor)
    ) != configured_subagents_dict(expected):
        mismatches.append(
            f"{SUBAGENTS_SETTING}: runtime does not expose the exact one-model "
            f"API actor for {target!r}"
        )
    pool = _reviewers(config)
    if not pool:
        mismatches.append(f"{SUBAGENTS_SETTING}: runtime lacks the fixed-model review pool (no enabled marked row)")
    for row in pool:
        if row.route.kind != ROUTE_KIND_API_MODEL or row.route.target_id != target:
            mismatches.append(
                f"{SUBAGENTS_SETTING}: review seat {row.subagent_id!r} routes via {row.route.kind} "
                f"to {row.route.target_id!r}; expected {ROUTE_KIND_API_MODEL} on {target!r}"
            )
        elif review_delivery and row.delivery != review_delivery:
            mismatches.append(
                f"{SUBAGENTS_SETTING}: review seat {row.subagent_id!r} has {row.delivery} delivery; "
                f"this benchmark requires {review_delivery}"
            )
    return mismatches


def container_subagents_setting(model: str, host_raw: Any) -> str:
    """The roster a one-model benchmark CONTAINER runs, derived from the host's.

    The launcher's disabled_tools controls delegation in the container, independently
    of the host's list-level switch. Keep the canonical actor and the host pool's
    enabled API seats (an agent-session seat structurally cannot run in a
    task container: no harness CLI/daemon, no harness credentials in the
    forwarded env — see ``host_pool_session_targets``), and one seat on the
    measured model, reading as the product does by default, when the host
    configured no API seat at all.
    """
    target = str(model or "").strip()
    config = _roster(host_raw)
    api_seats = tuple(row for row in _reviewers(config) if row.route.kind == ROUTE_KIND_API_MODEL)
    # Rebuilding an already pinned roster preserves seat ids, effort and delivery;
    # in particular it never forwards a disabled seat or a session route.
    rows = (_benchmark_actor(target), *(api_seats or _benchmark_review_rows(target, 1, "")))
    return serialize_configured_subagents(make_configured_subagents(rows))


def renamed_subagents_setting(raw: Any, name: Callable[[str], str]) -> str:
    """The same roster with the model of every API row under the name that ``name`` gives it."""
    config = _roster(raw)
    rows = (replace(row, route=replace(row.route, target_id=name(row.route.target_id)))
            if row.route.kind == ROUTE_KIND_API_MODEL else row for row in config.items)
    return serialize_configured_subagents(make_configured_subagents(tuple(rows), enabled=config.enabled))


def host_pool_session_targets(host_raw: Any) -> list[str]:
    """The host review pool's agent-session seats, as their ``harness[=model]``
    targets in row order — the seats a task container cannot run."""
    return [
        row.route.target_id.strip() for row in _reviewers(_roster(host_raw))
        if row.route.kind == ROUTE_KIND_AGENT_SESSION
    ]


def review_pool_projection(raw: Any) -> list[dict[str, Any]]:
    """A container receives just the roster, never the host's computer assignments."""
    return _project_pool({SUBAGENTS_SETTING: raw})


def _project_pool(settings: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Resolve the seats on the supplied settings plane before recording their routes."""
    return [
        {
            "subagent_id": row.subagent_id,
            "route": route_spec_dict(
                RouteSpec(ROUTE_KIND_AGENT_SESSION if row.is_session else ROUTE_KIND_API_MODEL,
                          row.target_id, row.profile_id, engine=row.engine),
                api_kind=REVIEWER_ROUTE_KIND_API,
                pin_key="profile_id",
            ),
            "effort": row.effort,
            "delivery": "session" if row.is_session else row.delivery,
        }
        for row in review_pool_rows(settings)
    ]


def single_model_slot_snapshot(
    model: str,
    *,
    review_slots: int = 1,
    review_effort: str = "",
) -> dict[str, str]:
    """Model-slot manifest projection derived only from the measured CLI model."""
    pinned: dict[str, str] = {}
    pin_single_model(
        model,
        review_slots=review_slots,
        review_effort=review_effort,
        target=pinned,
    )
    return {key: pinned[key] for key in SINGLE_MODEL_SLOT_KEYS if pinned.get(key)}


def runtime_actor_snapshot(
    settings: Mapping[str, Any],
    *,
    expected_model: str,
    expected_light_model: str = "",
    review_delivery: str = "",
    require_delegation: bool = True,
) -> dict[str, Any]:
    """Normalize and compare the actor exposed by a target runtime's settings.

    The caller owns transport and refusal policy.  This helper owns the one canonical parser
    and comparison so ProgramBench and both OSWorld runners cannot disagree about what an
    exact fixed-model actor means.  The returned payload is non-secret and manifest-safe.
    """
    model = str(expected_model or "").strip()
    if not model:
        raise ValueError("runtime actor comparison requires an expected model")
    light_model = str(expected_light_model or "").strip() or model
    if not isinstance(settings, Mapping):
        raise ValueError("runtime settings must be an object")

    active_model_slots = {
        key: str(settings.get(key) or "").strip()
        for key in _ACTIVE_FIXED_MODEL_KEYS
        if str(settings.get(key) or "").strip()
    }
    actual_model = active_model_slots.get("OUROBOROS_MODEL", "")
    mismatches: list[str] = []
    if actual_model != model:
        mismatches.append(
            f"OUROBOROS_MODEL: runtime={actual_model!r} expected={model!r}"
        )
    # Empty optional slots mean "no alternate actor" and are therefore safe, except the web search
    # Model: a blank one plans the legs this mapping's own resolver names (a leg it cannot serve now
    # is still planned; ddgs or a Source no transport serves plans no model).
    # Every non-empty active slot must resolve only to its compiled actor: Light may be an explicit
    # documented helper override, while fallback, reviewer, vision and every other live role stay on
    # Main. ACTIVE_MODEL_SLOT_KEYS deliberately excludes legacy Heavy, so historical settings remain
    # readable without resurrecting it as an execution authority.
    if "OUROBOROS_WEBSEARCH_MODEL" not in active_model_slots:
        from ouroboros.search_routes import resolve_web_search_route

        route = resolve_web_search_route(settings=settings)
        planned = [f"{leg['source']}::{leg['model']}" for leg in route["legs"] + route["unavailable"] if leg["model"]]
        if planned:
            mismatches.append(
                f"OUROBOROS_WEBSEARCH_MODEL: blank under Source {route['source']!r} plans "
                f"{', '.join(planned)}; expected only {model!r} or the ddgs Source"
            )
    for key, raw in active_model_slots.items():
        if key == "OUROBOROS_MODEL":
            continue
        expected = light_model if key == "OUROBOROS_MODEL_LIGHT" else model
        configured = [item.strip() for item in raw.split(",") if item.strip()]
        foreign = [item for item in configured if item != expected]
        if foreign:
            mismatches.append(
                f"{key}: runtime={raw!r} expected empty or only {expected!r}"
            )

    expected_local_routes = {
        key: provider_for_model(
            light_model if key == "USE_LOCAL_LIGHT" else model
        ) == "local"
        for key in _ACTIVE_LOCAL_ROUTE_KEYS
    }
    local_routes = {
        key: str(settings.get(key) or "").strip().lower() in {"1", "true", "yes", "on"}
        for key in _ACTIVE_LOCAL_ROUTE_KEYS
    }
    for key, uses_local in local_routes.items():
        expected_local = expected_local_routes[key]
        if uses_local != expected_local:
            routed_model = light_model if key == "USE_LOCAL_LIGHT" else model
            mismatches.append(
                f"{key}: runtime local route={uses_local!r} expected={expected_local!r} "
                f"for routed model {routed_model!r}"
            )

    # The roster is the one SSOT for both the delegation actor and the review
    # pool (its marked rows). Retired comma keys and the lane-era panel are not
    # execution authorities and are not compared.
    projection: dict[str, Any] = {}
    review_pool: list[dict[str, Any]] = []
    parse_error = ""
    try:
        config, _normalized = normalize_configured_subagents(settings.get(SUBAGENTS_SETTING))
        projection = configured_subagents_dict(config)
        mismatches.extend(fixed_model_roster_mismatches(
            config, model, review_delivery, require_delegation=require_delegation))
        review_pool = _project_pool(settings)
    except ValueError as exc:
        parse_error = str(exc)
        mismatches.append(f"{SUBAGENTS_SETTING}: runtime value invalid: {exc}")
    else:
        for row, seat in zip(_reviewers(config), review_pool):
            actual = seat["route"]["target_id"]
            if row.route.target_id == model and actual != model:
                mismatches.append(f"{SUBAGENTS_SETTING}: review seat {row.subagent_id!r} runs on {actual!r}; expected {model!r}")
    return {
        "model": actual_model,
        "model_slots": active_model_slots,
        "model_route_options": {key: settings[key] for key in MODEL_ROUTE_OPTION_KEYS if key in settings},
        "local_routes": local_routes,
        "review_pool": review_pool,
        "available_subagents": projection,
        "mismatches": mismatches,
        **({"parse_error": parse_error} if parse_error else {}),
    }


def configured_subagents_snapshot(
    settings_path: pathlib.Path | Mapping[str, Any] | None = None,
    *,
    env_overrides: bool = True,
    exact_model: str = "",
    review_slots: int = 1,
    review_effort: str = "",
) -> dict[str, Any]:
    """Canonical non-secret run-manifest projection of the effective actor list.

    ``exact_model`` is the post-CLI-override authority used by fixed-model launchers;
    the settings file (or an already admitted template) then only says whether
    its reviewers were declared packet.
    Otherwise resolution mirrors ``model_slot_snapshot``: environment first for a
    same-process server, settings only for a fresh container. Invalid present config
    raises rather than letting a benchmark record an invented empty/default list.
    """
    settings = settings_path if isinstance(settings_path, Mapping) else read_benchmark_settings(settings_path)
    if exact_model:
        raw: Any = single_model_subagents_setting(
            exact_model, review_slots=review_slots, review_effort=review_effort,
            review_delivery=declared_review_delivery(settings.get(SUBAGENTS_SETTING)))
    else:
        raw = os.environ.get(SUBAGENTS_SETTING) if env_overrides else None
        if raw is None:
            raw = settings.get(SUBAGENTS_SETTING)
    if raw in (None, ""):
        return {}
    return configured_subagents_dict(_roster(raw))


def pin_single_model(
    model: str,
    review_slots: int = 1,
    review_effort: str = "",
    target: Optional[MutableMapping[str, str]] = None,
    *,
    light_model: str = "",
    review_delivery: str = "",
) -> MutableMapping[str, str]:
    """Pin every execution route to ``model``, except an explicit Light helper.

    Reviewers, fallback and Available subagents always remain on Main.  ``light_model``
    exists only for launchers whose public methodology already exposes that override.

    ``target=None`` mutates ``os.environ`` (host-subprocess path, e.g. Terminal-Bench);
    pass a settings dict to update it instead (e.g. SWE-bench Pro ``derive_run_settings``).
    ``review_slots`` identical review seats ride the roster, by ``review_delivery``, else as the
    mapping's own roster declares; ``review_effort`` (when non-empty) is written only on each
    seat. Returns the mutated mapping. A single configured reviewer is intentionally loud
    (``single_reviewer_no_diversity``); this helper does not suppress that.
    """
    sink: MutableMapping[str, str] = os.environ if target is None else target
    delivery = review_delivery or declared_review_delivery(sink.get(SUBAGENTS_SETTING))
    sink.pop("OUROBOROS_MODEL_HEAVY", None)
    sink.pop("USE_LOCAL_HEAVY", None)
    for key in SINGLE_MODEL_SLOT_KEYS:
        sink[key] = model
    effective_light = str(light_model or "").strip() or model
    sink["OUROBOROS_MODEL_LIGHT"] = effective_light
    local_value = "true" if provider_for_model(model) == "local" else "false"
    for key in _ACTIVE_LOCAL_ROUTE_KEYS:
        sink[key] = local_value
    sink["USE_LOCAL_LIGHT"] = (
        "true" if provider_for_model(effective_light) == "local" else "false"
    )
    sink[SUBAGENTS_SETTING] = single_model_subagents_setting(
        model, review_slots=review_slots, review_effort=review_effort,
        review_delivery=delivery,
    )
    # Lane-era carriers a previous pin may have left behind are not execution
    # authorities any more; drop them so the forwarded contract is the roster alone.
    for key in set(MODEL_SLOT_KEYS) - set(ACTIVE_MODEL_SLOT_KEYS):
        if key.startswith("OUROBOROS_"):
            sink.pop(key, None)
    return sink


def fixed_model_actor_snapshot(
    model: str,
    *,
    light_model: str = "",
    review_slots: int = 1,
    review_effort: str = "",
    review_delivery: str = "",
    target: Optional[MutableMapping[str, str]] = None,
    target_is_env: bool = False,
    roster_default: Any = None,
) -> dict[str, Any]:
    """Compile one execution mapping and return its complete manifest-safe actor.

    Callers pass the SAME mapping they will hand to the subprocess.  This closes
    the provenance gap where launchers recorded three model strings while ambient
    local/reviewer routes still governed execution.  A fresh mapping is used only
    when a root manifest needs the contract but a child wrapper owns execution.
    """
    sink: MutableMapping[str, str] = {} if target is None else target
    if SUBAGENTS_SETTING not in sink and roster_default is not None:
        review_delivery = review_delivery or declared_review_delivery(roster_default)
    pin_single_model(
        model,
        review_slots=review_slots,
        review_effort=review_effort,
        target=sink,
        light_model=light_model,
        review_delivery=review_delivery,
    )
    # An environment-only launch forwards neither the disk-authored Second check nor host placement.
    snapshot = runtime_actor_snapshot(
        {k: v for k, v in sink.items() if k not in SAFETY_RECHECK_KEYS and k != "OUROBOROS_SUBAGENT_COMPUTERS"}
        if target_is_env else sink,
        expected_model=model,
        expected_light_model=light_model,
    )
    if snapshot["mismatches"]:
        raise RuntimeError(
            "fixed-model actor compiler produced an inconsistent contract: "
            + "; ".join(str(item) for item in snapshot["mismatches"])
        )
    return snapshot
