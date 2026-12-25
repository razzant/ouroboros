"""Immutable configured-subagent selection for scheduling and exact starts.

This module consumes :mod:`ouroboros.configured_subagents`; it deliberately does
not parse either the new setting or the bounded legacy settings itself.  A task
copies the returned snapshot once and every later dispatch/recovery decision reads
that copy rather than mutable owner settings.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import uuid
from dataclasses import replace as dataclass_replace
from typing import Any, Mapping, Optional

from ouroboros.configured_subagents import (
    ConfiguredSubagent,
    ConfiguredSubagents,
    ConfiguredSubagentsResolution,
    SESSION_ACCESS_PROFILES,
    SESSION_ACCESS_LOWERING,
    SOURCE_INVALID,
    SOURCE_LEGACY_MIGRATED,
    SOURCE_UNDECIDED,
    SUBAGENTS_SETTING,
    configured_subagents_fingerprint,
    resolve_configured_subagents,
    resolve_roster_selector,
    roster_handles,
)
from ouroboros.delegate_evidence import record_start_blocked
from ouroboros.delegate_shared import AGENT_FAULT_CODE, SubagentSelectionError, _fail, delegate_payload
from ouroboros.persistent_reasoning import dispatched_fact, is_persistent, replacement_note, start_choice
from ouroboros.route_spec import ROUTE_KIND_API_MODEL, RouteSpec, model_named_effort, route_spec_dict, session_location
from ouroboros.runtime_mode_policy import effort_range_binds
from ouroboros.settings_integrity import SETTINGS_ENV_LOCK, TaskSettingsSnapshot, live_effort_range, runtime_setting
from ouroboros.settings_scales import choose_effort, effort_fact, effort_range
from ouroboros.subagent_history import snapshot_handle
from ouroboros.tools.tool_result import ToolResult, _replace_tool_result
from ouroboros.utils import utc_now_iso


# These are the only inputs read by the bounded legacy compiler.  At task start
# provider normalization has already projected the EFFECTIVE values into the
# process environment.  Overlaying exactly these keys prevents a later raw disk
# read from resurrecting a shipped Heavy default which normalization cleared.
_RUNTIME_LEGACY_KEYS = (
    "OUROBOROS_SUBAGENT_HARNESS",
    "OUROBOROS_SUBAGENT_PROFILE",
    "OUROBOROS_MODEL_HEAVY",
    "OUROBOROS_MODEL_LIGHT",
    "OUROBOROS_MODEL",
    "USE_LOCAL_HEAVY",
    "USE_LOCAL_LIGHT",
    "USE_LOCAL_MAIN",
    "LOCAL_MODEL_SOURCE",
)

# Call-stack carrier only.  The selected row itself is durable in the task and
# start records; ContextVar keeps concurrent tool calls from mutating ToolContext.
_EXACT_START_SELECTION: contextvars.ContextVar[dict[str, Any]] = contextvars.ContextVar(
    "delegate_exact_start_selection", default={}
)


def effective_runtime_subagent_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """Overlay normalized task-start legacy values without rereading raw defaults."""

    effective = dict(settings)
    for key in _RUNTIME_LEGACY_KEYS:
        # Absence is meaningful: apply_settings_to_env removes a normalized-empty
        # setting, so retaining the raw disk value here would undo normalization.
        effective[key] = runtime_setting(key, "")
    return effective


def runtime_subagent_settings(*, settings_reader=None) -> dict[str, Any]:
    """One catalog view for facts, inspection and selection, with a typed unknown refusal."""
    from ouroboros.settings_integrity import SettingsDocumentUnknown, runtime_catalog_settings

    try:
        return effective_runtime_subagent_settings(runtime_catalog_settings(settings_reader=settings_reader))
    except SettingsDocumentUnknown as exc:
        raise SubagentSelectionError("subagent_catalog_unknown", f"{SUBAGENTS_SETTING} is unknown: {exc}") from exc


def offered_subagents(settings: Mapping[str, Any]) -> ConfiguredSubagentsResolution:
    """The catalog NEW work chooses from (:func:`resolve_configured_subagents`): a valid,
    switched-on catalog with no rows at all offers the Main model as its one base agent —
    with no agent configured, the default model is the base agent. The row is stored id
    ``main``, Main's model as a catalog row runs it under ``settings`` (route and account pin:
    ``subscription_install_presets.role_route_binding``) and is never saved. It has no tier of its
    own: like every row without one, a helper started from it takes its work's (owner 13.11), which
    is Main's for work that follows Main. A Main without access offers nothing, as before; a
    switched-off catalog stays off."""
    resolution = resolve_configured_subagents(settings)
    config = resolution.config
    if (config is None or config.items or not config.enabled
            or resolution.source in {SOURCE_INVALID, SOURCE_UNDECIDED}):
        return resolution
    from ouroboros.configured_subagents import PRIMARY_RECOMMENDATION, make_configured_subagents
    from ouroboros.subscription_install_presets import role_route_binding

    binding = role_route_binding(settings, "main")
    if not binding:
        return resolution
    target, pin = binding["route"]["target_id"], binding["route"].get("credential_profile_id", "")
    try:
        offered = make_configured_subagents([ConfiguredSubagent(
            subagent_id="main", recommended_use=PRIMARY_RECOMMENDATION,
            route=RouteSpec(ROUTE_KIND_API_MODEL, target, pin))])
    except ValueError:  # a Main the catalog cannot carry offers nothing: the typed empty-list refusal stands
        return resolution
    return dataclass_replace(resolution, config=offered)


def model_visible_subagent_catalog(settings: Mapping[str, Any], *, local_facts: bool = False) -> dict[str, Any]:
    """Project saved, dispatchable rows as facts, without probing or ranking them, and apart from them the switched-off
    ones (a switched-on catalog with no rows offers the Main model, :func:`offered_subagents`).

    Choice belongs to the mind (``prompts/SYSTEM.md`` §Delegation). ``subagent_id`` is the tool handle;
    stored keys and roster fingerprints stay host-side. A call may show recorded locality for the
    offered executor, not its supervisor.
    """

    resolution = offered_subagents(settings)
    config = resolution.config
    if config is None or not config.enabled or resolution.source in {SOURCE_INVALID, SOURCE_UNDECIDED}:
        return {}

    from ouroboros.model_concurrency import model_has_stated_local_engine
    from ouroboros.remote_placement import catalog_facts, row_runs_on

    handles = roster_handles(config, settings)
    rows, switched_off = [], []
    for row in config.items:
        session = row.route.is_session
        handle = handles[row.subagent_id]
        # The row's effort: ``auto`` (the work's level, room primary if unknown, clamped into helper bounds),
        # the owner's pin, or the level its model name carries (``effort_source``).
        named = model_named_effort(row.route)
        projected: dict[str, Any] = {
            "subagent_id": handle,
            "route_class": "Agent session" if session else "API model",
            "effort": named or row.effort or "auto",
            **({"effort_source": "model_name"} if named else {}),
        }
        if row.route.target_id != handle:  # a bare handle already IS the target
            projected["requested_target" if session else "requested_model"] = row.route.target_id
        # Never offered for a NEW selection, yet named with the owner's reason: left out, it reads as "no such helper".
        if not row.enabled:
            switched_off.append({**projected, "recommended_use": row.recommended_use})
            continue
        if local_facts and not session and model_has_stated_local_engine(row.route.target_id, settings):
            projected["local_engine"] = True
        start = row_runs_on(row.subagent_id, row.route, settings, review=row.review_eligible)  # with no request
        if session:
            projected["mutating_access"] = row.access
            if row.route.credential_profile_id and "row_account" not in start:  # the pin where it is an account
                projected["credential_profile_id"] = row.route.credential_profile_id
        # The review pool is a mark on catalog rows: whether THIS row also reviews my changes, and, for an api row,
        # how it receives the subject (``native``: reads with its own tools; ``packet``: the assembled brief).
        projected["review_eligible"] = row.review_eligible
        if row.review_eligible and not session:
            projected["delivery"] = row.delivery or "native"
        projected.update(start)  # another computer, the account it asks there, where a review seat sits
        # The row's guidance, verbatim and last; authorship is not recorded here.
        projected["recommended_use"] = row.recommended_use
        rows.append(projected)
    if not rows:
        return {}
    return {"rows": rows, **catalog_facts(rows), **({"switched_off_in_settings": switched_off} if switched_off else {})}


def subagents_availability(settings: Mapping[str, Any]) -> str:
    """Global catalog availability for the capsule; never rewrites room choices."""
    if model_visible_subagent_catalog(settings):
        return "available"
    return "unsaved" if offered_subagents(settings).source in {SOURCE_UNDECIDED, SOURCE_INVALID} else "disabled"


def current_model_visible_subagent_catalog(*, local_facts: bool = False) -> dict[str, Any]:
    """Read the current normalized settings and return the stable catalog."""

    from ouroboros.settings_integrity import effective_subagents_mode

    try:
        settings = runtime_subagent_settings()
    except SubagentSelectionError as exc:
        return {"source": "unknown", "error": exc.detail}
    if effective_subagents_mode() == "off":
        return {}
    return model_visible_subagent_catalog(settings, local_facts=local_facts)


_REVIEW_RULES = {
    "cyber_pro": "Cyber Pro: review informs judgment; no finding, failure or unavailable review prohibits action.",
    "advisory": ("Material findings and review failures return to me as the outcome before any Git effect; I may "
                 "continue explicitly on that outcome, and nothing is rewritten into PASS."),
}


_REVIEW_SURFACES = {
    "commit_gate": {"advisory": "choose ticked reviewers; narrowing requires a reason; omitted means the whole pool; outcome returns before Git for an author disposition",
                    "cyber_pro": "compose or skip, recording the departure"},
    "review_change": "own code follows commit composition; other repositories compose freely in every mode, record a missing reason and never bind",
    "skill_review": {"advisory": "choose ticked reviewers, with a reason when narrowed; omitted and owner-started mean whole pool; review-each blockers keep the skill off until clean review or owner Skip",
                     "cyber_pro": "panel, self-check or no review; the skill may run"},
    "plan_review": "opening is optional; a first own-code ask outside Cyber Pro requires a ticked reviewer and a reason when narrowed, Cyber Pro is free; later asks name rows; objections are disclosed, none holds",
    "advisers": "enabled unticked rows may be named in every mode: heard, not counted",
    "result": ("review_change(subject=result): on a Required root, name ticked reviewers, with a reason when narrowed, "
               "and if nobody reviewed before delivery the host seats the whole pool (chosen by the host); Auto composes "
               "freely; Cyber Pro composes freely; Off is refused; a child's own result review "
               "composes freely; advisers are heard, not counted; omitted reviewers mean the whole pool"),
    "preflight": "one enabled catalog row you name: commit_reviewed(preflight_reviewer=…); none → recorded as not performed",
    "system_review": "/review: one enabled catalog row, default Main",
}

# The changing part's block of each review seat's price and last review (``review_facts_block``).
REVIEW_ACTIVITY_HEADER = "## Review seat activity"
# A session seat is paid in subscription time, not route money (THESIS2 §3).
SESSION_SEAT_COST_HINT = "uses a session seat and time"
COST_UNKNOWN_HINT = "cost unknown"


LOCAL_ROUTE_COST_HINT = "no API cost per review"


def _api_review_cost_hint(slot: Any, price_of: Any, category: str = "", unit: str = "review") -> str:
    """A metered seat's measured hint, using the build's reader (one table read per category, including refusals)."""
    from ouroboros.review_price import review_row_price_text

    model = str(getattr(slot, "model", "") or "")
    row_id = str(getattr(slot, "subagent_id", "") or getattr(slot, "slot_id", "") or "")
    return review_row_price_text(price_of, row_id, model, category=category, unit=unit)


# The wizard's summary prints the same sentence (``subagents_settings.js`` ``PACKET_ONLY_POOL_WARNING``).
PACKET_ONLY_POOL_WARNING = (
    "Every reviewer is a Packet row, so none reads the repository and the coupling question (how the "
    "change fits the rest of the code) goes unanswered: every review of a commit to Ouroboros itself "
    "ends without a verdict. Mark a reviewer that reads the work itself.")


def coupling_unanswerable(slots: Any) -> bool:
    """A non-empty pool none of whose seats reads the repository (every row Packet): no seat
    is asked the coupling part, so every commit-gate review ends ``NOT_PERFORMED``
    (``coupling_not_performed``, ``review_ledger.reduce_verdict``)."""
    return bool(slots) and not any(getattr(slot, "retrieves", False) for slot in slots)


def review_pool_save_warning(settings: Mapping[str, Any]) -> str:
    """The save-time warning, never a refusal, for a document whose pool cannot answer the
    coupling part (:func:`coupling_unanswerable`); ``""`` otherwise."""
    from ouroboros.reviewer_slot_config import review_pool_slots

    try:
        warn = coupling_unanswerable(review_pool_slots(dict(settings)))
    except Exception:  # a malformed catalog has its own refusal; a warning never fails a landed save
        import logging

        logging.getLogger(__name__).debug("review pool save warning unavailable", exc_info=True)
        return ""
    return PACKET_ONLY_POOL_WARNING if warn else ""


def _review_migration_facts(settings: Mapping[str, Any]) -> dict[str, str]:
    """The A↔C seam: ``config.review_pool_migrations_seen()`` is the tuple of
    ``review_pool_migration.MigrationOutcome`` records this process's settings reads
    computed, oldest first (a no-op — the catalog was already a pool — leaves no fact).
    The block shows the newest one that decided THIS document — the settings view whose
    pool the block shows (``review_pool_receipts.outcome_decides_document``, the same
    predicate the owner's receipt applies), never another document's: its ``error`` (a
    refused migration keeps the lane keys in the document, so the pool the owner expects
    does not exist until the catalog is saved) and the ``snapshot`` path the supervisor
    boot recorded for that document (``server_maintenance.review_pool_migration_records``),
    when it has written one. Either key is present only when it has a value. The process
    registry itself is history and is never trimmed here."""
    from ouroboros import config as cfg
    from ouroboros.review_pool_receipts import outcome_decides_document

    seen = getattr(cfg, "review_pool_migrations_seen", None)
    outcomes = [outcome for outcome in (seen() if callable(seen) else ())
                if outcome_decides_document(outcome, settings)]
    if not outcomes:
        return {}
    latest = outcomes[-1]
    facts = {"error": str(getattr(latest, "error", "") or ""), "snapshot": ""}
    try:
        from ouroboros.server_maintenance import review_pool_migration_records

        record = review_pool_migration_records().get(str(getattr(latest, "input_sha256", "") or ""))
        facts["snapshot"] = str((record or {}).get("snapshot") or "") if isinstance(record, Mapping) else ""
    except Exception:  # the boot's receipt is a pointer; the block never fails on it
        import logging

        logging.getLogger(__name__).debug("review pool migration records unavailable for the ## Review block",
                                          exc_info=True)
    return {key: value for key, value in facts.items() if value}


def review_facts_block(snapshot: Optional[TaskSettingsSnapshot] = None, *, activity_out: Optional[list[str]] = None,
                       settings_override: Optional[Mapping] = None, publish_prices: bool = True,
                       reference: bool = False) -> str:
    """``## Review``: the review POOL this task's settings snapshot serves — the enabled catalog rows the owner
    marked as reviewers, read through the same builder every review surface runs (``review_pool_slots``), never
    live settings or the last execution; ``None`` reads the bound task scope. Each seat is named by its catalog
    handle (the same handle ``## Available subagents`` shows and ``review_change(reviewers=[…])`` accepts); its
    ``seat_id`` is the stored row id the records carry. Every row retains its model, effort and delivery.
    ``source`` states readable marked or empty pool (Main reviews alone), malformed/refused migration, or
    unreadable catalog. The implicit Main seat uses its ``seat_id``. The pool stays in cached prefix B;
    changing prices, last executions and measurements go in C beside review records, never ranking seats.
    The Nano meter supplies its captured settings without publishing prices. Its reference renders the same
    Main with no configured pool, migration or activity history, using this same producer."""
    from ouroboros import reviewer_slot_config as rs
    from ouroboros.config import get_runtime_mode, resolve_data_dir, task_settings_scope
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, parse_configured_subagents
    from ouroboros.provider_models import model_has_credentials_in_settings, provider_for_model
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_price import PLAN_USAGE_CATEGORY, review_price_reader
    from ouroboros.subagent_metrics import seat_facts
    from ouroboros.runtime_mode_policy import runtime_mode_at_least

    with task_settings_scope(snapshot) if snapshot is not None else contextlib.nullcontext():
        try:
            settings = runtime_subagent_settings() if settings_override is None else dict(settings_override)
            if reference:
                settings.pop(SUBAGENTS_SETTING, None)
            state = rs.review_pool_state(settings.get(SUBAGENTS_SETTING))
        except SubagentSelectionError as exc:
            settings, state = {}, {"state": "unknown", "error": exc.detail}
        source, error = state["state"], state["error"]
        pool: list[dict[str, Any]] = []
        activity: list[dict[str, Any]] = []
        slots: list[Any] = []
        without_credentials: list[str] = []
        facts_root = None if reference else resolve_data_dir()
        recent = {} if reference else rs.reviewer_slot_last_executions()
        if source not in {"error", "unknown"}:
            try:
                raw = settings.get(SUBAGENTS_SETTING)
                roster = parse_configured_subagents(raw) if str(raw or "").strip() else None
                handles = roster_handles(roster, settings) if roster is not None else {}
                slots = rs.review_pool_slots(settings, effort_range_override=(
                    effort_range(settings) if settings_override is not None else None))
            except ValueError as exc:  # e.g. a marked session row without a concrete harness
                source, error, slots = "error", str(exc), []
            price_of = review_price_reader(facts_root, publish=publish_prices)
            for slot in slots:
                session = slot.route is ReviewRouteKind.AGENT_SESSION
                last = recent.get(slot.slot_id) or {}
                pool.append({
                    "seat_id": slot.slot_id,
                    "subagent_id": handles.get(slot.subagent_id, slot.subagent_id) or slot.slot_id,
                    "model": slot.model, "effort": slot.effort,
                    "delivery": "session" if session else ("native" if slot.native_retrieval else "packet"),
                })
                provider = provider_for_model(slot.model, use_local=slot.use_local)
                non_api_hint = (SESSION_SEAT_COST_HINT if session or provider == "claudexor"
                                else LOCAL_ROUTE_COST_HINT if provider == "local" else None)
                activity.append({
                    "seat_id": slot.slot_id, "cost_hint": non_api_hint or _api_review_cost_hint(slot, price_of),
                    # A seat paid in money also prices a plan ask; owner 21.10 F6 A: how often it answers, how long.
                    **({"plan_cost_hint": _api_review_cost_hint(slot, price_of, PLAN_USAGE_CATEGORY, "plan ask")}
                       if non_api_hint is None else {}),
                    **rs.review_cost_facts(last.get("cost_usd"), route=str(slot.route.value), provider=provider,
                                           recorded_kind=str(last.get("cost_kind") or "")),
                    "last_review": {key: last[key] for key in ("ts", "status", "failure_code", "cost_kind", "cost_usd") if key in last}
                                   if last else "unknown",
                })
                # A session seat logs in itself; an api seat answers only with its provider's key.
                if not session and not model_has_credentials_in_settings(slot.model, dict(settings), use_local=slot.use_local):
                    without_credentials.append(pool[-1]["subagent_id"])
            seats_measured = seat_facts(facts_root, [(s.subagent_id or s.slot_id, s.session_target or s.model) for s in slots])
            for seat, measured in zip(activity, seats_measured["seats"]):
                seat["measured"] = measured
        # No marked row: the seats built are the one Main seat (``review_pool_slots``).
        main_alone = state["state"] == "empty" and bool(slots)
        migration = _review_migration_facts(settings) if not reference and source != "unknown" else {}
        if migration.get("error") and source != "error":
            source, error = "error", migration["error"]
        unanswerable = source == "structured" and coupling_unanswerable(slots)
        mode = get_runtime_mode()
    seats = len(pool)
    facts: dict[str, Any] = {
        "source": source, "error": error, "mode": mode,
        # The rule is the EXECUTION rule of the effective authority (PR-1): what a
        # finding or a failed review does to the change. Who reviews is ``pool``
        # and ``surfaces``, never this sentence.
        "rule": _REVIEW_RULES["cyber_pro" if runtime_mode_at_least(mode, "cyber_pro") else "advisory"],
        "pool": pool,
        "pool_empty": source == "empty",
        # The Main model reviews alone: one model, no second opinion, its own work.
        **({"main_self_review": True} if main_alone else {}),
        **({"coupling_unanswerable": True} if unanswerable else {}),
        # VD3-08: the seats this install holds no credentials for (the fact Settings shows
        # from the same payload field); every seat of the pool is the loud one.
        **({"pool_without_credentials": without_credentials} if without_credentials else {}),
        **({"no_pool_row_has_credentials": True} if without_credentials and len(without_credentials) == seats else {}),
        "surfaces": _REVIEW_SURFACES,
        "omitted": {"rows": 0},
        "full_source": {"pool": "GET /api/review-pool", "activity": REVIEW_ACTIVITY_HEADER,
                        "records": "## Review records"},
    }
    if migration.get("snapshot"):
        facts["migration_snapshot"] = migration["snapshot"]
    if activity_out is not None and activity:
        activity_out.append(f"{REVIEW_ACTIVITY_HEADER}\n\n" + json.dumps(
            {"seats": activity, "measured_coverage": seats_measured["coverage"]}, ensure_ascii=False, separators=(",", ":")))
    return review_pool_host_section(facts)


def review_pool_host_section(facts: Mapping[str, Any]) -> str:
    """The producer's one-line current pool, with exceptional configuration facts intact."""
    from ouroboros.section_floor import HostSection

    operative = (f"## Review\n\nmode={facts['mode']}; "
                 f"reviewers={', '.join(row['subagent_id'] for row in facts['pool']) or 'none'}; source={facts['source']}")
    exceptions = {key: facts[key] for key in ('error', 'main_self_review', 'coupling_unanswerable',
                  'pool_without_credentials', 'no_pool_row_has_credentials', 'migration_snapshot') if facts.get(key)}
    if exceptions:
        operative += "; " + json.dumps(exceptions, ensure_ascii=False, separators=(",", ":"))
    return HostSection("review_pool", "## Review\n\n" + json.dumps(facts, ensure_ascii=False, separators=(",", ":")), operative)


def subagent_catalog_section(catalog: Mapping[str, Any]) -> str:
    """The roster in both forms, every ``recommended_use`` whole: the advice exists for routing decisions."""
    from ouroboros.section_floor import HostSection

    heading = "## Available subagents\n\n"
    if catalog.get("error"):
        return HostSection("subagents", heading + json.dumps(catalog, ensure_ascii=False),
                           heading + f"source={catalog.get('source')}; {catalog['error']}")
    rows = [f"- {row.get('subagent_id', '?')}: {row.get('route_class', '?')}, effort {row.get('effort', '?')}"
            + (", reviews" if row.get("review_eligible") else "")
            + (", local_engine=true" if row.get("local_engine") else "")
            + ("\n  recommended_use: " + row["recommended_use"] if row.get("recommended_use") else "")
            for row in (*catalog.get("rows", ()), *catalog.get("switched_off_in_settings", ()))]
    if "switched_off_in_settings" in catalog:
        rows.insert(len(catalog["rows"]), "Switched off in Settings, cannot be started until switched on there:")
    return HostSection("subagents", heading + json.dumps(catalog, ensure_ascii=False, indent=1), heading + "\n".join(rows))


def review_records_block(*, drive_root: Any, task_id: str) -> str:
    """``## Review records``: this task's newest review-ledger records (:func:`_recent_review_records`),
    a changing fact that belongs in the dynamic context part, never in the cached prefix."""
    records, unseen = _recent_review_records(drive_root, task_id)
    return "## Review records\n\n" + json.dumps({
        "recent_records": records, "omitted": {"records": unseen}, "full_source": "state/review_ledger/",
    }, ensure_ascii=False, separators=(",", ":"))


def cognitive_route_billing_basis(
    route_model: str, *, use_local: Optional[bool] = None, ctx: Any = None, cost: Any = None,
) -> tuple[str, str]:
    """Return ``(route_label, billing_basis)`` with ``billing_basis`` in
    ``subscription | measured | unknown`` (``reviewer_slot_config.review_cost_facts`` style,
    never a price table).

    An explicit ``cost`` is the caller's own receipt and is taken as given (a reported
    zero included). Without one, only the last accepted call in ``ctx._accumulated_usage``
    says ``measured``, for the route it answered on: ``_last_round_cache_usage`` is that
    call's own cost, read through the ``reported_review_cost`` predicate reviewer seats use
    (the cumulative's amount and flags describe other calls and routes). Its route is what
    its own ``_last_llm_call_meta`` requested (configured id and locality; providers and
    spellings share the served name), matched exactly while ``accepted_call`` gives that
    record the call's id: a later unusable reply moves it and accepts nothing, a raised
    send changes neither.
    """
    from ouroboros.model_slots import local_lane_label
    from ouroboros.primary_route_observation import accepted_call
    from ouroboros.provider_models import parse_model_route, provider_for_model
    from ouroboros.review_records import reported_review_cost
    from ouroboros.reviewer_slot_config import review_cost_facts

    def route(model: Any, local: Any) -> tuple[str, bool]:  # a display suffix is locality where no lane is stated
        parts = parse_model_route(model, use_local=local)
        return (parts.model if parts.local else str(model or "").strip()), parts.local

    base, local = route(route_model, use_local)
    route_label = local_lane_label(base, local) or "unknown"
    observed, usage = cost, getattr(ctx, "_accumulated_usage", None)
    if observed is None and isinstance(usage, Mapping):
        meta = usage.get("_last_llm_call_meta")
        call = accepted_call(usage, (usage.get("_last_round_cache_usage") or {}).get("round"))
        if call.get("llm_call_id") and base and route(meta.get("model"), meta.get("use_local")) == (base, local):
            observed = reported_review_cost(call)
    return route_label, str(review_cost_facts(observed, provider=provider_for_model(base, use_local=local))["cost_kind"])


def current_cognitive_route_and_billing(
    task: Optional[Mapping[str, Any]] = None, *, ctx: Any = None,
) -> tuple[str, str]:
    """Resolve the caller's current cognitive route and billing basis for nanny supervision."""
    from ouroboros.route_choice import following_route, opening_role
    from ouroboros.supervisor_route import cognitive_parent_context
    ctx = cognitive_parent_context(ctx, task)
    task_map = task if isinstance(task, Mapping) else {}
    meta = task_map.get("task_metadata") if isinstance(task_map.get("task_metadata"), Mapping) else (
        getattr(ctx, "task_metadata", None) if isinstance(getattr(ctx, "task_metadata", None), Mapping) else {}
    )
    # Before a work's route is open (its first context is built then) its role names it: a wake's is Consciousness.
    role_model, role_local = following_route(opening_role(ctx))
    model = str(
        getattr(ctx, "active_model_override", "")
        or getattr(ctx, "active_model", "")
        or getattr(ctx, "task_model_override", "")
        or task_map.get("model")
        or meta.get("model")
        or role_model
        or ""
    ).strip()
    for candidate in (
        getattr(ctx, "active_use_local_override", None),
        getattr(ctx, "active_use_local", None),
        getattr(ctx, "task_use_local_override", None),
        task_map.get("use_local_model") if "use_local_model" in task_map else None,
        meta.get("use_local_model") if "use_local_model" in meta else None,
    ):
        if candidate is not None:
            use_local = bool(candidate)
            break
    else:
        use_local = role_local
    return cognitive_route_billing_basis(model, use_local=use_local, ctx=ctx)


def subagent_supervision_fact_line(
    task: Optional[Mapping[str, Any]] = None, *, ctx: Any = None, catalog: Optional[Mapping[str, Any]] = None,
) -> str:
    """Dynamic-tier fact for nanny supervision when the visible catalog has an Agent-session row."""
    try:
        visible = current_model_visible_subagent_catalog() if catalog is None else catalog
        if not any(row.get("route_class") == "Agent session" for row in visible.get("rows") or ()):
            return ""
        route_label, billing = current_cognitive_route_and_billing(task, ctx=ctx)
        return (
            f"schedule_subagent on an Agent-session row creates a supervising child on {route_label}; "
            f"its calls bill as {billing}; the row named as supervisor replaces that route."
        )
    except Exception:
        return ""


def _recent_review_records(drive_root: Any, task_id: str) -> tuple[list[dict[str, Any]], Any]:
    """This task's five newest review-ledger records from the bounded hot index, in the reader's
    newest-first order, and whether more exist: ``0`` when the hot index holds nothing else and no
    archived segment exists, ``"1+"`` when it holds more than the five shown, ``"unknown"`` when an
    archived segment exists (older records of this task may live there; a context capture never
    opens the archive) or the ledger is unreadable — never a silent zero. No ledger module means
    none. An empty id reads nothing: the reader's empty selector is every task's records."""
    try:
        from ouroboros.review_ledger import archived_segments_exist, recent_records

        rows = recent_records(drive_root, task_id=task_id, limit=6, hot_only=True) if task_id else []
        shown = [{"record_id": row.get("record_id"), "surface": row.get("surface"),
                  "aggregate": (row.get("verdict") or {}).get("aggregate"), "ts": row.get("ts")} for row in rows[:5]]
        more: Any = "1+" if len(rows) > 5 else ("unknown" if task_id and archived_segments_exist(drive_root) else 0)
    except ModuleNotFoundError as exc:
        return [], 0 if exc.name == "ouroboros.review_ledger" else "unknown"
    except Exception:
        return [], "unknown"
    return shown, more


def apply_task_start_settings() -> TaskSettingsSnapshot:
    """Capture a task's projection, read without this tree's earlier mirrors (#5229), before publishing it."""
    from ouroboros import config
    from ouroboros.server_runtime import apply_runtime_provider_defaults
    from ouroboros.settings_integrity import process_settings_environ, process_shadows, settings_read_environ, task_settings_snapshot

    fd = config._acquire_settings_lock()
    try:
        with SETTINGS_ENV_LOCK, settings_read_environ(process_settings_environ()):
            effective, _changed, _keys = apply_runtime_provider_defaults(
                config.load_settings_lock_held(_settings_lock_held=fd is not None, strict=True))
            config.apply_settings_to_env(effective)
            return task_settings_snapshot(effective, os.environ, launch_shadows=process_shadows())
    finally:
        config._release_settings_lock(fd)


def apply_task_start_settings_or_disclose(task_id: str, emit_live_log: Any) -> TaskSettingsSnapshot:
    """Task-start settings reload with a LOUD failure path (#285).

    A silent failure breaks the save-time promise "the saved changes apply
    from the next task": the task would run on the previously applied
    configuration with nobody told. The task itself stays runnable
    (fail-open), but the breakage becomes a visible live-log fact.

    Admission reads strictly under the settings lock: an unreadable or malformed
    document never freezes defaults. A MISSING file is a legitimate defaults-only
    install, not a fault.

    The catalog rides no environment: the previous view keeps a variable the
    environment still carries (an operator's, or an earlier projection's), else it
    holds no catalog and its readers read the document strictly
    (``settings_integrity.runtime_catalog_settings``) — never the shipped blank,
    which reads as no catalog configured.
    """
    from ouroboros.settings_integrity import process_shadows, task_settings_snapshot

    from ouroboros.config import SETTINGS_DEFAULTS, settings_env_keys

    with SETTINGS_ENV_LOCK:
        previous_env = dict(os.environ)
        previous_shadows = dict(process_shadows())
    previous_settings = dict(SETTINGS_DEFAULTS)
    previous_settings.update({key: previous_env.get(key, "") for key in settings_env_keys()})
    previous_settings.pop(SUBAGENTS_SETTING)
    if SUBAGENTS_SETTING in previous_env:
        previous_settings[SUBAGENTS_SETTING] = previous_env[SUBAGENTS_SETTING]
    try:
        return apply_task_start_settings()
    except Exception as exc:
        import logging

        logging.getLogger(__name__).error(
            "Task-start settings reload failed; this task uses the environment from the previously applied configuration; document-only values are unavailable",
            exc_info=True,
        )
        emit_live_log(
            "task_start_settings_reload_failed",
            task_id=task_id,
            error=f"{type(exc).__name__}: {exc}",
            message=("Settings reload failed at task start: this task uses the environment "
                     "from the previously applied configuration; document-only values "
                     "could not be recovered."),
        )
    return task_settings_snapshot(previous_settings, previous_env, launch_shadows=previous_shadows)


SUBAGENTS_OFF_DETAIL = "Subagents are off in this chat; my human can switch the Subagents capsule."


def _require_room_subagents() -> None:
    from ouroboros.settings_integrity import actor_subagents_availability, live_subagents_mode

    if live_subagents_mode() == "off":
        raise SubagentSelectionError("subagents_off_in_room", SUBAGENTS_OFF_DETAIL)
    availability = actor_subagents_availability()
    if availability in {"disabled", "unsaved"}:
        raise SubagentSelectionError(
            "subagents_disabled" if availability == "disabled" else "subagent_configuration_unsaved",
            "Subagents are off in Settings.")


def _resolution(
    settings: Mapping[str, Any], *, allow_undecided_legacy: bool,
) -> ConfiguredSubagentsResolution:
    resolution = offered_subagents(settings)
    if resolution.source == SOURCE_INVALID:
        raise SubagentSelectionError(
            "subagent_configuration_invalid",
            resolution.diagnostic or "Available subagents are not configured.",
        )
    if resolution.source == SOURCE_UNDECIDED and not allow_undecided_legacy:
        raise SubagentSelectionError(
            "subagent_configuration_unsaved",
            "Available subagents have not been saved; choose them in onboarding or Settings first.",
        )
    if resolution.config is None:
        raise SubagentSelectionError(
            "subagent_selection_required",
            "The legacy selector does not identify a migrated configured subagent.",
        )
    if not resolution.config.enabled:
        raise SubagentSelectionError(
            "subagents_disabled", "Available subagents are disabled by owner configuration."
        )
    if not resolution.config.items:
        raise SubagentSelectionError(
            "no_available_subagents", "The enabled Available-subagents list is empty."
        )
    return resolution


def _legacy_matches(
    resolution: ConfiguredSubagentsResolution,
    *,
    model_lane: str,
    executor: str,
) -> list[ConfiguredSubagent]:
    """Return only rows the bounded legacy migration can identify exactly.

    ``auto`` is intentionally no filter.  It never selects by list order or live
    health.  New configured rows are not reverse-engineered into the retired axes;
    the compatibility seam is for the canonical legacy-migration projection only.
    """

    if resolution.source not in {SOURCE_LEGACY_MIGRATED, SOURCE_UNDECIDED}:
        return []
    rows = [row for row in (resolution.config.items if resolution.config else ()) if row.enabled]
    if executor == "harness":
        rows = [row for row in rows if row.route.is_session]
    elif executor == "native":
        rows = [row for row in rows if not row.route.is_session]
    if model_lane == "heavy":
        rows = [row for row in rows if row.subagent_id.startswith("legacy-heavy")]
    elif model_lane == "light":
        rows = [row for row in rows if row.subagent_id.startswith("fast-scout")]
    elif model_lane == "main":
        # The bounded compiler has no Main identity row.  Guessing by model value
        # would recreate mutable slot semantics after the list became authoritative.
        rows = []
    return rows


def resolve_configured_row(
    config: ConfiguredSubagents, selector: str, settings: Mapping[str, Any],
) -> ConfiguredSubagent:
    """The one ``subagent_id`` argument resolver (a handle, else a stored id) for scheduling
    and exact starts; whether the row may take NEW work is asked after resolution."""
    row, code, detail = resolve_roster_selector(config, selector, settings)
    if row is None:
        raise SubagentSelectionError(code, detail)
    return row


def select_subagent_snapshot(
    settings: Mapping[str, Any],
    *,
    subagent_id: str = "",
    legacy_model_lane: Any = None,
    legacy_executor: Any = None,
    legacy_model_lane_supplied: bool = False,
    legacy_executor_supplied: bool = False,
    access: Optional[str] = None,
    work_tier: Optional[str] = None,
) -> tuple[dict[str, Any], bool]:
    """Resolve one row and return ``(immutable_snapshot, used_legacy_seam)``.

    ``work_tier`` is the starting work's tier (``supervisor_route.work_tier``: its carrier, else Main's or the
    default by its role): a row without a tier of its own runs on it from this start (owner 13.11), a resolved
    ``""`` included, a row with one keeps its own, and a started helper never changes afterwards. ``None``
    (unknown or unreadable) keeps the row's own resolution. It rides beside the row's identity as
    ``work_processing`` (only where it differs), so the row's history and statistics
    (``subagent_history.execution_identity``) stay the row's own.
    The snapshot is JSON-only so the queue/result stores can copy it losslessly.
    Availability is deliberately not embedded here: saved intent is immutable;
    dispatch/start records its dated live observation in a separate task field.
    """
    from ouroboros.model_slots import resolve_processing_preference

    selected_id = str(subagent_id or "").strip()
    has_legacy = bool(legacy_model_lane_supplied or legacy_executor_supplied)
    if selected_id and has_legacy:
        raise SubagentSelectionError(
            "subagent_selector_conflict",
            "subagent_id cannot be combined with legacy model_lane/executor selectors.",
        )
    resolution = _resolution(settings, allow_undecided_legacy=has_legacy)
    config = resolution.config
    assert config is not None
    used_legacy = False
    if selected_id:
        # Resolve FIRST, then ask the row: a switched-off row is refused the same
        # way by its handle and by its stored id. Typed and distinct from the
        # list-level `subagents_disabled` and from a live-availability refusal:
        # the row exists and is fully configured, the owner has switched it off
        # for new work. Never a substitute actor.
        row = resolve_configured_row(config, selected_id, settings)
        if not row.enabled:
            raise SubagentSelectionError(
                "subagent_disabled",
                f"Configured subagent {selected_id!r} is switched off in Available "
                "subagents; its configuration is kept. Choose an enabled subagent_id, "
                "or turn that row back on in Settings.",
            )
    else:
        lane = str(legacy_model_lane or "auto").strip().lower() or "auto"
        executor = str(legacy_executor or "auto").strip().lower() or "auto"
        if not has_legacy or (lane == "auto" and executor == "auto"):
            raise SubagentSelectionError(
                "subagent_selection_required",
                "Choose an explicit subagent_id; omitted/auto legacy selectors are ambiguous.",
            )
        matches = _legacy_matches(resolution, model_lane=lane, executor=executor)
        if len(matches) != 1:
            raise SubagentSelectionError(
                "subagent_selection_required",
                f"Legacy selectors mapped to {len(matches)} configured rows; choose subagent_id explicitly.",
            )
        row = matches[0]
        used_legacy = True

    own_tier = resolve_processing_preference(override=row.processing_preference or None, settings=dict(settings))
    return validate_subagent_snapshot({
        "schema": 1,
        "selected_subagent_id": row.subagent_id,
        "config_fingerprint": configured_subagents_fingerprint(config),
        "recommended_use": row.recommended_use,
        "source": resolution.source,
        "route": route_spec_dict(
            row.route, api_kind="api_model", pin_key="credential_profile_id"
        ),
        "effort": row.effort,
        "processing_preference": own_tier,
        **({"work_processing": work_tier}
           if work_tier is not None and not row.processing_preference and work_tier != own_tier else {}),
        **({"access": row.access} if row.route.is_session else {}),
        "selected_at": utc_now_iso(),
    }, access=access), used_legacy


def run_processing(snapshot: Any) -> str:
    """What a helper's run asks for: the work's tier a row without one took (``work_processing``), else the row's
    own. The row's own stays its identity (history, statistics); this is the run's request only. A present
    ``work_processing`` answers even empty: a continued run that asked for no tier keeps asking for none."""
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    key = "work_processing" if "work_processing" in snapshot else "processing_preference"
    return str(snapshot.get(key) or "")


def validate_subagent_snapshot(raw: Any, *, access: Optional[str] = None) -> dict[str, Any]:
    """Validate captured intent and optionally lower it, never consult live settings."""

    snapshot = dict(raw) if isinstance(raw, dict) else {}
    route = snapshot.get("route") if isinstance(snapshot.get("route"), dict) else {}
    kind = str(route.get("kind") or "")
    target = str(route.get("target_id") or "").strip()
    captured_access = snapshot.get("access", "workspace_write")
    if (
        int(snapshot.get("schema") or 0) != 1
        or not str(snapshot.get("selected_subagent_id") or "").strip()
        or not str(snapshot.get("config_fingerprint") or "").strip()
        or kind not in {"api_model", "agent_session"}
        or not target
        or captured_access not in (*SESSION_ACCESS_PROFILES, "readonly")
        or ("access" in snapshot and kind != "agent_session")
    ):
        raise SubagentSelectionError(
            "subagent_snapshot_invalid", "The task has no complete immutable subagent snapshot."
        )
    if access not in (None, "inherit", *SESSION_ACCESS_LOWERING):
        raise SubagentSelectionError(
            "subagent_access_invalid",
            f"access={access!r} for subagent_id={snapshot_handle(snapshot)!r} "
            f"({kind}) must be inherit, readonly or workspace_write; inherit preserves "
            "the configured session access, and API-model access is controlled by write_surface.")
    # API actors derive authority from write_surface; a populated session-only
    # option must not make that route unreachable for all-fields tool forms.
    if kind == "agent_session" and access in SESSION_ACCESS_LOWERING:
        if access == "readonly" or captured_access == "full":
            snapshot["access"] = access
    from ouroboros.model_slots import normalize_call_tier

    try:
        # An old durable snapshot captures legacy behavior, never today's global setting; a captured work tier
        # (Ultrafast included) stays as captured, beside the row's own.
        snapshot["processing_preference"] = normalize_call_tier(snapshot.get("processing_preference"))
        if "work_processing" in snapshot:
            snapshot["work_processing"] = normalize_call_tier(snapshot.get("work_processing"))
    except ValueError as exc:
        raise SubagentSelectionError("subagent_snapshot_invalid", str(exc)) from exc
    return snapshot


def configured_actor_route(snapshot: Mapping[str, Any], cognitive: Mapping[str, Any]) -> tuple[str, bool]:
    """``(model, use_local)`` of the rounds a frozen row's own actor runs: an API row's target (`` (local)``
    names the local lane), a session row's nanny on the parent's cognitive route. Pure (no credential, engine
    or settings read), so the doors' money question reads what dispatch will (``usage_admission.task_route``)."""
    route = snapshot.get("route") if isinstance(snapshot.get("route"), Mapping) else {}
    target = str(route.get("target_id") or "").strip()
    if str(route.get("kind") or "") == "api_model":
        local = target.endswith(" (local)")
        return (target[:-8].strip() if local else target), local
    return str(cognitive.get("model") or "").strip(), bool(cognitive.get("use_local_model"))


def resolve_configured_actor_dispatch(
    task: Mapping[str, Any], *, task_type: str,
) -> Any:
    """Resolve a frozen row into the existing ``SubagentDispatch`` contract."""

    # Lazy import avoids a module cycle: subagents calls this only after defining
    # the shared dispatch dataclasses and route helpers used below.
    from ouroboros.config import resolve_effort
    from ouroboros.provider_models import model_has_credentials
    from ouroboros.subagents import (
        CapabilityDelta,
        DelegationRoute,
        SubagentDispatch,
        SubagentExecutorResolution,
        SubagentLaneResolution,
        delegated_run_shape,
        derive_capability_reason,
        parse_subagent_harness,
        route_health,
    )
    from ouroboros.tools.control_delegation import profile_from_task_constraint
    from ouroboros.supervisor_route import validate_cognitive_route

    snapshot = validate_subagent_snapshot(task.get("configured_subagent"))
    cognitive = validate_cognitive_route(task.get("parent_cognitive_route"))
    route_spec = snapshot["route"]
    route_kind = str(route_spec.get("kind") or "")
    route_target = str(route_spec.get("target_id") or "").strip()
    # THE effort decision for this child, from the row (the owner's pin, a level in the model name) and the parent's
    # request, inside the range this task started with, else the level its work ran at when it was scheduled
    # (``work_effort``, captured on the row; a supervisor's own cognition never stands in for it) (``choose_effort``).
    requested_effort = str(task.get("requested_effort") or "")
    derived_effort, effort_source = choose_effort(
        requested_effort, pin=snapshot.get("effort"),
        model_named=model_named_effort(RouteSpec(route_kind, route_target)),
        binds=effort_range_binds(task.get("metadata")), rng=effort_range(), primary=snapshot.get("work_effort"))
    fact = dispatched_fact(task) or effort_fact(requested_effort, derived_effort, effort_source)
    constraint = task.get("task_constraint") if isinstance(task.get("task_constraint"), dict) else {}
    profile = profile_from_task_constraint(constraint)
    observed_at = utc_now_iso()
    lane = SubagentLaneResolution(
        requested_lane="auto", effective_lane="main", model="",
        resolved_from="main", provenance="configured_subagent",
    )

    if route_kind == "api_model":
        model, use_local = configured_actor_route(snapshot, cognitive)
        available = bool(model_has_credentials(route_target))
        unavailable = "" if available else "credentials_unavailable"
        executor = "native" if available else "blocked"
        lane = dataclass_replace(lane, model=model, use_local_model=use_local)
        availability = {
            "observed_at": observed_at,
            "status": "ready" if available else "credentials_unavailable",
            "reason": unavailable,
            "route_kind": route_kind,
            "selected_subagent_id": str(snapshot.get("selected_subagent_id") or ""),
            "alternatives": (
                [] if available else current_subagent_alternatives(
                    str(snapshot.get("selected_subagent_id") or "")
                )
            ),
            "host_fallback": False,
        }
        reasons = []
        if unavailable:
            reasons.append(unavailable)
        delta = CapabilityDelta(
            derived_effort=derived_effort,
            effective_effort=derived_effort,
            requested_executor="native", effective_executor=executor,
            reason=derive_capability_reason(reasons), reduced=bool(reasons),
            reduction_reasons=tuple(reasons),
        )
        return SubagentDispatch(
            lane=lane, effort=derived_effort, executor=executor,
            route=route_target if available else "",
            profile=profile, delta=delta,
            executor_resolution=SubagentExecutorResolution(
                "native", executor, reason=unavailable or "requested_native",
            ),
            availability=availability, effort_fact=fact,
        )

    from ouroboros.owner_wait import governing_continuation

    saved_supervision = bool(governing_continuation(task))
    unavailable, reset_at = "", ""
    parsed = parse_subagent_harness(route_target)
    if parsed is None:
        unavailable, reset_at = "configured_session_route_invalid", ""
        exact_route = DelegationRoute(route_id="")
    else:
        # The LEAF runs the decided level; the nanny below keeps the parent's.
        exact_route = dataclass_replace(
            parsed, effort=fact["applied"], **session_location(route_spec),
            profile_id=str(route_spec.get("credential_profile_id") or ""),
        )
        if not saved_supervision:
            from ouroboros.contracts.task_constraint import normalize_task_constraint
            from ouroboros.tool_access import predicted_subagent_profile

            normalized = normalize_task_constraint(task.get("task_constraint"))
            surface = str(getattr(normalized, "surface", "") or "")
            shape = delegated_run_shape(
                predicted_subagent_profile(write_surface=surface) == "acting_subagent",
                snapshot.get("access", "workspace_write"), task.get("delegated_mode"),
            )
            gateway = None
            try:
                from ouroboros.execution_domain import native_gateway

                gateway = native_gateway(engine=exact_route.engine)  # the run's engine: remote, the domain's, else owned
                unavailable, reset_at = route_health(
                    gateway, exact_route.route_id, shape, route_model=exact_route.model,
                    pinned_profile=exact_route.profile_id,
                )
            except Exception as exc:
                unavailable, reset_at = (
                    str(getattr(exc, "code", "") or type(exc).__name__),
                    str(getattr(exc, "reset_at", "") or ""),
                )
            finally:
                if gateway is not None:
                    gateway.close()

    nanny_model, nanny_local = configured_actor_route(snapshot, cognitive)
    nanny_effort = str(cognitive.get("effort") or "").strip().lower()
    if not nanny_model and not unavailable:
        unavailable = "parent_cognitive_route_missing"
    if not nanny_effort:
        nanny_effort = resolve_effort(task_type or str(task.get("type") or "task"))
    lane = dataclass_replace(lane, model=nanny_model, use_local_model=nanny_local)
    executor = "blocked" if unavailable else "harness"
    availability = {
        "observed_at": observed_at,
        "status": "unavailable" if unavailable else "unobserved" if saved_supervision else "ready",
        "reason": unavailable, "reset_at": reset_at, "route_kind": route_kind,
    }
    if saved_supervision:
        previous = task.get("subagent_availability")
        previous = previous if isinstance(previous, dict) else {}
        if previous.get("status") == "unobserved":
            previous = previous.get("previous_observation") or {}
        if previous.get("observed_at"):
            availability["previous_observation"] = dict(previous)
    reasons = []
    if unavailable:
        from ouroboros.engine_facts import engine_pool_line
        meta = task.get("task_metadata") if isinstance(task.get("task_metadata"), dict) else {}
        availability["engine_pool"] = engine_pool_line(
            task.get("budget_drive_root") or meta.get("budget_drive_root"))
        reasons.append(unavailable)
    delta = CapabilityDelta(
        derived_effort=nanny_effort,
        effective_effort=nanny_effort,
        requested_executor="harness", effective_executor=executor,
        reason=derive_capability_reason(reasons), reduced=bool(reasons),
        reduction_reasons=tuple(reasons),
    )
    resolution = SubagentExecutorResolution(
        "harness", executor, exact_route if exact_route.route_id else None,
        unavailable or ("saved_supervision_unobserved" if saved_supervision else "harness_ready"), reset_at,
    )
    return SubagentDispatch(
        lane=lane, effort=nanny_effort, executor=executor,
        route=route_target if executor == "harness" else "", profile=profile,
        delta=delta, executor_resolution=resolution, availability=availability,
        effort_fact=fact,
    )


def current_subagent_alternatives(exclude_id: str = "") -> list[dict[str, Any]]:
    """Project the current saved choices without ranking or probing them."""

    try:
        settings = runtime_subagent_settings()
        resolution = resolve_configured_subagents(settings)
        config = resolution.config
        if config is None or not config.enabled:
            return []
        handles = roster_handles(config, settings)
    except Exception:
        return []
    excluded = str(exclude_id or "")
    return [
        {
            "subagent_id": handles[row.subagent_id],
            "recommended_use": row.recommended_use,
            "route_kind": row.route.kind,
            "target_id": row.route.target_id,
            "effort": row.effort,
            **({"mutating_access": row.access} if row.route.is_session else {}),
            "availability": "check_at_dispatch",
        }
        for row in config.items
        if row.subagent_id != excluded and row.enabled
    ]


def exact_session_binding(raw_snapshot: Any, leaf_effort: Optional[str] = None) -> tuple[dict[str, Any], Any]:
    """Validate one snapshotted session row and construct its exact route; ``leaf_effort``
    is the decided level (``choose_effort``) the run starts at, else the row's own pin."""

    snapshot = validate_subagent_snapshot(raw_snapshot)
    route_spec = snapshot["route"]
    if str(route_spec.get("kind") or "") != "agent_session":
        raise SubagentSelectionError(
            "api_actor_requires_schedule_subagent",
            "The selected row is an API actor. Create it as an ordinary recursive child with "
            "schedule_subagent(subagent_id=...), not as a Claudexor leaf.",
        )
    from ouroboros.subagents import parse_subagent_harness

    route = parse_subagent_harness(route_spec.get("target_id"))
    if route is None:
        raise SubagentSelectionError(
            "configured_session_route_invalid", "The selected session route is invalid."
        )
    return snapshot, dataclass_replace(
        route,
        effort=str(snapshot.get("effort") or route.effort) if leaf_effort is None else str(leaf_effort),
        profile_id=str(route_spec.get("credential_profile_id") or ""), **session_location(route_spec),
    )


def prepare_delegate_start_actor(
    ctx: Any,
    drive_root: Any,
    *,
    recovering: bool,
    invocation_id: str,
    work_order_fingerprint: str,
    authority_fingerprint: str,
    continuing: str = "",
) -> tuple[dict[str, Any], Optional["ToolResult"]]:
    """Resolve the exact actor/start fence; ``continuing`` names the run a continuation takes over."""

    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_start_claims import computer_start_facts as _computer_start_facts
    selection = dict(_EXACT_START_SELECTION.get() or {})
    selected_snapshot = selection.get("snapshot")
    if recovering:
        if selected_snapshot:
            return {}, _fail(
                "delegate_start", "retry_selector_conflict",
                "retry_of replays its already-bound immutable route and cannot accept a new "
                "subagent selector.",
            )
        invocation = custody.invocation_record(drive_root, invocation_id) or {}
        return {
            "selected_subagent_id": str(invocation.get("selected_subagent_id") or ""),
            "config_fingerprint": str(invocation.get("config_fingerprint") or ""),
            "work_order_fingerprint": str(
                invocation.get("work_order_fingerprint") or work_order_fingerprint
            ),
            "authority_fingerprint": str(
                invocation.get("authority_fingerprint") or authority_fingerprint
            ),
        }, None

    if selected_snapshot is None:
        return {}, _fail(
            "delegate_start", "subagent_selection_required",
            "A fresh delegated start requires an explicit agent_session subagent_id. "
            "Only retry_of may replay a selectorless immutable invocation.",
        )
    fact = selection.get("effort_fact") if isinstance(selection.get("effort_fact"), dict) else {}
    snapshot, route = exact_session_binding(selected_snapshot, leaf_effort=fact.get("applied") if fact else None)
    selected_id = str(snapshot.get("selected_subagent_id") or "")
    config_fingerprint = str(snapshot.get("config_fingerprint") or "")
    if custody.custody_log_unreadable(drive_root):
        return {}, _fail(
            "delegate_start", "replacement_custody_unknown",
            "The custody event log exists but cannot be read, so the host cannot "
            "prove that no physical start/run remains. Repair or reconcile the "
            "canonical custody record before starting a replacement.",
        )
    return {
        "route": route,
        "access": snapshot.get("access", "workspace_write"),
        "selected_subagent_id": selected_id,
        "processing_preference": run_processing(snapshot),  # what this run asks for, not the row's identity
        "config_fingerprint": config_fingerprint,
        "work_order_fingerprint": work_order_fingerprint,
        "authority_fingerprint": authority_fingerprint,
        "compiled_work_order": bool(selection.get("compiled_work_order")),
        "first_work_order_start": bool(selection.get("first_work_order_start")),
        # The row's pin ("" = Auto) and its own tier stay the receipt identity; the decided level and the run's
        # tier (a work's, inherited) are the facts.
        "row_effort": str(snapshot.get("effort") or ""),
        "row_processing": str(snapshot.get("processing_preference") or ""),
        "effort_fact": dict(fact),
        # A Persistent continuation checks its own row/argument only after binding custody; never recorded.
        "effort_inputs": (selected_snapshot, selection.get("effort_request")),
        **_computer_start_facts(snapshot, selection),
    }, None


def exact_start(ctx: Any, prompt: str, spec: Optional[dict[str, Any]] = None) -> "ToolResult":
    """Shared exact start; public selectors are canonicalized by ``delegate_start_entry``, host ones are custody IDs."""

    options = dict(spec or {})
    retry_token, continuing = options.get("retry_of") or "", options.get("continue_from") or ""
    bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
    recovering = False
    if retry_token and isinstance(bootstrap, dict):
        from ouroboros import delegate_custody as custody

        invocation = custody.invocation_record(custody.custody_root(ctx), retry_token) or {}
        recovering = (
            str(invocation.get("state") or "") == "pending"
            and str(invocation.get("task_id") or "")
            == str(getattr(ctx, "task_id", "") or "")
        )
    if isinstance(bootstrap, dict) and not bool(bootstrap.get("zero_run_receipt_recorded")):
        from ouroboros.subagent_bootstrap import _durable_zero_run_receipt

        zero_run_evidence_gaps: set[str] = set()
        durable_zero_run = _durable_zero_run_receipt(
            ctx, gap_reasons=zero_run_evidence_gaps,
        )
        if durable_zero_run:
            bootstrap.update({
                "zero_run_receipt_recorded": True,
                "zero_run_decision": str(durable_zero_run.get("zero_run_decision") or ""),
                "zero_run_basis": str(durable_zero_run.get("zero_run_basis") or ""),
                "exact_start_pending": False,
            })
            bootstrap.pop("zero_run_evidence_status", None)
            bootstrap.pop("zero_run_evidence_gaps", None)
        elif zero_run_evidence_gaps and not recovering:
            bootstrap.update({
                "zero_run_evidence_status": "unknown",
                "zero_run_evidence_gaps": sorted(zero_run_evidence_gaps),
                "exact_start_pending": False,
            })
    if isinstance(bootstrap, dict) and bool(bootstrap.get("zero_run_receipt_recorded")):
        return _fail(
            "delegate_start", "zero_run_already_recorded",
            "This actor already recorded a terminal delegation_zero_run decision; "
            "starting a physical leaf now would contradict that durable receipt. "
            "Create a new explicitly bound task/retry after the parent disposes the result.",
            zero_run_decision=str(bootstrap.get("zero_run_decision") or ""),
        )
    if (
        not recovering
        and isinstance(bootstrap, dict)
        and str(bootstrap.get("zero_run_evidence_status") or "") == "unknown"
    ):
        return _fail(
            "delegate_start", "zero_run_evidence_unavailable",
            "The host cannot prove whether this actor already recorded a terminal "
            "delegation_zero_run decision. Starting another physical leaf would "
            "risk duplicating the same logical invocation. Reconcile the durable "
            "receipt evidence or record a new typed zero-run decision.",
            zero_run_evidence_status="unknown",
            zero_run_evidence_gaps=list(
                bootstrap.get("zero_run_evidence_gaps") or []
            ),
        )
    selected_id = str(options.pop("subagent_id", "") or "").strip()
    selected_snapshot = options.pop("snapshot", None)
    effort_request = options.pop("effort", None)
    effort_choice = options.pop("effort_fact", None)
    compiled_work_order = bool(options.pop("compiled_work_order", False))
    canonical_work_order_fingerprint = str(options.pop("work_order_fingerprint", "") or "").strip()
    coordination_context = str(options.pop("_coordination_context", "") or "")
    work_order_source_request = options.pop("work_order_source_request", None)
    access = options.pop("access", None)
    assigned_work_order = isinstance(bootstrap, dict) and compiled_work_order and not selected_id
    assignment = assigned_work_order and not (retry_token or continuing)
    try:
        # An admitted actor's bound physical leaf and custody retries finish its
        # existing work. An explicit selector is a new admission, even in a child.
        if not retry_token and not assigned_work_order:
            _require_room_subagents()
        if retry_token and (
            selected_id or selected_snapshot is not None or access is not None
            or options.get("mode") is not None or options.get("override_plan_readiness") is not None
            or any(options.get(key) is not None for key in (
                "workspace", "attachment_paths", "attachment_import", "input_files", "knowledge_notes", "computer",
                "computer_confirmation", "persistent"))
        ):
            raise SubagentSelectionError(
                "retry_selector_conflict",
                "retry_of replays its already-bound immutable route and cannot accept a new "
                "subagent selector or access choice.",
            )
        if selected_snapshot is not None and (selected_id or any(options.get(key) is not None for key in ("computer", "computer_confirmation"))):
            raise SubagentSelectionError(
                "subagent_selector_conflict", "A captured snapshot does not take a new subagent_id or computer."
            )
        if not retry_token and not selected_id and selected_snapshot is None:
            raise SubagentSelectionError(
                "subagent_selection_required",
                "A fresh delegated start requires subagent_id; only retry_of replays without it.",
            )
        if selected_id:
            from ouroboros.supervisor_route import work_tier

            # A fresh helper without a tier of its own takes the work's, Main's included (owner 13.11); a
            # continuation keeps the tier its session was captured with.
            live_settings = runtime_subagent_settings()
            selected_snapshot, _legacy = select_subagent_snapshot(
                live_settings, subagent_id=selected_id, work_tier=work_tier(ctx, live_settings),
            )
            if continuing:
                from ouroboros.delegate_continuation import inherited_processing

                captured = inherited_processing(ctx, continuing)
                if captured is not None:
                    selected_snapshot = {**selected_snapshot, "work_processing": captured}
            from ouroboros.delegate_start_claims import place_start  # where it runs; a continuation, its predecessor
            selected_snapshot, refused = place_start(ctx, selected_snapshot, options, request={**(spec or {}), "prompt": prompt})
            if refused is not None:
                return refused
        prior = None
        if selected_snapshot is not None:
            from ouroboros.delegate_continuation import inherited_access, predecessor_for_start
            from ouroboros.delegate_plan import inherited_mode

            prior = predecessor_for_start(ctx, continuing) if continuing else None
            prior_mode = inherited_mode(prior, keep_readonly_agent=assigned_work_order)
            # A readiness override requires explicit mode=agent; only a fresh start defaults to the assignment's mode.
            if options.get("mode") is None and options.get("override_plan_readiness") is None:
                options["mode"] = bootstrap.get("delegated_mode") if assigned_work_order and not continuing else prior_mode
            if access is None and continuing and prior_mode != "plan":
                access = inherited_access(ctx, continuing)  # keep the predecessor's lowering, not the assignment's mode
            selected_snapshot = validate_subagent_snapshot(selected_snapshot, access=access)
            if assigned_work_order:
                _bind_assigned_geometry(ctx, options, bootstrap, selected_snapshot.get("access", "workspace_write"))
        from ouroboros.delegate_documents import DocumentSelectionError, selection_options, task_inputs
        from ouroboros.subagent_work_order import NAMED_NOTES, NamedNoteError, prepare_named_notes

        initial, scheduled = bool(options.pop("_initial_bootstrap", False)), is_persistent(effort_choice)
        selected = options.pop(NAMED_NOTES, None)
        admitted = assignment and selected is None
        saved = (getattr(ctx, "task_metadata", None) or {}).get(NAMED_NOTES) if admitted else None
        first = options.pop("_assignment_first", initial) if assignment else False
        ordinary = _leaf_effort_choice(ctx, selected_snapshot, effort_request, None if scheduled else effort_choice, retry_token)
        effort_choice = start_choice(ctx, options.pop("persistent", None), effort_choice, snapshot=selected_snapshot,
                                     effort=effort_request, options=options, prior=prior, first=first) or ordinary
        if assignment and scheduled and first is False:  # receipt provenance, never a request field
            effort_choice["persistent_replacement"] = True
        try:  # argument refusals before the daemon is touched; the start re-reads the same rows
            saved_intent = options.pop("_document_intent", None)
            if selection_options(options.get("attachment_paths"), options.pop("attachment_import", None)):
                # One explicit new intent per invocation; the work order's first start keeps its saved one,
                # which never supersedes an input this task already imported.
                options["_document_intent"] = str(saved_intent or uuid.uuid4().hex)
                options["_document_first_start"] = bool(saved_intent)
            if options.get("attachment_paths"):
                task_inputs(ctx, options["attachment_paths"])
        except DocumentSelectionError as exc:
            raise SubagentSelectionError(exc.code, exc.detail) from exc
        from ouroboros.delegate_readonly_inputs import InputSelectionError, resolve_selection, selection_entries

        try:  # ordinary sources are checked before the daemon; compare range trees once during retention
            if entries := selection_entries(options.get("input_files")):
                resolve_selection(ctx, entries)
        except InputSelectionError as exc:
            raise SubagentSelectionError(exc.code, exc.detail, {"input_files": exc.results}) from exc
        named_feedback, named_selection = [], ("", None)
        try:  # invalid/denied selection must not reach startup; a retry has only the original envelope
            if not retry_token:
                if admitted:
                    if first is None and saved not in (None, []):
                        raise SubagentSelectionError(
                            "initial_invocation_unknown",
                            "The initial invocation could not be read, so the saved knowledge notes cannot "
                            "be applied or omitted reliably. Reconcile that custody; no new start was sent.")
                    selected = saved if first is True else None
                named_selection, named_feedback = prepare_named_notes(ctx, selected, admitted=admitted)
        except NamedNoteError as exc:
            status = "invalid" if exc.code == "knowledge_notes_invalid" else "unresolved"
            raise SubagentSelectionError(exc.code, exc.detail, {"knowledge_notes": status}) from exc
    except SubagentSelectionError as exc:
        record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), exc.code)
        facts = {**exc.facts, **({"definitely_unrun": True} if {"input_files", "knowledge_notes"} & set(exc.facts)
                                 else {})}
        return _replace_tool_result(_fail("delegate_start", exc.code, exc.detail, **facts),
                                    meta_updates={"operation_outcome": "completed_no_effect"})

    token = _EXACT_START_SELECTION.set({
        "snapshot": selected_snapshot, "computer_choice": options.pop("_computer_choice", None),
        "compiled_work_order": compiled_work_order, "first_work_order_start": first is True,
        "effort_fact": effort_choice, "effort_request": effort_request,
    })
    try:
        from ouroboros.tools.delegate import _delegate_start

        result = _delegate_start(
            ctx, prompt, options.pop("max_seconds", None), options.pop("retry_of", None),
            root=options.pop("root", None), bucket=options.pop("bucket", None),
            skill_name=options.pop("skill_name", None),
            _resolved_binding=options.pop("_resolved_binding", None),
            _canonical_work_order_fingerprint=canonical_work_order_fingerprint,
            _work_order_source_request=work_order_source_request,
            _coordination_context=coordination_context,
            _initial_bootstrap=initial or (assignment and scheduled and first is True),
            _after_initial_refusal=options.pop("_after_initial_refusal", "") if assignment and not initial else "",
            **({"_named_notes": named_selection} if named_selection[1] else {}),
            **{key: options.pop(key) for key in (
                "directory_strategy", "scope_paths", "continue_from", "continue_carrier", "mode",
                "override_plan_readiness", "_plan_answers", "workspace", "attachment_paths", "_document_intent",
                "_document_first_start", "input_files", "_prepared_inputs") if key in options},
        )
        # Every configured-session start lands here — the host's pre-start
        # (charter, owner 2026-08-28/29) and any model-issued retry/replacement
        # alike. Mark the physical start from the host-owned typed result,
        # including the uncustodied branch: a run may already be live even when
        # its durable custody row could not be written. Without this marker the
        # episode could mint a false zero-run receipt after a successful start
        # and nanny economics would miss real activity.
        _mark_actor_physical_start(ctx, result, assignment)
        payload = delegate_payload(result)
        if isinstance(selected_snapshot, dict):
            # Model-facing name: the snapshot's own handle; custody keeps the stored key.
            payload["selected_subagent_id"] = snapshot_handle(selected_snapshot)
            payload["config_fingerprint"] = str(
                selected_snapshot.get("config_fingerprint") or ""
            )
        if isinstance(work_order_source_request, dict):
            payload["work_order_source_request"] = dict(work_order_source_request)
        if retry_token and coordination_context:
            payload["coordination_text"] = "not sent: retry_of replays the recorded request unchanged"
        if effort_choice.get("persistent_replacement"):
            named_feedback.append(replacement_note(effort_choice))
        if named_feedback:  # spellings of knowledge_notes that meant the same, said the house way (arg_feedback)
            payload["note"] = "\n".join([*filter(None, [payload.get("note")]), *named_feedback])
        return _replace_tool_result(
            result, text=json.dumps(payload, ensure_ascii=False, indent=2))
    except SubagentSelectionError as exc:
        return _fail("delegate_start", exc.code, exc.detail)
    finally:
        _EXACT_START_SELECTION.reset(token)


def _bind_assigned_geometry(ctx: Any, options: dict, bootstrap: dict, access: str) -> None:
    """An assigned writer keeps its placement; evidence-only starts keep caller options, not writer defaults."""
    from ouroboros.delegate_directory import conflicts_with_assigned_placement, default_shaped_directory_options
    from ouroboros.tools.delegate import _derive_authority

    folder = ("directory_strategy", "scope_paths")
    geometry = {key: bootstrap[key] for key in (*folder, "workspace") if bootstrap.get(key) is not None}
    if not geometry:
        return
    shape = _derive_authority(ctx, access) if options.get("mode") in (None, "agent") else None
    if shape is None or shape.investigation or shape.access == "readonly":
        # Only the host bootstrap passes saved options as arguments; model calls own every option they pass.
        if options.get("_initial_bootstrap") and default_shaped_directory_options(*(geometry.get(key) for key in folder)):
            for key in folder:
                options.pop(key, None)
        return
    conflicts = [key for key, assigned in geometry.items() if options.get(key) is not None
                 and conflicts_with_assigned_placement(key, options[key], assigned)]
    if conflicts:
        reason = "workspace_in_place_unavailable" if conflicts == ["workspace"] else "directory_execution_unavailable"
        raise SubagentSelectionError(
            reason, f"To keep the assigned writer placement, omit conflicting options: {', '.join(conflicts)}.",
            {"definitely_unrun": True, "host_code": AGENT_FAULT_CODE})
    options.update({key: assigned for key, assigned in geometry.items() if options.get(key) is None})


def _leaf_effort_choice(ctx: Any, snapshot: Any, request: Any, choice: Any, retry_token: str) -> dict[str, Any]:
    """The delegated LEAF's effort fact for this start, ONE carrier from the request to the
    start body (``prepare_delegate_start_actor`` binds the route to its ``applied`` level).

    A configured session hands over the fact its dispatch decided; a direct start decides
    now (``choose_effort`` over the row's pin, its model-named level and the request, against
    the owner's CURRENT range, an absent request starting at the work's own level); a retry replays the stored body — ``auto``/omission is fine,
    another concrete level is a typed conflict. An unknown tier is a typed argument refusal.
    """
    from ouroboros.supervisor_route import work_effort
    from ouroboros.tools.control_subagent_spec import requested_child_effort

    requested, error = requested_child_effort(request, "delegate_start")
    if error:
        raise SubagentSelectionError("effort_invalid", error.split(": ", 1)[-1])
    if retry_token:
        if not requested:
            return {}
        from ouroboros import delegate_custody as custody

        stored = custody.invocation_record(custody.custody_root(ctx), retry_token) or {}
        body = stored.get("request") if isinstance(stored.get("request"), dict) else {}
        if str(body.get("effort") or "") == requested:
            return {}
        raise SubagentSelectionError(
            "retry_selector_conflict",
            "retry_of replays its recorded effort; omit effort (or pass auto) to retry.")
    if isinstance(choice, dict) and choice and not requested:
        return dict(choice)
    if not isinstance(snapshot, dict):
        return {}
    route = snapshot.get("route") if isinstance(snapshot.get("route"), dict) else {}
    level, source = choose_effort(
        requested, pin=snapshot.get("effort"),
        model_named=model_named_effort(RouteSpec(str(route.get("kind") or ""), str(route.get("target_id") or ""))),
        binds=effort_range_binds(getattr(ctx, "task_metadata", None)), rng=live_effort_range(),
        primary=work_effort(ctx))  # an Auto helper starts at its work's level, clamped into the bounds (06-1)
    return effort_fact(requested, level, source)


def _before_first_work_order_start(ctx: Any, bootstrap: dict) -> tuple[bool | None, str]:
    """Read first-start eligibility and the exact closed identity an explicit start would replace."""
    from ouroboros.delegate_bootstrap_identity import initial_receipt
    from ouroboros.store import StoreError

    if bootstrap.get("assignment_started"):
        return False, ""
    try:
        observed = dict(bootstrap)
        prior = initial_receipt(ctx, observed)
        if prior.get("claim_resolution") and not observed.get("assignment_inputs_held_by"):
            return True, prior["invocation_id"]
        return not (prior or bootstrap.get("initial_invocation_id")), ""
    except (OSError, ValueError, StoreError):
        return None, ""


def _mark_actor_physical_start(ctx: Any, result: "ToolResult", assignment: bool) -> None:
    """Record a successful actor-first physical start on the private bootstrap fact.

    This is deliberately an internal projection, not a new lifecycle ABI.  The
    durable custody/evidence rows remain authoritative; the projection only keeps
    the current host episode from treating a started (possibly uncustodied) run as
    a zero-run and seeds the existing nanny-activity accounting.
    """
    bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
    if not isinstance(bootstrap, dict):
        return
    # The DOMAIN status, never the host class: a started run is `started` (or
    # `started_uncustodied`), and a refusal that classified `ok` would otherwise
    # mint a physical-start marker over a run that never began.
    status = str(delegate_payload(result).get("status") or "")
    if status not in {"started", "started_uncustodied"}:
        return
    bootstrap["physical_started"] = True
    bootstrap["assignment_started"] = assignment or bootstrap.get("assignment_started", False)
    bootstrap["exact_start_pending"] = False
    bootstrap["physical_start_status"] = status
    ctx._nanny_physical_activity_seed = True


def delegate_start_entry(ctx: Any, prompt: str = "", _resolved_binding: Any = None, **params: Any) -> "ToolResult":
    params.pop("_after_initial_refusal", None)  # only the host's custody read selects this identity
    for key in ("retry_of", "continue_from"):  # one spelling before assignment, placement and mode
        if selector := str(params.pop(key, "") or "").strip():
            params[key] = selector
    # Only the private bootstrap and an omitted selector use the scheduled row.
    bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
    if isinstance(bootstrap, dict) and not (params.get("retry_of") or str(params.get("subagent_id") or "").strip()):
        task_id = str(getattr(ctx, "task_id", "") or "")  # pre-custody refusals are still durable attempts
        if any(str(params.get(key) or "").strip() for key in ("root", "bucket", "skill_name")):
            record_start_blocked(ctx, task_id, "configured_actor_resource_mismatch")
            return _fail("delegate_start", "configured_actor_resource_mismatch",
                         "An omitted selector keeps the assigned resource; choose an explicit row for a new request.")
        from ouroboros.delegate_bootstrap_identity import assignment_inputs
        from ouroboros.delegate_documents import task_contract

        first = False
        if not params.get("continue_from"):
            inherited = assignment_inputs(bootstrap, params)
            first, refused = _before_first_work_order_start(ctx, bootstrap)
            # An explicit [] also changes which addressed files the first start can stage.
            if first is None and (inherited.get("attachment_paths") or inherited.get("_prepared_inputs")
                                  or "inherited_attachment_paths" in task_contract(ctx)):
                record_start_blocked(ctx, task_id, "initial_invocation_unknown")
                return _fail("delegate_start", "initial_invocation_unknown", "The initial invocation could not be read, "
                             "so its saved file choices cannot be applied or omitted reliably. No new start was sent; reconcile custody.")
            if first is True:
                params.update(inherited)
                params["_after_initial_refusal"] = refused
        if not (prompt or params.get("_initial_bootstrap") or params.get("continue_from")):  # a continuation replaces nothing
            from ouroboros import delegate_custody as custody
            from ouroboros.delegate_recovery import unsettled_start_ids

            obligations = unsettled_start_ids(custody.custody_root(ctx), str(ctx.task_id))
            if obligations["open_run_ids"] or obligations["pending_invocation_ids"]:
                record_start_blocked(ctx, task_id, "replacement_requires_settlement")
                return _fail("delegate_start", "replacement_requires_settlement",
                             "An empty-prompt replacement needs verified settlement; use retry_of for an unresolved start, "
                             "or choose subagent_id and a new prompt for independent work.", **obligations)
        canonical_work_order = str(bootstrap.get("canonical_work_order") or "")
        if not canonical_work_order:
            record_start_blocked(ctx, task_id, "configured_work_order_unavailable")
            return _fail(
                "delegate_start", "configured_work_order_unavailable",
                "The canonical work order is unavailable; do not start a physical leaf "
                "from a prefix. Recover the task's complete chosen assignment.",
                work_order_fingerprint=str(bootstrap.get("work_order_fingerprint") or ""),
                work_order_chars=int(bootstrap.get("work_order_chars") or 0),
                host_fallback=False,
            )
        params.update({
            "snapshot": dict(bootstrap.get("snapshot") or {}),
            "compiled_work_order": True,
            "work_order_fingerprint": str(bootstrap.get("work_order_fingerprint") or ""),
            "_coordination_context": str(prompt or ""),
            # One first-assignment decision for all selected inputs and Persistent, not the nanny's physical activity.
            "_assignment_first": first, "effort_fact": dict(bootstrap.get("effort_fact") or {}),
        })
        if _resolved_binding is not None:
            params["_resolved_binding"] = _resolved_binding
        return exact_start(ctx, canonical_work_order, params)
    return exact_start(ctx, prompt, {**params, "_resolved_binding": _resolved_binding})


__all__ = [
    "SubagentSelectionError",
    "apply_task_start_settings",
    "configured_actor_route",
    "current_model_visible_subagent_catalog",
    "current_subagent_alternatives",
    "delegate_start_entry",
    "effective_runtime_subagent_settings",
    "exact_session_binding",
    "exact_start",
    "model_visible_subagent_catalog",
    "prepare_delegate_start_actor",
    "resolve_configured_actor_dispatch",
    "review_facts_block", "review_records_block",
    "select_subagent_snapshot",
    "validate_subagent_snapshot",
]
