"""Every review surface builds its pool through ``review_pool_slots`` from the task's
``OUROBOROS_SUBAGENTS``. Each enabled row marked ``review_eligible`` supplies its stored
id, route, account, effort, processing and delivery. The list switch governs delegation
alone. API seats retrieve with native tools unless ``delivery`` says ``packet``. Sessions
always retrieve. A malformed route raises because guessing could spend API money or
delegate without the owner's choice.

An empty pool (``review_pool_state``) leaves Main alone. Saving a roster with agents
but no reviewer requires ``allow_empty_review_pool`` (``review_pool_save_error``).
"""

from __future__ import annotations

import contextlib as _contextlib
import contextvars as _contextvars
import json
from ouroboros.settings_integrity import SettingsDocumentUnknown, runtime_catalog_settings
from ouroboros.model_slots import resolve_processing_preference
import pathlib
import threading
from dataclasses import InitVar, dataclass, replace
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from ouroboros.review_session_usage import incomplete_review_cash, review_cost_facts, review_credit_observed

if TYPE_CHECKING:  # annotation-only; review_records imports this module's leaves at call time
    from ouroboros.review_records import ReviewSlot, ReviewTier

from ouroboros.route_spec import (
    ROUTE_KIND_AGENT_SESSION as SHARED_ROUTE_KIND_SESSION,
    ROUTE_KIND_API_MODEL as SHARED_ROUTE_KIND_API,
    RouteSpec,
    model_named_effort,
)
from ouroboros.runtime_mode_policy import effort_range_binds
from ouroboros.settings_integrity import live_effort_range
from ouroboros.settings_scales import choose_effort

ROUTE_KIND_API = "api_chat"
ROUTE_KIND_SESSION = "agent_session"

# The saved delivery of an api row (``ConfiguredReviewerSlot.delivery``): the
# catalog's vocabulary (``configured_subagents.REVIEW_DELIVERIES``).
DELIVERY_NATIVE = "native"
DELIVERY_PACKET = "packet"


@dataclass(frozen=True)
class ConfiguredReviewerSlot:
    """One configured reviewer row: identity, delivery, strength."""

    slot_id: str
    kind: str  # api_chat | agent_session
    target_id: str  # API model id, or opaque ``harness[=model]`` session spec
    # The owner's pin. Empty is Auto: a level in the model name when present, else a
    # wave's order clamped into the owner's effort range, else the range's top (``row_effort``).
    effort: str = ""
    # Opaque session spec shared by delivery and fingerprint. Empty for API rows.
    session_target: str = ""
    # Optional managed account pin for session or raw-model delivery; '' = Auto.
    profile_id: str = ""
    # Catalog reference resolved once from the frozen roster. Empty for a direct row.
    subagent_id: str = ""
    use_local: Optional[bool] = None  # Runtime task override only; never a second settings policy.
    processing_preference: str = ""  # Effective preference captured when the row is loaded.
    # An api row's saved delivery (the catalog field): "native" reads the
    # subject in bounded native tool rounds, "packet" receives the assembled
    # pack (the fallback for a model without tool calling). '' means native —
    # the catalog's default; the old "empty = packet" reading of a lane row
    # lives only inside the frozen migration reader (``review_pool_migration``).
    delivery: str = ""
    # Captured catalog rights; absent historical rows remain read-only.
    access: str = ""
    # A session row's remote engine connection (``remote_engines``): its seat starts there through the same staged
    # transport as a delegated run; '' = the owned engine. Never run locally in its place.
    engine: str = ""
    held_processing: InitVar[ReviewTier | None] = None
    row_processing: InitVar[dict | None] = None  # Session choice outside asdict and the paid key.

    def __post_init__(self, held_processing, row_processing):
        if held_processing:
            object.__setattr__(self, "held_processing", held_processing)
        if self.is_session and row_processing is not None:
            object.__setattr__(self, "row_processing", row_processing)

    @property
    def is_session(self) -> bool:
        return self.kind == ROUTE_KIND_SESSION

    @property
    def native_retrieval(self) -> bool:
        """An ``api_chat`` row that reads the subject itself in bounded native
        tool rounds: every api row whose delivery is not ``packet``. Derived
        from the delivery field ALONE — a catalog row's id says nothing about
        how it delivers (F8).

        Kept OFF the closed public route vocabulary (``api_chat`` stays the
        wire kind); executor selection and admission read this derived fact.
        """
        return self.kind == ROUTE_KIND_API and self.delivery != DELIVERY_PACKET

    @property
    def retrieves(self) -> bool:
        """Delivery class: the reviewer reads the subject with its own tools.

        THE predicate admission/fit/authority callers must use instead of
        route-name comparisons — a session row and a native-retrieval api row
        are one class here, and neither receives an assembled packet.
        """
        return self.is_session or self.native_retrieval


def _validate_concrete_session_target(route: RouteSpec, where: str) -> None:
    """A structured session row names one concrete delegated route.

    ``parse_route_spec`` owns the shared JSON shape and deliberately accepts an
    opaque target.  Reviewer rows additionally promise exact delivery, so a
    non-empty sentinel/malformed target that the canonical delegated-route
    parser resolves to ``None`` must be refused here instead of reaching a
    consumer that may interpret ``None`` as permission to use a shared route.
    """
    if not route.is_session or not route.target_id:
        return
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.subagents import parse_subagent_harness

    if parse_subagent_harness(route.target_id) is None:
        raise ValueError(
            f"{SUBAGENTS_SETTING}: {where} session target "
            f"{route.target_id!r} does not name a concrete harness route"
        )


def _catalog_row_slot(row: Any, settings: Any, *, where: str = "", allow_env_fallback: bool = False) -> ConfiguredReviewerSlot:
    """ONE catalog row as the frozen reviewer row every review surface runs.

    ``slot_id`` IS the row's stored id; model, route, pin, effort, processing and
    delivery are the row's own facts under ``settings``, seated where its agent's own
    Engine says (``remote_placement.seat_route``: off This Mac, that computer's Auto
    account). A session row also promises one concrete harness route, as a lane row did.
    """
    from ouroboros.remote_placement import payment_route, seat_route
    from ouroboros.review_records import ReviewTier
    from ouroboros.route_spec import route_spec_dict
    from ouroboros.supervisor_route import actor_processing, row_processing

    where = where or f"row {row.subagent_id!r}"
    route = seat_route(row.subagent_id, row.route, settings)
    # The raw catalog still distinguishes an explicitly empty field from one the old writer omitted.
    intent = row_processing(row, settings, allow_env_fallback=allow_env_fallback)
    target = payment_route(route_spec_dict(route, api_kind=SHARED_ROUTE_KIND_API, pin_key="credential_profile_id"))
    options = {}
    processing = actor_processing(intent, target, options=options, settings=settings)
    if route.is_session:
        _validate_concrete_session_target(route, where)
        # Keep the original payer for the physical send. A legacy default may be
        # part of the seat's identity but was never a choice for its session.
        choice = intent if intent.pop("processing_explicit", False) else {}
        return ConfiguredReviewerSlot(
            slot_id=row.subagent_id, kind=ROUTE_KIND_SESSION, target_id=route.target_id,
            effort=row.effort, session_target=route.target_id, profile_id=route.credential_profile_id,
            subagent_id=row.subagent_id, processing_preference=processing, access=row.access, engine=route.engine,
            row_processing=choice,
        )
    # Preserve the original choice for Switch back, even if this seat starts elsewhere.
    # Rebinding at delivery could grant a replacement API key the previous key's Fast.
    chosen = intent.get("processing_chosen_on")
    held = None
    if chosen and (processing or actor_processing(intent, chosen, options=options, settings=settings)):
        revision, _ = options.get("processing_connection", ("", ""))
        held = ReviewTier(intent["processing_preference"], tuple(chosen), revision)
    return ConfiguredReviewerSlot(
        slot_id=row.subagent_id, kind=ROUTE_KIND_API, target_id=route.target_id,
        effort=row.effort, profile_id=route.credential_profile_id, subagent_id=row.subagent_id,
        processing_preference=processing, held_processing=held, delivery=row.delivery or DELIVERY_NATIVE,
    )


def _catalog_settings(snapshot: Any = None) -> Any:
    """The settings plane the pool reads: an explicit settings snapshot (a task's,
    a save handler's incoming document, a benchmark container's), else the task's
    catalog or the document (``runtime_catalog_settings``). A document that cannot
    be read is the typed catalog failure, never an empty pool reviewed by Main."""
    if snapshot is not None:
        return snapshot
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    try:
        return runtime_catalog_settings()
    except SettingsDocumentUnknown as exc:
        raise ValueError(f"{SUBAGENTS_SETTING} is unknown: {exc}") from exc


def _parse_catalog(settings: Any) -> Any:
    """The catalog document itself (``parse_configured_subagents``), WITHOUT the
    delegation resolver: the pool must read a switched-off catalog's marked rows
    (review is not switched off by a transfer, F6). ``None`` when the key is
    absent or blank; a malformed document raises its typed error."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, parse_configured_subagents

    raw = settings.get(SUBAGENTS_SETTING) if hasattr(settings, "get") else None
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    from ouroboros.remote_placement import with_computers
    return with_computers(parse_configured_subagents(raw), settings)  # names rows; a seat is placed per row


def _pool_rows(settings: Any, *, allow_env_fallback: bool = False) -> List[ConfiguredReviewerSlot]:
    """The pool under ``settings``: enabled rows the owner marked review-eligible,
    in catalog order. The catalog's global switch is deliberately not consulted."""
    config = _parse_catalog(settings)
    if config is None:
        return []
    return [
        _catalog_row_slot(row, settings, where=f"items[{index}]", allow_env_fallback=allow_env_fallback)
        for index, row in enumerate(config.items)
        if row.enabled and row.review_eligible
    ]


def review_pool_rows(snapshot: Any = None) -> List[ConfiguredReviewerSlot]:
    """The owner's marked rows as frozen reviewer rows (not yet delivery slots): catalog
    order, ``slot_id == subagent_id``, ``[]`` for an empty pool (the Main seat the surfaces
    then run is not a catalog row). ``snapshot`` as in :func:`review_pool_slots`."""
    return _pool_rows(_catalog_settings(snapshot), allow_env_fallback=snapshot is None)


def catalog_review_row(snapshot: Any, selector: str) -> ConfiguredReviewerSlot:
    """ONE enabled catalog row named by its handle or stored id, as a reviewer row.

    The author's ``review_change`` names any enabled row — marked or not — as a
    seat of its own wave; the catalog's global switch is not consulted (it
    governs delegation). An unknown or ambiguous selector, a disabled row, an
    absent or malformed catalog are the parser's typed ``ValueError``.
    """
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, resolve_roster_selector

    settings = _catalog_settings(snapshot)
    config = _parse_catalog(settings)
    if config is None:
        raise ValueError(f"{SUBAGENTS_SETTING} is not configured; no row is named {selector!r}")
    row, code, detail = resolve_roster_selector(config, str(selector or ""), settings)
    if row is None:
        raise ValueError(f"{SUBAGENTS_SETTING}: {code}: {detail}")
    if not row.enabled:
        raise ValueError(f"{SUBAGENTS_SETTING}: row {selector!r} is switched off (enabled: false)")
    return _catalog_row_slot(row, settings, allow_env_fallback=snapshot is None)


def main_review_row(snapshot: Any = None) -> ConfiguredReviewerSlot:
    """Main under one snapshot for /review (3A), deep self-review and an empty pool.

    The executor sends as reviewer:main. Capture Main's model, local flag, processing
    and pinned profile here because an empty account override selects Auto. Invalid
    pins raise just as they do on Main's own calls.
    """
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
    from ouroboros.review_records import ReviewTier
    from ouroboros.route_choice import live_route_scope
    from ouroboros.subagents import _lane_model, _use_local_for_lane

    plane = None if snapshot is None else dict(snapshot)
    # Project the chosen route without presenting its saved credentials as launch
    # overrides. The payer check needs the same launch inputs as the actual send.
    with live_route_scope(read_only_settings=plane):
        model = _lane_model("main")
        local, options = _use_local_for_lane("main", model), {}
        tier = resolve_processing_preference("main", model=model, use_local=local, options=options,
                                             settings=plane, strict_retired=False)
        revision = options["processing_connection"][0] if options else ""
        profile = str(model_role_option(MODEL_ACCOUNTS_KEY, "main") or "")
        held = ReviewTier(tier, (model, local), revision, profile) if options else None
        return ConfiguredReviewerSlot(slot_id="main", kind=ROUTE_KIND_API, target_id=model,
                                      use_local=local, held_processing=held, profile_id=profile,
                                      processing_preference=tier)


def review_pool_state(raw: Any) -> Dict[str, str]:
    """``{"state": structured|empty|error, "error": str}`` of ONE catalog document.

    ``structured``: at least one enabled, marked row; ``empty``: a readable
    catalog (or none) with no such row — a configured fact, never an absence, whose
    reviews run on the Main model alone; ``error``: a malformed catalog, with its typed text.
    """
    try:
        rows = _pool_rows({"OUROBOROS_SUBAGENTS": raw})
    except ValueError as exc:
        return {"state": "error", "error": str(exc)}
    return {"state": "structured" if rows else "empty", "error": ""}


def review_pool_save_error(raw: Any, *, allow_empty: bool) -> str:
    """The SAVE-path judge of an empty pool; ``""`` means acceptable.

    A catalog that has rows but no review mark would silently leave every review
    surface to the Main model alone, so the save is refused (400) unless the owner
    says ``allow_empty_review_pool`` — the one place "empty" is confirmed rather
    than inferred. An absent catalog, a catalog without rows, or a marked row
    pass; a malformed catalog returns its typed text.
    """
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return ""
    try:
        config = _parse_catalog({"OUROBOROS_SUBAGENTS": raw})
    except ValueError as exc:
        return str(exc)
    if config is None or not config.items or allow_empty:
        return ""
    if any(row.enabled and row.review_eligible for row in config.items):
        return ""
    return "no reviewers marked; mark at least one row or save with `allow_empty_review_pool`"


# ---------------------------------------------------------------------------
# The composed pool: one ``review_change`` wave's seats.
# ---------------------------------------------------------------------------


class PoolSeat(NamedTuple):
    """One seat of a composed wave: the reviewer row as it runs, the parts of the
    brief it judges (``change`` / ``coupling``), and whether the author added it
    beside the configured pool (``additional``: it is heard, not counted)."""

    slot: ReviewSlot
    parts: Tuple[str, ...]
    additional: bool = False


class PanelCompositionError(ValueError):
    """A typed refusal before any review is dispatched or paid."""


@dataclass(frozen=True)
class ComposedPanel:
    seats: Tuple[PoolSeat, ...]
    override: bool
    facts: Dict[str, Any]

    @property
    def additional(self) -> Tuple[str, ...]:
        return tuple(seat.slot.slot_id for seat in self.seats if seat.additional)

    @property
    def assigned(self) -> Tuple[Tuple[str, str, str], ...]:
        return tuple(sorted((slot.slot_id, part, "additional" if extra else "assigned")
                            for slot, parts, extra in self.seats for part in parts))


def review_strictness(mode: Optional[str] = None) -> str:
    """The panel rule in force: ``cyber_pro`` composes freely, ``advisory`` keeps the counted floor."""
    from ouroboros.config import get_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    return "cyber_pro" if mode_has_unrestricted_agency(mode if mode is not None else get_runtime_mode()) else "advisory"


# Surfaces with a counted floor outside Cyber Pro: a named subset needs at least one
# ticked reviewer and a reason when it narrows the pool. ``result_required`` is the host fact "this is a Required root result wave"
# (``review_result.required_root_wave``), never a model argument. Auto, a child and
# Cyber Pro stay on ``result`` / free composition. ``chosen_by`` is the caller's.
_COUNTED_FLOOR_SURFACES = frozenset({"own_body", "skill", "plan_first", "result_required"})


def compose_review_panel(reviewers: Sequence[str] = (), reason: str = "", *, surface: str,
                         strictness: Optional[str] = None, snapshot: Any = None,
                         pool: Optional[Sequence[Any]] = None, reviewer_effort: str = "",
                         coupling_only: Sequence[str] = (), chosen_by: str = "ouroboros",
                         reason_field: str = "reason") -> ComposedPanel:
    """Compose one frozen wave; the counted-floor surfaces keep the reason rule.

    Those are body, skill, a first body-plan ask, and a Required root result wave.
    Narrowing on them outside Cyber Pro requires a reason; an adviser neither
    satisfies the counted minimum nor acquires authority from its delivery. Optional
    plan follow-ups, preflight, Auto/child result waves and Cyber Pro keep named-row
    composition; only Cyber Pro may seat advisers alone (a wave with no counted
    verdict). Omission selects the pool, including its disclosed Main fallback.
    ``chosen_by`` is whatever the caller records (the host floor passes ``host``).
    The caller retains these facts on retries.
    """
    from ouroboros.configured_subagents import MAX_CONFIGURED_SUBAGENTS
    from ouroboros.review_ledger import seat_parts
    from ouroboros.settings_scales import effort_rank

    if not isinstance(reason, str) or not isinstance(reviewers, (list, tuple)) or any(not isinstance(name, str) for name in reviewers):
        raise PanelCompositionError(f"REVIEW_PANEL_ARGUMENT: reviewers must be a list of row ids or handles and {reason_field} must be a string. No review was dispatched ($0).")
    strictness = strictness or review_strictness()
    configured = list(pool) if pool is not None else review_pool_slots(snapshot)
    main_alone = len(configured) == 1 and configured[0].slot_id == "main" and not configured[0].subagent_id
    ordered = (review_pool_slots(snapshot, default_effort=reviewer_effort)
               if reviewer_effort and pool is None else configured)
    by_id = {slot.slot_id: slot for slot in ordered}
    # A caller's pool comes with the order already applied: each row's own level is read without it.
    own = {slot.slot_id: slot.effort for slot in (
        review_pool_slots(snapshot) if reviewer_effort and pool is not None else configured)}

    def resolve(name: str) -> Any:
        if name in by_id:
            return by_id[name]
        try:
            row = catalog_review_row(snapshot, name)
        except ValueError as exc:
            raise PanelCompositionError(f"REVIEWER_UNKNOWN: reviewer {name!r} is not an enabled catalog row ({exc})") from exc
        if row.subagent_id in by_id:
            return by_id[row.subagent_id]
        own[row.subagent_id] = _delivery_slot(row, role_hint="").effort
        return _delivery_slot(row, role_hint="", default_effort=reviewer_effort)

    named = list({slot.slot_id: slot for slot in map(resolve, reviewers)}.values())
    requested = {slot.slot_id for slot in named}
    counted = requested & by_id.keys()
    narrowed = surface != "preflight" and bool(named) and counted != by_id.keys()
    counted_hint = "name main (the empty pool's counted seat)" if main_alone else "name at least one reviewer from the review pool"
    if strictness != "cyber_pro" and narrowed and surface in _COUNTED_FLOOR_SURFACES:
        if not counted:
            raise PanelCompositionError(f"REVIEW_PANEL_EMPTY: {counted_hint}; advisers are heard, not counted. No review was dispatched ($0).")
        if not str(reason).strip():
            raise PanelCompositionError(f"REVIEW_PANEL_REASON_REQUIRED: a panel with fewer than all ticked reviewers requires a reason. Supply {reason_field} or omit reviewers to ask the whole pool. No review was dispatched ($0).")
    selected = ordered if not named else [slot for slot in named if slot.slot_id in by_id]
    seats = [PoolSeat(slot, tuple(seat_parts(slot))) for slot in selected]
    seats.extend(PoolSeat(slot, tuple(seat_parts(slot)), surface != "preflight")
                 for slot in named if slot.slot_id not in by_id)
    coupling, ignored = [(name, resolve(name)) for name in coupling_only], []
    for name, slot in coupling:
        if any(seat.slot.slot_id == slot.slot_id for seat in seats):
            ignored.append(name)
        elif not slot.retrieves:
            # #6659 defect 6: a packet row has no tools of its own, so the wave sends it the
            # change packet alone — seating it here would pay for the coupling question it
            # never saw and read its change answer as the coupling answer. Refuse before send.
            raise PanelCompositionError(
                f"REVIEWER_COUPLING_PACKET: coupling_only reviewer {name!r} is a packet row with no tools "
                f"of its own; the coupling question is asked only of a seat that retrieves, and a packet "
                f"seat receives the change packet alone. Name it in reviewers to seat it on the change, "
                f"or name a retrieving row in coupling_only. No review was dispatched ($0).")
        else:
            seats.append(PoolSeat(slot, tuple(seat_parts(slot, coupling_only=True)), True))
    counted_seated = any(not seat.additional for seat in seats)
    if not counted_seated and surface not in {"plan", "plan_first"} and strictness != "cyber_pro":
        raise PanelCompositionError(f"REVIEW_PANEL_EMPTY: {counted_hint}; an added critic never satisfies quorum. No review was dispatched ($0).")
    if len(seats) > MAX_CONFIGURED_SUBAGENTS:
        raise PanelCompositionError(f"REVIEW_PANEL_TOO_LARGE: a wave seats at most {MAX_CONFIGURED_SUBAGENTS} reviewers (this call asks {len(seats)}).")
    applied = [seat.slot.slot_id for seat in seats if reviewer_effort and seat.slot.declared_effort]
    facts = {
        "pool": [{"seat_id": slot.slot_id, "model": slot.model, "effort": slot.effort,
                  "delivery": "retrieving" if slot.retrieves else "packet",
                  "route": str(getattr(slot.route, "value", slot.route))} for slot in configured if not main_alone],
        "pool_empty": main_alone, "main_self_review": main_alone and counted_seated,
        "chosen_by": chosen_by, "strictness": strictness, "reason": str(reason),
        "composition": "full_pool" if not named else "composed",
        "reason_missing": narrowed and not str(reason).strip(),
        "reviewers_requested": list(reviewers), "coupling_only": list(coupling_only), "coupling_only_ignored": ignored,
        "requested_role_ids": {"reviewers": sorted(requested), "coupling_only": sorted({slot.slot_id for _, slot in coupling})},
        "additional": [seat.slot.slot_id for seat in seats if seat.additional], "not_reached": [],
        "assigned": [seat.slot.slot_id for seat in seats if not seat.additional],
        "seats": sum(not seat.additional for seat in seats), "additional_seats": sum(seat.additional for seat in seats),
        "reviewer_effort": {"order": reviewer_effort, "applied": applied,
                            "not_applied": [seat.slot.slot_id for seat in seats if reviewer_effort and seat.slot.slot_id not in applied],
                            "weaker_than_configured": [seat.slot.slot_id for seat in seats if seat.slot.slot_id in applied
                                and effort_rank(seat.slot.effort) < effort_rank(own[seat.slot.slot_id])]},
    }
    if surface == "preflight":
        for key in ("pool", "strictness", "pool_empty", "main_self_review", "reason_missing"):
            facts.pop(key, None)
    return ComposedPanel(tuple(seats), True, facts)


# Context-local: a concurrent wave on another thread keeps the configured pool,
# while the wave's own threads run under ``contextvars.copy_context`` and read
# this composition.
_COMPOSED_POOL: "_contextvars.ContextVar[Optional[Tuple[PoolSeat, ...]]]" = _contextvars.ContextVar(
    "review_composed_pool", default=None)


@_contextlib.contextmanager
def composed_review_pool(seats: Sequence[PoolSeat]):
    """Every pool reader in this block sees exactly these seats (``review_pool_slots``
    returns their rows in this order; ``composed_pool_seats`` their parts)."""
    token = _COMPOSED_POOL.set(tuple(seats))
    try:
        yield
    finally:
        _COMPOSED_POOL.reset(token)


def composed_pool_seats() -> Optional[Tuple[PoolSeat, ...]]:
    """The composition in force, or ``None`` outside a composed wave (the pool
    projection reads a seat's ``parts`` from here; the ledger's ``seat_parts``
    derives them from delivery for the configured pool)."""
    return _COMPOSED_POOL.get()


def row_at_effort_order(row: ConfiguredReviewerSlot, effort: str) -> Optional[ConfiguredReviewerSlot]:
    """The row carrying the level a caller's order resolves to (``row_effort``'s rule):
    ``None`` when the order does not apply — a level in the model name, or an owner pin
    while the range binds."""
    return replace(row, effort=row_effort(row, default=effort)) if _order_applies(row, effort) else None


def reviewer_slot_config_error() -> str:
    """The pool's configuration error — the catalog's row-precise parse text — or ''.

    Thin facade for the surfaces that must refuse loudly instead of reviewing
    on an unreadable pool (plan review, skill review, the settings panel). An
    empty pool is NOT an error here (it is a configured fact: the Main model
    reviews alone). No caching: the check re-parses so a hot-reloaded
    fix is seen immediately."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    try:
        settings = _catalog_settings()
    except ValueError as exc:  # the settings document could not be read: the pool is unknown
        return str(exc)
    return review_pool_state(settings.get(SUBAGENTS_SETTING))["error"]


# ---------------------------------------------------------------------------
# Consumer accessors.
# ---------------------------------------------------------------------------


def _delivery_slot(
    row: ConfiguredReviewerSlot, *, role_hint: str,
    default_effort: str = "", rng: Optional[Dict[str, str]] = None, **slot_fields: Any,
) -> Any:
    """ONE configured row as the substrate's ``ReviewSlot``, carrying its own
    delivery: the route kind, the opaque session target and credential pin, the
    catalog binding, and — on an api row — the explicit native/packet fact."""
    from ouroboros.config import resolved_review_model_target
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_records import ReviewSlot, review_processing

    # Only an API row can use the local lane of its resolved typed target.
    local = not row.is_session and (row.use_local if row.use_local is not None else
                                    resolved_review_model_target(row.target_id).provider_route == "local")
    return ReviewSlot(
        slot_id=row.slot_id,
        model=row.target_id,
        effort=row_effort(row, default=default_effort, rng=rng),
        # "this row runs at the caller's order" (clamped into the range while it binds).
        declared_effort=default_effort if _order_applies(row, default_effort) else "",
        role_hint=role_hint,
        use_local=local,
        route=(ReviewRouteKind.AGENT_SESSION if row.is_session
               else ReviewRouteKind.API_CHAT),
        session_target=row.session_target,
        session_profile=row.profile_id,
        session_access=row.access if row.is_session else "",
        engine=row.engine if row.is_session else "",  # where the seat runs travels with it (``remote_engines``)
        subagent_id=row.subagent_id,
        **review_processing(row, row.target_id, local),
        # The row's saved delivery is its own fact, stated explicitly in BOTH
        # directions on an api row (F8); a session row always retrieves (None).
        native_retrieval_override=None if row.is_session else bool(row.native_retrieval),
        **slot_fields,
    )


def review_pool_slots(
    snapshot: Any = None,
    *,
    role_hint: str = "",
    default_effort: str = "", effort_range_override: Optional[Dict[str, str]] = None,
    **slot_fields: Any,
) -> List[Any]:
    """THE review pool as ``ReviewSlot`` rows — the one builder every review
    surface reads: the commit gate (through ``commit_triad_delivery``'s aligned
    vectors), plan review, skill review and the author's own wave. Inside
    ``composed_review_pool`` it is that wave's seats, in order.

    The pool is the catalog's enabled rows the owner marked review-eligible, in
    catalog order, read from ``snapshot`` (a task's frozen settings) or the
    applied runtime settings — never through the delegation resolver, and never
    gated by the catalog's global switch. Each row rides its own delivery and
    identity (``slot_id == subagent_id``). Effort is ``row_effort``'s rule under a
    caller's ``default_effort`` (a wave's order). ``slot_fields`` are the caller's
    per-surface ReviewSlot properties (timeout, output budget, temperature). A
    malformed catalog RAISES ValueError — every surface turns that into its typed
    refusal; a valid catalog with no marked row (none at all included) is ONE seat,
    the Main model reviewing alone: ``main``, the direct Main row ``/review`` runs by
    default (:func:`main_review_row`), a native reading seat asked every part. That
    is one model with no second opinion, said as for any one-seat pool
    (``single_reviewer_no_diversity``); ``review_pool_state`` still reads ``empty``.
    """
    composed = _COMPOSED_POOL.get()
    if composed is not None:
        extra = {**({"role_hint": role_hint} if role_hint else {}), **slot_fields}
        return [replace(seat.slot, **extra) if extra else seat.slot for seat in composed]
    # A review wave starts inside a running task: its seats read the owner's CURRENT range
    # once, together, so the decision, the roster fingerprint and the ordered-weaker
    # baseline of one build agree (the parent task keeps the range it started with).
    rng = live_effort_range() if effort_range_override is None else effort_range_override
    rows = _pool_rows(_catalog_settings(snapshot), allow_env_fallback=snapshot is None) or [main_review_row(snapshot)]
    return [
        _delivery_slot(row, role_hint=role_hint, default_effort=default_effort, rng=rng, **slot_fields)
        for row in rows
    ]


def triad_delivery_slots(
    *,
    role_hint: str = "",
    default_effort: str = "",
    **slot_fields: Any,
) -> List[Any]:
    """The pool under its historical name: an alias of ``review_pool_slots`` for
    the surfaces that still spell the builder this way (plan review, skill
    review, the commit gate's projection)."""
    return review_pool_slots(role_hint=role_hint, default_effort=default_effort, **slot_fields)


def commit_triad_delivery() -> Dict[str, Any]:
    """Aligned delivery vectors for commit, change, preflight, result and skill panels.

    Every vector follows the same slots, even after a seat is dropped. Callers
    turn a malformed roster's ValueError into a typed infrastructure refusal.
    """
    from ouroboros.model_wait import current_model_wait
    from ouroboros.review_ledger import seat_parts
    from ouroboros.review_records import apply_review_model_override

    slots = triad_delivery_slots(role_hint="multi-model review")
    waiter = current_model_wait()
    slots = [apply_review_model_override(slot, waiter.overrides) for slot in slots] if waiter else slots
    # Inside a composed wave the rows ARE its seats, in order (``review_pool_slots``);
    # their parts and the added-seat bit ride the same index.
    composed = composed_pool_seats() or ()
    return {
        "models": [slot.model for slot in slots],
        "routes": [slot.route for slot in slots],
        "efforts": [slot.effort for slot in slots],
        "session_targets": [slot.session_target for slot in slots],
        "session_profiles": [slot.session_profile for slot in slots],
        "session_accesses": [slot.session_access for slot in slots],
        "engines": [slot.engine for slot in slots],  # a session seat's remote engine ('' = owned)
        "row_processing": [slot.row_processing for slot in slots],
        "slot_ids": [slot.slot_id for slot in slots],
        "subagent_ids": [slot.subagent_id for slot in slots],
        # Per-row delivery class (#1334, F8): the row's own explicit fact; no
        # consumer may infer it from the catalog id every pool row carries.
        "retrieves": [bool(slot.retrieves) for slot in slots],
        "use_local": [slot.use_local for slot in slots],
        "processing_preferences": [slot.processing_preference for slot in slots],
        "held_processing": [slot.held_processing for slot in slots],
        # What each seat is ASKED: a composed seat's own parts (a ``coupling_only``
        # seat answers Part 2 alone), else derived from its delivery (``seat_parts``).
        "parts": [tuple(composed[i].parts) if i < len(composed) else tuple(seat_parts(slot))
                  for i, slot in enumerate(slots)],
        # A seat the author added beside the configured pool is heard, not counted.
        "additional": [bool(composed[i].additional) if i < len(composed) else False for i in range(len(slots))],
        # The pool is always a configured panel (the migration mints the factory
        # rows into the catalog; an empty one is the native Main seat), so the
        # pre-structured all-packet identity of the skill-review fingerprint never applies.
        "legacy_skill_fingerprint": False,
    }


def row_plan_retrieves(row_plan: Dict[str, Any], index: int) -> bool:
    """Read the aligned delivery vector; a row the vector does not cover is its
    route's own class with no native retrieval (a session retrieves, an api row
    receives the packet) — never inferred from an actor id (F8)."""
    flags = list(row_plan.get("retrieves") or [])
    if index < len(flags):
        return bool(flags[index])
    from ouroboros.review_execution import delivery_retrieves

    routes = list(row_plan.get("routes") or [])
    return index < len(routes) and delivery_retrieves(routes[index], False)


def _compound_effort(row: ConfiguredReviewerSlot) -> str:
    """The level the row's model NAME carries — a Cursor/Agy session slug's or a
    Claudexor-managed API model's (``route_spec.model_named_effort``), '' otherwise.
    It is the route's identity: ``validate_compound_session_effort`` refuses a
    contradicting pin at save time, and no order or range moves it."""
    kind = SHARED_ROUTE_KIND_SESSION if row.is_session else SHARED_ROUTE_KIND_API
    return model_named_effort(RouteSpec(
        kind=kind, target_id=(row.session_target or row.target_id) if row.is_session else row.target_id,
        credential_profile_id=row.profile_id,
    )) or ""


def _order_applies(row: ConfiguredReviewerSlot, order: str) -> bool:
    """Whether a wave's order decides this row: never a model-named row; a pinned row
    only in Cyber Pro; an Auto row always (the order is clamped while the range binds)."""
    if not order or _compound_effort(row):
        return False
    return not row.effort or not effort_range_binds()


def row_effort(row: ConfiguredReviewerSlot, *, default: str = "", rng: Optional[Dict[str, str]] = None) -> str:
    """ONE rule for a reviewer's effort (``settings_scales.choose_effort``): a level in the
    model name; else the owner's pin (the row's ``effort``) — which a caller's ``default``
    (a plan's or ``review_change``'s ``reviewer_effort`` order, a ``/review`` order) outranks
    only in Cyber Pro; else that order, clamped into the owner's effort range while it binds;
    else the top of the range — also for a caller-built row such as the deep review's Main
    row. ``rng`` is the range a pool build captured once; a lone call reads the owner's
    current range. No surface setting is read: the lane-era effort keys are retired and inert."""
    level, _source = choose_effort(default, pin=row.effort, model_named=_compound_effort(row),
                                   default_top=True, binds=effort_range_binds(),
                                   rng=rng if rng is not None else live_effort_range())
    return level


def row_effort_source(row: ConfiguredReviewerSlot) -> str:
    """How the row's effort with no order is decided: ``model_name``, ``pin`` or ``auto``."""
    return choose_effort("", pin=row.effort, model_named=_compound_effort(row), default_top=True,
                         binds=effort_range_binds(), rng=live_effort_range())[1]


# ---------------------------------------------------------------------------
# «Выполняется как» (D22): the last EFFECTIVE execution per seat.
#
# The UI projection of capability_delta — beside each SAVED catalog row, what the
# row REALLY ran as last time (route, model, effort, verdict method, any deltas),
# keyed by ``slot_id`` (== the row's ``subagent_id``). Disclosure, never
# enforcement: nothing reads this back into routing.
# ---------------------------------------------------------------------------

LAST_EXECUTION_FILENAME = "reviewer_slot_last_execution.json"
_LAST_EXECUTION_CAP = 64  # the pool is ≤ MAX_CONFIGURED_SUBAGENTS rows; the cap only bounds junk growth


def _last_execution_path() -> "pathlib.Path":
    from ouroboros.config import DATA_DIR

    return pathlib.Path(DATA_DIR) / "state" / LAST_EXECUTION_FILENAME


# `run_parallel_review` runs the triad and the scope surfaces CONCURRENTLY, in two
# threads of one process, and each finishes by folding its own rows into this one
# file. `write_text_atomic` makes the write untearable but cannot make the
# read-modify-write around it atomic: both threads read the same "before", and the
# slower one wrote its rows over the faster one's. The surface that vanished was
# whichever finished first — so the panel silently lost a whole row's «Выполняется
# как» line. In-process lock only: the concurrency is threads, not processes.
_LAST_EXECUTION_LOCK = threading.Lock()


def reviewer_slot_execution_rows(surface: str, actors: Any, slots_by_id: Dict[str, Any], *,
                                 record_id: str = "") -> Dict[str, Dict[str, Any]]:
    """One last-execution row per settled actor, keyed by slot id (pure: nothing written).

    The wave that ran these actors keeps the returned rows as ITS facts; the shared
    projection written by :func:`record_reviewer_slot_executions` may be overwritten by
    another surface's later run of the same seat."""
    from ouroboros.review_records import TYPED_FAILURE_FACT_KEYS, reported_review_cost
    from ouroboros.utils import utc_now_iso

    from ouroboros.review_execution_projection import api_reply_model, api_review_dispatch_evidence, requested_slot_tier

    rows: Dict[str, Dict[str, Any]] = {}
    for actor in actors or []:
        slot = slots_by_id.get(getattr(actor, "slot_id", ""))
        if slot is None:
            continue
        operation_state = getattr(actor, "operation_state", "")
        if operation_state == "pending_dispatch":
            continue  # released at the dispatch barrier: still running, recorded when it settles
        usage = dict(getattr(actor, "usage", {}) or {})
        route = getattr(slot, "route", None)
        route_kind = str(getattr(route, "value", route) or ROUTE_KIND_API)
        delegated_route = str(usage.get("delegated_route") or "")
        session = route_kind == "agent_session" or bool(delegated_route)
        # Explicit refusal (with or without a billing receipt) is not an execution, on either
        # route: Settings' projection shows no applied identity for a session nobody sent.
        # Absence of legacy evidence keeps the prior reading; a dispatched session is unchanged.
        dispatch_evidence = api_review_dispatch_evidence(usage, operation_state=operation_state)
        dispatched = operation_state != "not_dispatched" and (session or dispatch_evidence is not False)
        if session and (usage.get("delegated_start_unrequested") is True or usage.get("engine_claim") == "refused") and not any(
                usage.get(k) for k in ("pending_invocation_id", "delegated_run_id", "delegated_run_started")):
            dispatched = False  # A sealed refusal also proves no run, though its price stays unknown.
        reported = api_reply_model(usage) if dispatched and not session else ""
        effective: Dict[str, Any] = {
            "route": (f"agent_session:{delegated_route}" if delegated_route
                      else route_kind),
            **({"physical_dispatch_observed": True} if dispatched and (dispatch_evidence is True or usage.get("delegated_run_id")) else {}),
            # APPLIED honesty: a session shows the model its engine's final attempt
            # resolved, an api row the one its own reply named (``api_reply_model``; a
            # route the model wait switched to included). Neither the request's label
            # nor the accounting target the reply is priced under (``resolved_model``)
            # names what answered: a reply that names none leaves the model unknown.
            "model": str(usage.get("resolved_model") or "") if session else reported,
            # No scalar "effort": keep host-send evidence and the engine's
            # sourced report separate from the requested row below.
            "verdict_method": str(usage.get("verdict_method") or ""),
        }
        if isinstance(usage.get("processing"), dict):
            effective["processing"] = dict(usage["processing"])
        if isinstance(usage.get("effort_resolution"), dict):
            effective["effort_resolution"] = dict(usage["effort_resolution"])
        if session:
            from ouroboros.effort_evidence import terminal_prompt_cache_ttl

            ttl_receipt = terminal_prompt_cache_ttl(
                usage.get("observed_attempt"),
                (usage.get("review_source_delivery") or {}).get("prompt_cache_ttl"),
            )
            if isinstance(ttl_receipt, dict):
                effective["prompt_cache_ttl"] = ttl_receipt
        # D29 applied account/access, verbatim from the engine receipt; absent
        # keys mean the telemetry predates the receipt — shown as absence.
        if usage.get("applied_profile"):
            effective["profile_id"] = str(usage["applied_profile"])
        if usage.get("applied_access"):
            effective["access"] = str(usage["applied_access"])
        if not session:
            if getattr(actor, "status", "") == "error" and usage.get("physical_dispatch_observed") is True:
                effective.update({"provider": usage["provider"]} if "provider" in usage else {})  # None remains an observed gap
                effective["model"] = usage.get("resolved_model", effective["model"]) or ""
            elif usage.get("provider"):
                effective["provider"] = str(usage["provider"])  # the provider that reply was served by
        if not dispatched:
            # Nothing was witnessed sending: no route, model, verdict or account to
            # claim. ``requested`` below keeps the configured row intact.
            effective = {"route": "", "model": ""}
        row: Dict[str, Any] = {
            "ts": utc_now_iso(),
            "surface": str(surface or ""),
            "requested": {
                "route_kind": route_kind,
                "model": str(getattr(slot, "model", "") or ""),
                # The ROW's effort. A caller-declared one-off (plan review's
                # reviewer_effort) is disclosed separately, never shown as the
                # row's saved configuration.
                "effort": "" if getattr(slot, "declared_effort", "") else str(getattr(slot, "effort", "") or ""),
                **({"declared_effort": str(slot.declared_effort)} if getattr(slot, "declared_effort", "") else {}),
                "session_target": str(getattr(slot, "session_target", "") or ""),
                "profile_id": str(getattr(slot, "session_profile", "") or ""),
                "access": str(getattr(slot, "session_access", "") or "readonly") if session else "",
                # Actor binding, when the row is a configured-subagent
                # reference ('' = direct row) — disclosure, never routing.
                "subagent_id": str(getattr(slot, "subagent_id", "") or ""),
                "processing_preference": requested_slot_tier(slot, usage),
            },
            "effective": effective,
            **({"reported_model": reported} if reported else {}),
            **({"effort": dict(usage["effort"])} if isinstance(usage.get("effort"), dict) else {}),
            "capability_delta": usage.get("capability_delta") or [],
            "status": str(getattr(actor, "status", "") or ""),
            **review_cost_facts(reported_review_cost(usage), route=route_kind, model=str(getattr(slot, "model", "") or ""),
                                observed=effective if dispatched else {"source": operation_state},
                                incomplete=incomplete_review_cash(usage),
                                credit_selected=dispatched and review_credit_observed(usage)),
            **({"review_record_id": str(record_id)} if record_id else {}),
        }
        # B1: typed failure facts, present only when the substrate carried them
        # (a later health surface reads them; absence stays honest absence).
        # ONE shared key list with the plan-row/wave projections (sources differ).
        row.update({key: value for key in TYPED_FAILURE_FACT_KEYS if (value := getattr(actor, key, None))})
        rows[str(actor.slot_id)] = row
    return rows


def collected_slot_execution(seat: Dict[str, Any], raw: Dict[str, Any], *, surface: str = "",
                             record_id: str = "") -> Dict[str, Dict[str, Any]]:
    """The execution row of ONE collected operation, for the ledger seat it settles late
    (``review_ledger.settle_from_collected``): built from the usage that same operation saved
    (``raw["usage"]``) and the seat's own requested row, never from the shared projection, which
    another wave of the same seat may have rewritten. Empty when that usage proves no execution:
    a seat never sent or of unknown outcome gains no route. The legacy receipt fallback reads a
    cost or a reservation id alone as a send; this collected path never does — typed dispatch
    evidence proves the send, and so does a legacy reply naming the route it was served on (a
    session's delegated route, a resolved model or provider), never a configured default or a price."""
    from types import SimpleNamespace

    from ouroboros.review_execution_projection import api_reply_model, api_review_dispatch_evidence

    usage, state = raw.get("usage"), str(raw.get("operation_state") or "")
    sent = api_review_dispatch_evidence(usage, operation_state=state) if isinstance(usage, dict) else False
    if sent is None:
        sent = bool(usage.get("delegated_route") or usage.get("resolved_model") or usage.get("provider") or api_reply_model(usage))
    if sent is not True:
        return {}
    requested = seat.get("requested") if isinstance(seat.get("requested"), dict) else {}
    seat_id = str(seat.get("seat_id") or "")
    slot = SimpleNamespace(route=SimpleNamespace(value=str(requested.get("route") or ROUTE_KIND_API)),
                           row_processing=requested.get("row_processing"),
                           session_profile=str(requested.get("profile") or ""),
                           **{key: str(requested.get(key) or "") for key in (
                               "model", "effort", "session_target", "subagent_id", "processing_preference")})
    actor = SimpleNamespace(slot_id=seat_id, operation_state=state, usage=usage, status=str(raw.get("status") or ""))
    return reviewer_slot_execution_rows(surface, [actor], {seat_id: slot}, record_id=record_id)


def record_reviewer_slot_executions(surface: str, actors: Any, slots_by_id: Dict[str, Any], *,
                                    record_id: str = "", keep_on: Any = None) -> Dict[str, Dict[str, Any]]:
    """Record each actor's last effective execution (best-effort, atomic) and return
    the rows this call wrote (:func:`reviewer_slot_execution_rows`).

    Written under the process data root (``config.DATA_DIR``), never a
    ToolContext review drive: UI state beside the saved settings, not per-task
    forensics — those live in the durable actor records already. An isolated
    contributor review's data root IS its review drive, so its markers stay there.
    ``record_id`` names the review ledger record the execution belongs to when the
    caller already holds it; a surface that learns the id only after its wave
    settled binds it afterwards with ``bind_reviewer_slot_record_id``. ``keep_on`` (the
    wave's ctx) receives the same rows as ``_last_review_slot_executions`` for the wave's
    ledger record, merged under the same lock: the triad and scope halves of one wave
    record concurrently, and a read-then-replace outside the lock would drop one half.
    """
    from ouroboros.utils import write_text_atomic

    rows = reviewer_slot_execution_rows(surface, actors, slots_by_id, record_id=record_id)
    path = _last_execution_path()
    with _LAST_EXECUTION_LOCK:
        if keep_on is not None and rows:
            kept = getattr(keep_on, "_last_review_slot_executions", None)
            setattr(keep_on, "_last_review_slot_executions", {**(kept if isinstance(kept, dict) else {}), **rows})
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        data.update(rows)
        if len(data) > _LAST_EXECUTION_CAP:
            ordered = sorted(data.items(), key=lambda kv: str(kv[1].get("ts") or ""))
            data = dict(ordered[-_LAST_EXECUTION_CAP:])
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=1))
    return rows


def bind_reviewer_slot_record_id(executions: Any, record_id: str) -> None:
    """Name the review ledger record on the projection rows a settled wave itself wrote
    (the gate learns the id after its seats recorded themselves). ``executions`` are
    that wave's own rows (:func:`reviewer_slot_execution_rows`): a projection row is
    bound only when its timestamp is the wave's — a later run of the same seat by
    another surface keeps its own id. Best-effort, atomic."""
    from ouroboros.utils import write_text_atomic

    record_id = str(record_id or "")
    if not record_id or not isinstance(executions, dict):
        return
    path = _last_execution_path()
    with _LAST_EXECUTION_LOCK:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        changed = False
        for slot_id, own in executions.items():
            row = data.get(str(slot_id))
            own_ts = str(own.get("ts") or "") if isinstance(own, dict) else ""
            if isinstance(row, dict) and own_ts and str(row.get("ts") or "") == own_ts:
                row["review_record_id"] = record_id
                changed = True
        if changed:
            write_text_atomic(path, json.dumps(data, ensure_ascii=False, indent=1))


def reviewer_slot_last_executions() -> Dict[str, Any]:
    """Read the projection ('' shape on any read problem — disclosure only)."""
    try:
        data = json.loads(_last_execution_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def public_slot_executions(entries: Dict[str, Any]) -> Dict[str, Any]:
    """GET /api/review-pool shows review-card ``cost: {kind, usd}`` (§11.4), never ``cost_usd``.
    Keep the stored receipts and their money intact."""
    from ouroboros.review_execution_projection import public_slot_execution
    from ouroboros.review_session_usage import seat_operation_cost

    return {slot: {**{key: value for key, value in shown.items() if key not in ("cost_usd", "cost_kind")},
                   "cost": seat_operation_cost(shown)}
            if isinstance(shown, dict) and {"cost_usd", "cost_kind"} & shown.keys() else shown
            for slot, entry in (entries or {}).items() for shown in (public_slot_execution(entry),)}


__all__ = [
    # The pool.
    "ConfiguredReviewerSlot",
    "PoolSeat",
    "ROUTE_KIND_API",
    "ROUTE_KIND_SESSION",
    "catalog_review_row",
    "commit_triad_delivery",
    "composed_pool_seats",
    "composed_review_pool",
    "main_review_row",
    "public_slot_executions",
    "review_pool_rows",
    "review_pool_save_error",
    "review_pool_slots",
    "review_pool_state",
    "reviewer_slot_config_error",
    "row_at_effort_order",
    "row_effort",
    "row_plan_retrieves",
    "triad_delivery_slots",
    # «Выполняется как».
    "bind_reviewer_slot_record_id", "collected_slot_execution",
    "record_reviewer_slot_executions", "reviewer_slot_execution_rows",
    "reviewer_slot_last_executions",
]
