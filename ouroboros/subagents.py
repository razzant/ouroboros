"""Settles once, at a helper's start, its model, effort, rights and way of running, and records them beside what was
asked.

A parent declares the WORK: ``write_surface`` (what the child may DO) and the
Available-subagents row (WHO runs it, ``subagent_id``); it may also ask for the
child's reasoning ``effort``. Model, route and TOOL profile are consequences of
the row plus the owner's settings and what is live at the moment the child
starts. The CREDENTIAL profile is NOT derived here at all (see the
DelegationRoute pin and the rotation note below): it is Claudexor's choice, and
the applied one comes back on the engine receipt.

Effort follows ONE rule (``settings_scales.choose_effort``): a level encoded in the row's model name, else the
owner's pin (the row's ``effort``), else the parent's request clamped into the owner's effort range (Cyber Pro:
unclamped, and a request beats a pin), else the level its delegating work runs at (``supervisor_route.work_effort``,
a queued row's ``work_effort``; with none, this room's primary) clamped into its helper bounds. The decision is
taken at dispatch, recorded as ``{requested, applied, source}`` on the child
record (``SubagentDispatch.effort_fact``) and disclosed to the child, the parent
and the chat; for a session row it is the delegated LEAF's level, while the
nanny's own rounds inherit the parent's. A plan review order
(``plan_task.reviewer_effort``) is the same rule over the reviewer rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace as dataclass_replace
from datetime import datetime, timezone  # noqa: F401
from typing import Any, Dict, List, Mapping

from ouroboros.config import runtime_setting
from ouroboros.configured_subagents import SESSION_ACCESS_PROFILES
from ouroboros.config import (
    SETTINGS_DEFAULTS,
    get_heavy_model,
    get_light_model,
)
from ouroboros.cost_projection import with_cost_aliases
from ouroboros.model_slots import ResolvedModelTarget
from ouroboros.subagent_work_order import ORIGINAL_INPUTS_FACT

log = logging.getLogger(__name__)

# A lane names POWER and nothing else. `review` and `scope` were members until
# v6.87.7, where they named a TOPOLOGY — "fan out across the configured reviewer
# slots" — smuggled in through a strength parameter. Nothing in the product ever
# asked for them: every review surface (commit, plan, acceptance, skill) reads its
# seats from the review pool (reviewer_slot_config.review_pool_slots) and runs
# them on the review substrate, never through schedule_subagent. They are
# removed rather than kept as aliases (BIBLE P2: remove the class). Durable records
# that still carry the old values stay readable — build_subagent_envelope already
# coerces an unknown stored lane instead of raising.
SUBAGENT_MODEL_LANES: frozenset[str] = frozenset({
    "auto",
    "main",
    "heavy",
    "light",
})

# The lane STRENGTH ordering (weak -> strong), and the only definition of "weaker
# than what was asked for" there is. Every axis in `capability_delta` compares
# requested against effective through a rank like this one — effort already had
# `config.effort_rank`, the lane had nothing, so each caller that wanted to know
# whether a lane had been lowered re-derived an answer locally or (more often)
# did not ask. `auto` is deliberately absent: it is a REQUEST to inherit, not a
# strength, so it has no rank and can never be compared.
LANE_STRENGTH: tuple[str, ...] = ("light", "main", "heavy")

# The lane a child gets when there is NO lane on record: the root agent's, which is
# Main. One name for it, because it is the answer in three places at once — the
# inheritance source for a root's child, the unknown-stored-lane coercion, and the
# completion-side envelope fallback.
LANE_OF_RECORD: str = "main"


def lane_rank(lane: str) -> int:
    """Index of a lane in LANE_STRENGTH (−1 for `auto`/unknown). Ordering SSOT."""
    value = str(lane or "").strip().lower()
    return LANE_STRENGTH.index(value) if value in LANE_STRENGTH else -1


def lane_is_weaker(lane: str, than: str) -> bool:
    """Whether ``lane`` is a weaker strength than ``than`` — THE definition of a lane
    reduction, and the only one.

    ``than`` is always a lane the resolution actually STARTED FROM: the request when
    it named a lane, the inherited parent lane when it did not. Never `auto`, which
    has no rank — comparing against a request to inherit answers nothing, and the
    v6.87.26 default made `auto` the COMMON request, so a comparison against it was
    a disclosure that could not fire on its own headline path.
    """
    return lane_rank(lane) < lane_rank(than)


@dataclass(frozen=True)
class DelegatedRunShape:
    """The complete run shape a child's own authority entitles it to.

    The model may lower native access, never widen the captured task authority.
    Every other field follows from the ONE question ``delegated_run_shape`` asks.
    It is derived here rather than at each consumer because the consumers are
    not one — the DISPATCHER health-checks the route before a token is spent and the
    NANNY builds the wire request — and a shape re-derived at each of them drifts:
    a change to the access profile that forgets the isolation, or to the isolation
    that forgets the delegated marker, is silent and unsafe in exactly one branch.
    """

    access: str
    mode: str
    isolation: str = ""
    delegated: bool = False
    # Technical rights without write authority (#1609): the run executes in a
    # private checking copy whose results are evidence, never a candidate patch.
    investigation: bool = False


def delegated_run_shape(acting: bool, access: str = "workspace_write", mode: str | None = None) -> DelegatedRunShape:
    """The run shape a child's captured technical access entitles it to.

    TECHNICAL access alone decides the shape. A ``workspace_write``/``full`` run
    executes ``live`` in a private host copy; ``acting`` decides only what that
    copy is FOR: an acting child's captured changes await explicit integration,
    while a non-acting one (research, an external reviewer) is an evidence-only
    ``investigation`` whose copy is never applied and creates no apply duty.
    The selected immutable session supplies its captured access; old snapshots
    keep workspace_write. This changes the harness's OS powers, not the task's
    assignment or write target. In place is also the ONE shape where Claudexor
    would otherwise hand the harness the operator's real ``$HOME`` — which holds
    the daemon control token — so ``delegated`` travels with it, inseparably.

    An explicitly READ-ONLY run has nothing to write back, so it runs in
    Claudexor's default envelope, which is scoped already and needs no marker:
    one transport with one derived difference, not a second pipeline.
    """
    if mode not in (None, "ask", "plan", "agent"):
        raise ValueError("mode must be ask, plan or agent")
    if access != "readonly" and access not in SESSION_ACCESS_PROFILES:
        raise ValueError("Delegated session access must be readonly, workspace_write or full")
    if access == "readonly" or mode in ("ask", "plan"):
        return DelegatedRunShape(access="readonly", mode=mode or "ask")
    return DelegatedRunShape(access=access, mode="agent", isolation="live", delegated=True,
                             investigation=not acting)


def delegated_execution_workspace_root(
    gateway: Any, shape: DelegatedRunShape, root: str,
) -> str:
    """Return the live-workspace field only when the engine's strict schema accepts it."""
    from ouroboros.config import CLAUDEXOR_DELEGATED_WORKSPACE_ROOT_MIN_VERSION
    from ouroboros.gateways.claudexor import engine_at_least

    version = str(getattr(gateway, "engine_version", "") or "")
    supported = engine_at_least(version, CLAUDEXOR_DELEGATED_WORKSPACE_ROOT_MIN_VERSION)
    return str(root) if supported and shape.delegated and shape.isolation == "live" else ""


@dataclass(frozen=True)
class DelegationRoute:
    """An OPAQUE Claudexor route plus optional model/effort.

    ``route_id`` is passed through to Claudexor verbatim as the primary harness.
    Ouroboros never interprets it — no ``if codex/claude/cursor`` anywhere (AGENTS.md).

    ``profile_id`` is the OPTIONAL manual credential pin: empty means the
    daemon's own rotation policy picks the account (D28 — the default); a
    value rides the run request verbatim as ``credentialProfileId``. Two
    authors: reviewer-slot rows (Q2-в) and the Delegation account pin
    (``OUROBOROS_SUBAGENT_PROFILE``, unified-accounts sprint D-U5). A pin is
    STRICT (D-U6): an exhausted pinned window is a typed refusal, never a
    silent rotation onto a sibling account.
    """

    route_id: str
    model: str = ""
    effort: str = ""
    profile_id: str = ""
    engine: str = ""  # the remote engine connection the run starts on (``remote_engines``); "" = owned
    workspace: str = ""  # a declared remote workspace there (``remote_workspace``); "" = a staged copy

    def resolved_target(self) -> ResolvedModelTarget:
        """The ABI-4 typed target this route pins.

        ``provider_route`` carries the OPAQUE harness route id — the delegated
        transport lane, never interpreted here (AGENTS.md); ``credential_ref``
        is the optional strict account pin (D-U6). The ``""``/``0`` sentinels
        mean "the engine's own default", exactly as on the wire, where the run
        request re-serializes these fields as strings (transport boundary).
        """
        return ResolvedModelTarget(
            model_id=self.model,
            provider_route=self.route_id,
            credential_ref=self.profile_id,
            effort=self.effort,
            context_window=0,
        )


def parse_subagent_harness(value: Any) -> DelegationRoute | None:
    """Parse ``harness[=model][:effort]`` — Claudexor's own reviewer-panel spelling.

    Two spellings mean "no delegated route", and the difference is OWNER intent,
    not runtime behaviour: empty is "never decided" (Settings may still offer the
    connected-subscription default), ``off`` is "the owner turned delegation off"
    and Settings leaves it off. Reserved token in Ouroboros's own setting
    vocabulary, not a harness name — no harness is ever branched on here.
    """
    raw = str(value or "").strip()
    if not raw or raw.lower() == "off":
        return None
    if "=" in raw:
        route_id, _, tail = raw.partition("=")
        model, _, effort = tail.partition(":")
    else:
        # `harness:effort` is legal grammar — the model bracket is optional, the
        # effort one is not tied to it. Splitting on `=` first made the WHOLE
        # string the route id, which then failed at dispatch as an unknown route.
        route_id, _, effort = raw.partition(":")
        model = ""
    route_id = route_id.strip()
    if not route_id:
        return None
    return DelegationRoute(route_id=route_id, model=model.strip(), effort=effort.strip())


def get_subagent_harness() -> DelegationRoute | None:
    """Read the NARROW ``OUROBOROS_SUBAGENT_HARNESS`` setting.

    This is the ONLY reader. The key is deliberately absent from
    ``provider_models.MODEL_SETTING_KEYS``: a session-only route is not an API model
    identity, and letting it into that sweep would poison credential planning,
    pricing, and bench provenance.
    """
    raw = str(
        runtime_setting("OUROBOROS_SUBAGENT_HARNESS", "")
        or SETTINGS_DEFAULTS.get("OUROBOROS_SUBAGENT_HARNESS", "")
    ).strip()
    route = parse_subagent_harness(raw)
    if route is None and raw and raw.lower() != "off":
        # A non-empty value that parses to nothing ("=opus") is a typo, not a
        # decision; silently equal to "never configured" it would leave no trace.
        # Say so where the operator looks.
        log.warning(
            "OUROBOROS_SUBAGENT_HARNESS is set but unparseable (%r) — "
            "the review session fallback is OFF until it reads harness[=model][:effort]", raw,
        )
    if route is None:
        return None
    # The OPTIONAL account pin (D-U5), a SIBLING key rather than a fourth
    # grammar position: the route grammar stays Claudexor's own reviewer-panel
    # spelling, and this is the ONLY reader of the pin key. Empty = the
    # engine's quota-aware rotation pool (D28).
    profile = str(
        runtime_setting("OUROBOROS_SUBAGENT_PROFILE", "")
        or SETTINGS_DEFAULTS.get("OUROBOROS_SUBAGENT_PROFILE", "")
    ).strip()
    if profile:
        route = dataclass_replace(route, profile_id=profile)
    return route


# ---------------------------------------------------------------------------
# «Last delegated run» projection — the Subagents section's receipt line.
#
# The same disclosure pattern as reviewer_slot_last_execution.json (D22): what
# the last delegated subagent run REALLY ran as, written at the delegate settle
# seam, served through the gateway, rendered as ONE muted line. Disclosure
# only — nothing routes off it, and absence is shown as absence.
# ---------------------------------------------------------------------------

from ouroboros.subagent_history import (  # noqa: F401
    LAST_DELEGATION_FILENAME, record_last_delegation, subagent_last_delegation,
)


@dataclass(frozen=True)
class SubagentExecutorResolution:
    """Outcome of the execution rule table (TZ 3.5)."""

    requested: str
    executor: str  # native | harness | blocked
    route: DelegationRoute | None = None
    reason: str = ""
    reset_at: str = ""

    @property
    def blocked(self) -> bool:
        return self.executor == "blocked"


def resolve_subagent_executor(
    requested: Any,
    *,
    route: DelegationRoute | None = None,
    unavailable_reason: str = "",
    reset_at: str = "",
) -> SubagentExecutorResolution:
    """The execution rule table. Pure — health facts are inputs, never probed here.

    The executor is WHO RUNS THE CHILD: the substrate its cognition burns (metered
    API tokens vs. an already-paid session hosted by Claudexor), never a harness name.

    | requested | state                    | behaviour                                  |
    |-----------|--------------------------|--------------------------------------------|
    | harness   | healthy                  | nanny on the harness                       |
    | harness   | unavailable or exhausted | typed blocker — never silently spend API $ |
    | native    | any                      | native child                               |

    ``harness`` is a pin, not a preference: an exhausted route blocks WITH its reset
    time, so the caller can weigh waiting. An ambiguous ``auto`` is no longer a
    request (owner D23: it never host-routes); a row-less child runs natively.
    """
    executor = str(requested or "").strip().lower()
    if executor not in ("harness", "native"):
        raise ValueError("executor must be one of: harness, native")
    if executor == "native":
        return SubagentExecutorResolution(executor, "native", None, "requested_native")
    if route is None:
        return SubagentExecutorResolution(executor, "blocked", None, "harness_not_configured")
    if reset_at:
        # EVERY profile of the route is spent (the readiness predicate only reports a
        # reset when none has room left).
        return SubagentExecutorResolution(
            executor, "blocked", route, "subscription_window_exhausted", reset_at)
    if unavailable_reason:
        return SubagentExecutorResolution(executor, "blocked", route, unavailable_reason)
    return SubagentExecutorResolution(executor, "harness", route, "harness_ready")


@dataclass(frozen=True)
class SubagentLaneResolution:
    requested_lane: str
    effective_lane: str
    model: str
    use_local_model: bool = False
    # `slot_index`/`slot_count`/`downgrade_note` were removed in v6.87.28. The first
    # two carried a lane fan-out that no lane has had since v6.87.7 (a lane names
    # strength, and strength is one model), and the third had been the empty string
    # at every call site since the depth cap was deleted. A degenerate seam is still
    # a seam readers must reason about.
    # The concrete lane the resolution STARTED FROM — the request when it named a
    # lane, the inherited parent lane when it said `auto`. Without it the only
    # baseline available was the literal request, so an INHERITED heavy that landed
    # on Main compared `main` against `auto` and reported no reduction at all: the
    # v6.87.26 default was the one case its own invariant could not see.
    resolved_from: str = ""
    # WHERE `resolved_from` came from: "requested" (the request named a lane),
    # "inherited" (the request said `auto` and the parent's lane answered), or
    # "configured_subagent" (a configured catalog row decided the model). Older
    # durable deltas may still read "policy" (the retired light-lane nanny default).
    # `effective_lane` may still land elsewhere (an unconfigured slot resolves to
    # Main); the provenance names the DECISION source, never the slot outcome.
    provenance: str = ""

    @property
    def reduced(self) -> bool:
        """Whether this lane landed below the lane it resolved from."""
        return lane_is_weaker(self.effective_lane, self.resolved_from)


def intended_lane(requested_lane: Any, parent_lane: Any = "") -> str:
    """The concrete lane a request MEANS: itself, or the parent's when it says `auto`.

    Pure INTENT — no environment, no live availability, no record. It is the half of
    the lane question that is answerable the moment the request is made, and it is
    named here because two places need it and neither may own it: the resolution
    (which measures the effective lane against it) and the ADMISSION gate for a
    `require_lane` delegation constraint, which runs before the child is dispatched
    and so cannot ask what lane the child ended up on. An admission gate that
    re-derived "auto means the parent's" on its own would be the second copy this
    module keeps deleting.

    Tolerant of stored garbage on both sides: a durable lane outlives the schema
    that wrote it, and neither a stale parent lane nor a stale request may make a
    child unschedulable.
    """
    try:
        requested = normalize_subagent_model_lane(requested_lane)
    except ValueError:
        requested = "auto"
    try:
        inherited = normalize_subagent_model_lane(parent_lane or LANE_OF_RECORD)
    except ValueError:
        inherited = LANE_OF_RECORD
    if inherited == "auto":
        # A stored `auto` is "no lane on record" wearing the request's clothes. Left
        # as-is it reaches `_lane_model` as an unknown lane and the child silently
        # drops to Light — the one value that is not a strength must not become one.
        inherited = LANE_OF_RECORD
    return inherited if requested == "auto" else requested


def normalize_subagent_model_lane(value: Any) -> str:
    lane = str(value or "auto").strip().lower()
    if lane not in SUBAGENT_MODEL_LANES:
        allowed = ", ".join(sorted(SUBAGENT_MODEL_LANES))
        raise ValueError(f"model_lane must be one of: {allowed}")
    return lane


def _slot_model(key: str) -> str:
    return str(runtime_setting(key, "") or SETTINGS_DEFAULTS.get(key, "") or "").strip()


_LANE_SLOT_KEYS = {
    "main": ("OUROBOROS_MODEL", "USE_LOCAL_MAIN"),
    "heavy": ("OUROBOROS_MODEL_HEAVY", "USE_LOCAL_HEAVY"),
    "light": ("OUROBOROS_MODEL_LIGHT", "USE_LOCAL_LIGHT"),
}


def lane_ran_on_main(lane: str, model: str) -> bool:
    """True when a Heavy/Light lane RESOLVED TO THE MAIN MODEL.

    ENV PRESENCE decides, not string equality: an absent/empty Heavy or Light slot
    is the inherit-from-Main case even when Main happens to equal that slot's
    shipped default, so substituting the default here would silently demand the
    lane's own local flag for a lane that is really running Main (v6.82: Light
    ships a real default, so "empty slot" alone no longer identifies the case).

    This predicate was buried inside ``_use_local_for_lane``, which is why the
    fact never reached anything else: the resolution kept reporting
    ``effective_lane="heavy"`` for a child that was really running Main.
    """
    if lane not in {"heavy", "light"}:
        return False
    env_slot = str(runtime_setting(_LANE_SLOT_KEYS[lane][0], "") or "").strip()
    return not env_slot or bool(model and model != env_slot)


def _use_local_for_lane(lane: str, model: str) -> bool:
    pair = _LANE_SLOT_KEYS.get(lane)
    if not pair:
        return False
    model_key, local_key = pair
    if lane_ran_on_main(lane, model):
        # Follows Main's local flag, so USE_LOCAL_MAIN governs the effective model
        # rather than being silently ignored.
        return _use_local_for_lane("main", model)
    slot_value = str(runtime_setting(model_key, "") or "").strip()
    if lane == "main":
        slot_value = slot_value or str(SETTINGS_DEFAULTS.get(model_key, "") or "").strip()
    return (
        bool(model)
        and model == slot_value
        and str(runtime_setting(local_key, "") or "").strip().lower() in {"1", "true", "yes", "on"}
    )


def _lane_model(lane: str) -> str:
    if lane == "heavy":
        return get_heavy_model()  # empty heavy slot -> main
    if lane == "light":
        return get_light_model()  # empty light slot -> main
    # `main` AND anything else. The fall-through used to be Light, so a lane that
    # slipped past normalization silently drew the CHEAPEST model — the opposite of
    # the default this module states everywhere else. An unknown lane is "no lane on
    # record", and that is LANE_OF_RECORD.
    return _slot_model("OUROBOROS_MODEL")


def resolve_subagent_lane(
    requested_lane: str,
    *,
    parent_lane: str = "",
) -> SubagentLaneResolution:
    """Resolve a subagent's effective lane + model.

    AUTHORITY AND POWER ARE ORTHOGONAL. What a child may DO comes from its
    ``task_constraint`` through ``tool_access.active_tool_profile``; how STRONG a
    child is comes from the lane the parent asked for, and from nothing else.

    Until v6.87.7 one line coupled them: ``auto`` resolved to ``heavy`` when the
    child was "mutating", where mutating meant ``write_surface OR may_mutate`` —
    and ``may_mutate`` per its own schema grants the right to spawn mutating
    DESCENDANTS. A read-only child therefore drew the expensive model because of
    a permission about its unborn grandchildren. That coupling arrived as a
    by-product of the CODE->HEAVY slot rename (952e210) and never had a stated
    rationale; it is deleted rather than re-tuned (BIBLE P2: remove the class).

    An omitted lane INHERITS THE PARENT'S effective lane. Until v6.87.26 it
    collapsed to ``light`` on the theory that silence means cheap work — but the
    parent that judges the work cheap can SAY ``light``, and silently demoting
    every unspecified child made the declaration invisible and the default wrong:
    a Heavy parent handing a child a piece of its own job got a Light child and no
    signal that it had happened. Inheritance makes the weak lane a stated
    decision instead of a hidden one, and a child that starts cheap and finds
    otherwise still raises its own power with ``switch_model`` (BIBLE P5). Depth
    does not rewrite the lane — recursion is bounded by the structural depth cap
    and by concurrency, which are the limits that actually bind — so depth is
    not an input here at all (the dead parameter was removed; the signature
    guard in test_resolver_takes_no_authority_argument watches for regrowth).

    ``parent_lane`` is the caller's OWN effective lane; empty means "no lane on
    record", which is the root agent, and the root runs Main.
    """
    requested = normalize_subagent_model_lane(requested_lane)
    if requested != "auto":
        resolved_from, provenance = requested, "requested"
    else:
        resolved_from, provenance = intended_lane(requested, parent_lane), "inherited"
    effective = resolved_from
    if effective == "light":
        from ouroboros.route_choice import following_route

        # The Light slot's one rule: an empty slot is Main's route unless its own box, checked under a
        # cloud Main, sends it to the local runtime. That box's lane is Light's own, never recorded as Main.
        model, use_local = following_route("light")
        on_main = lane_ran_on_main(effective, model) and use_local == _use_local_for_lane("main", model)
    else:
        model = _lane_model(effective)
        on_main = lane_ran_on_main(effective, model)
        use_local = _use_local_for_lane("main" if on_main else effective, model)
    if on_main:
        # Report the slot the model ACTUALLY came from. Asking for Heavy on an
        # install with no Heavy slot gets the Main model, and calling that
        # `effective_lane="heavy"` made the record claim a strength nobody
        # configured — the reduction `capability_delta` now announces.
        effective = "main"
    return SubagentLaneResolution(
        requested_lane=requested,
        effective_lane=effective,
        model=model,
        use_local_model=use_local,
        resolved_from=resolved_from,
        provenance=provenance,
    )


def derive_capability_reason(reduction_reasons: Any, substrate_disclosures: Any = ()) -> str:
    """THE one author of ``CapabilityDelta.reason``: every writer derives the
    string from the typed lists through this join, so string and lists cannot
    diverge (B4); old hand-concatenated durable records stay readable, and
    ``str()`` keeps the join total over stored garbage."""
    return "; ".join(str(r) for r in [*(reduction_reasons or ()), *(substrate_disclosures or ())])


@dataclass(frozen=True)
class CapabilityDelta:
    """What was ASKED for versus what was GIVEN, on every axis at once.

    A child could land below its request in several unrelated places — an inherited
    lane, a lane slot that is not configured, or an executor pin no route can honor —
    and not one of them announced itself. Those scheduling reductions were spread
    across the resolver, model getters and executor path, so "what was asked" and
    "what was given" were never compared in the same place. This record is that place, and
    ``resolve_subagent_dispatch`` is its only author.

    The effort axis names the scheduling-derived pre-wire value, not a physical
    provider result. Exact route/request adaptation happens later and is disclosed
    by ``usage.request_wire`` rather than authored into this scheduling record.
    """

    requested_lane: str = "auto"
    # What `requested_lane` MEANT: itself, or the parent's lane when it was `auto`.
    # The effective lane is measured against this, never against a bare `auto`.
    resolved_lane: str = "main"
    effective_lane: str = "main"
    # WHERE the resolved lane came from (see SubagentLaneResolution.provenance):
    # additive disclosure, never a reduction by itself.
    lane_provenance: str = ""
    derived_effort: str = ""
    effective_effort: str = ""
    requested_executor: str = "auto"
    effective_executor: str = "native"
    reason: str = ""
    reduced: bool = False
    # Typed axes behind `reason` (B4, 7A): dispatch vs completion-seam facts are
    # UNRELATED; `reason` derives from these additive lists.
    reduction_reasons: tuple = ()
    substrate_disclosures: tuple = ()
    # A field that was accepted once, is still on durable records, and is now
    # IGNORED — stated here rather than dropped, because a value that silently stops
    # meaning anything is the same class of defect as a reduction nobody announces.
    # Not a reduction: nothing was taken away, the field simply no longer exists.
    legacy_note: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "requested_lane": self.requested_lane,
            "resolved_lane": self.resolved_lane,
            "effective_lane": self.effective_lane,
            "lane_provenance": self.lane_provenance,
            "derived_effort": self.derived_effort,
            "effective_effort": self.effective_effort,
            "requested_executor": self.requested_executor,
            "effective_executor": self.effective_executor,
            "reason": self.reason,
            "reduced": bool(self.reduced),
            "reduction_reasons": [str(r) for r in self.reduction_reasons],
            "substrate_disclosures": [str(s) for s in self.substrate_disclosures],
            "legacy_note": self.legacy_note,
        }


def capability_delta_disclosures(delta: Mapping[str, Any]) -> List[str]:
    """The human phrases a delta discloses — THE renderer, reading the plain dict.

    Both surfaces that show a delta read it from a dict off a durable record, and
    they used to render it twice: the parent's notice built its phrases from the
    dataclass while the child's prompt block re-assembled its own from the event,
    which is how the child could be told `auto->main` (its parent asked for nothing)
    while the parent read `auto(inherited heavy)->main`. One body, two callers.
    """
    parts: List[str] = []
    if lane_is_weaker(str(delta.get("effective_lane") or ""), str(delta.get("resolved_lane") or "")):
        parts.append(f"model_lane {lane_delta_phrase(delta)}")
    # Keep rank-based rendering for older durable deltas. The current resolver writes
    # the same pre-wire derived/effective effort; physical adaptation is disclosed by
    # usage.request_wire instead of this scheduling record.
    from ouroboros.config import effort_rank

    derived = str(delta.get("derived_effort") or "")
    effective_effort = str(delta.get("effective_effort") or "")
    if derived and effort_rank(effective_effort) < effort_rank(derived):
        parts.append(f"effort {derived}->{effective_effort}")
    # `auto` is "no preference", so resolving it to a concrete route takes nothing
    # away — only an unhonored PIN belongs in the disclosure.
    requested_executor = str(delta.get("requested_executor") or "auto")
    effective_executor = str(delta.get("effective_executor") or "")
    if requested_executor != "auto" and effective_executor != requested_executor:
        parts.append(f"executor {requested_executor}->{effective_executor}")
    # Substrate facts (B4): SEPARATE entries after the slot axes, never spliced.
    parts.extend(
        str(fact) for fact in (delta.get("substrate_disclosures") or []) if str(fact))
    return parts


def lane_delta_phrase(delta: Mapping[str, Any]) -> str:
    """``asked->got`` for the lane, naming what an omitted request RESOLVED FROM.

    Takes the DICT because every surface that renders a delta reads it from a
    durable record, and a lane that reads `auto->main` in one of them tells the
    child its parent asked for nothing.
    """
    requested = str(delta.get("requested_lane") or "?")
    resolved = str(delta.get("resolved_lane") or "")
    effective = str(delta.get("effective_lane") or "?")
    if resolved and resolved != requested:
        return f"{requested}(inherited {resolved})->{effective}"
    return f"{requested}->{effective}"


# The durable keys a scheduling request may state. Everything the dispatch
# resolution derives is written under DIFFERENT keys, so "what was asked" can never
# be overwritten by "what was given" — the asymmetry `requested_model_lane` /
# `effective_model_lane` already had, extended to every axis.
SUBAGENT_INTENT_FIELDS: tuple[str, ...] = (
    "delegated_mode",
    "requested_model_lane",
    "parent_model_lane",
    # The parent's effort request (``schedule_subagent(effort=…)``; "" = none): dispatch
    # decides the level inside the owner's range and records the fact beside it.
    "requested_effort",
    # My human's verified words choosing Persistent reasoning for this child (``persistent_reasoning``).
    "persistent",
    # An ADMISSION fact carried as intent (F9): the lane an applicable
    # non-advisory `require_lane` delegation constraint verified this child
    # against at schedule time — the admission's durable evidence. No dispatch
    # policy remains that could land the child elsewhere.
    "required_model_lane",
    "requested_executor",
    # A writer's named placement (``schedule_subagent(workspace=...)``, owner 25.10 Q2-A); absent, the start decides.
    "workspace",
    # A session child's selected task documents for its first start (DELEGATED_ADMISSION §3a):
    # the relpaths, reuse/new, and the one new-import intent saved when the parent chose new.
    "attachment_paths",
    "attachment_import",
    "document_import_intent",
    # A read-only child's explicit ``input_files``, retained at schedule time (DELEGATED_ADMISSION §3b):
    # the receipt its first input names and its first session start verifies. [] records an explicit none.
    "prepared_input_files",
    ORIGINAL_INPUTS_FACT,
    # A parent's widening of its child's memory view by field (``schedule_subagent(memory_view=…)``); the child's start checks it.
    "memory_view",
    # The story level a default API child's parent sent when scheduling it (``memory_floor.story_floor_of``, owner,
    # 6 Dec 2026): places and ids only, read at the child's start (``memory_floor.inherited_pairs``).
    "story_floor",
    # The first actual session start defaults to saved ``knowledge_notes``; later new starts send
    # only explicitly selected notes. API children's first input lists addresses only.
    "knowledge_notes",
    # The parent's resolved resource intent is required to preserve folderless scratch versus an explicit folder
    # through schedule admission; it is an authority fact, not a dispatch-derived decision.
    "resource_intent",
)


def subagent_intent_fields(source: Mapping[str, Any]) -> Dict[str, Any]:
    """Carry declared intent through task projections without deciding or defaulting it.

    Producers own normalization; admission owns ``required_model_lane``. Missing
    fields remain missing, and dispatch writes its decisions under separate keys.
    """
    return {key: source[key] for key in SUBAGENT_INTENT_FIELDS if key in source}


# Fields a stored subagent record may still carry from a schema that no longer
# exists. They are IGNORED at dispatch and the reason is written onto the record;
# a load never fails over one (BIBLE P1: no silent loss, and no crash either).
LEGACY_SUBAGENT_FIELDS: Dict[str, str] = {
    "reasoning_effort": (
        "a stored reasoning_effort written before the dispatch record existed is not a "
        "request: the dispatch decides the effort inside the owner's range (a parent's "
        "request rides requested_effort) and writes the level it decided here"
    ),
}

# Everything the dispatch resolution writes onto the task record —
# ``SubagentDispatch.record_fields()``'s keys plus the envelope rebuilt from them.
# This is the merge set the worker reports back over the supervisor event channel
# (``task_dispatch_resolved``): the worker resolves on a process-local clone of the
# task, so the supervisor-owned RUNNING copy — the one persist_queue_snapshot
# serializes — must be told, or a restart loses the decision (XG-2R.1). The merge
# is key-scoped to exactly this set so a worker report can never overwrite
# scheduling intent or supervisor bookkeeping. Pinned against record_fields() by
# tests/test_model_slot_role_model.py.
SUBAGENT_RESOLUTION_FIELDS: tuple[str, ...] = (
    "effective_model_lane",
    "model",
    "use_local_model",
    "reasoning_effort",
    # The effort decision (``choose_effort``): the level applied, the parent's request and
    # who decided — the child's own level, or the delegated LEAF's for a session row.
    "effort_level",
    "effort_requested",
    "effort_source",
    "effective_executor",
    "executor_route",
    "tool_profile",
    "capability_delta",
    "subagent_envelope",
    "subagent_availability",
)


@dataclass(frozen=True)
class SubagentDispatch:
    """Everything a child's execution is decided by, resolved ONCE, at dispatch.

    Model, effort, route and profile are DERIVED — from the three declared axes,
    from the owner's settings, and from what is live at the moment the child starts.
    They are not separate decisions taken in separate places at separate times,
    which is what they had become: the lane and a dead availability boolean resolved
    inside the scheduling tool call, while WHO actually ran the child was decided in
    the worker, and both wrote a record. Two resolvers with two records cannot be
    kept in agreement; there is one of each.
    """

    lane: SubagentLaneResolution
    effort: str
    executor: str
    route: str
    profile: str
    delta: CapabilityDelta
    # The typed executor resolution this dispatch was decided by (p34's rule
    # table). Carried whole so the surfaces that speak about the executor — the
    # child's substrate note, the blocked-outcome terminal, the events record —
    # read the SAME facts (reason, reset_at, route) this resolution produced,
    # instead of re-deriving them from strings.
    executor_resolution: SubagentExecutorResolution | None = None
    legacy_ignored: Dict[str, str] = field(default_factory=dict)
    availability: Dict[str, Any] = field(default_factory=dict)
    # ``settings_scales.effort_fact``: {requested, applied, source}. For a session row the
    # LEAF's decision (the nanny's own loop runs ``effort``, the parent's level).
    effort_fact: Dict[str, str] = field(default_factory=dict)

    @property
    def blocked(self) -> bool:
        """Whether this child MUST NOT run: an explicit executor pin no route honors.

        One predicate, so no reader compares against the literal `"blocked"` and no
        surface can forget that this outcome is not a kind of `native`.
        """
        return self.executor == "blocked"

    def record_fields(self) -> Dict[str, Any]:
        """The durable projection of this resolution — ONE writer for the one record.

        Every surface that persists a dispatched child (the running task result, the
        task-metadata projection, the completion write, the envelope) reads these
        keys off the task, so an added axis is one edit here instead of a field-by-
        field mapping repeated in four modules that drift apart one release later.
        """
        fact = self.effort_fact or {"requested": "", "applied": self.effort, "source": "auto"}
        fields = {
            "effective_model_lane": self.lane.effective_lane,
            "model": self.lane.model,
            "use_local_model": self.lane.use_local_model,
            "reasoning_effort": self.effort,
            "effort_level": str(fact.get("applied") or ""),
            "effort_requested": str(fact.get("requested") or ""),
            "effort_source": str(fact.get("source") or ""),
            "effective_executor": self.executor,
            "executor_route": self.route,
            "tool_profile": self.profile,
            "capability_delta": self.delta.as_dict(),
        }
        if self.availability:
            fields["subagent_availability"] = dict(self.availability)
        return fields


def resolve_subagent_dispatch(
    task: Mapping[str, Any], *, task_type: str = "",
) -> SubagentDispatch:
    """THE resolution point: where power, effort, route, profile and executor meet.

    It runs at DISPATCH, from the child's durable record, because that is the last
    moment at which route availability is still current; a queued child can wait out
    a whole outage. Resolving at schedule time produced a record
    that claimed an answer about a moment that had already passed; resolving twice
    produced two records that disagreed about the same child.

    The record states INTENT only (``SUBAGENT_INTENT_FIELDS`` plus the task
    constraint); everything here is derived from it. A stored field from a retired
    schema is ignored and SAID SO rather than obeyed or dropped.
    """
    if isinstance(task.get("configured_subagent"), dict):
        from ouroboros.subagent_runtime import resolve_configured_actor_dispatch

        return resolve_configured_actor_dispatch(task, task_type=task_type)

    requested_lane = str(task.get("requested_model_lane") or task.get("model_lane") or "auto")
    try:
        requested_lane = normalize_subagent_model_lane(requested_lane)
    except ValueError:
        # Durable-data tolerance: the schema refused anything invalid when it was
        # asked for, so an unknown STORED lane is stale, not an argument error.
        requested_lane = "auto"
    # A row-less child (none is minted by the host today; the silence diagnostic was
    # retired 09.11.2026) has no configured route, so it runs natively and asks the daemon nothing: an
    # ambiguous `auto` never host-routes (owner D23), and the legacy subagent-harness
    # key is read only for migration. A stored `harness` pin has no route to honor and
    # blocks through the table, as a pin must.
    stored_executor = str(task.get("requested_executor") or "").strip().lower()
    requested_executor = stored_executor if stored_executor in ("harness", "native") else "auto"
    executor_resolution = resolve_subagent_executor(
        "harness" if requested_executor == "harness" else "native")
    executor = executor_resolution.executor
    lane = resolve_subagent_lane(
        requested_lane, parent_lane=str(task.get("parent_model_lane") or ""))
    from ouroboros.runtime_mode_policy import effort_range_binds
    from ouroboros.settings_scales import choose_effort, effort_fact

    # A row-less child: request or primary, clamped into this room's helper bounds.
    derived_effort, effort_source = choose_effort(
        task.get("requested_effort"), binds=effort_range_binds(task.get("metadata")))

    reasons: List[str] = []
    if lane.reduced:
        reasons.append(f"lane_slot_unavailable={lane.resolved_from}")
    if executor_resolution.blocked:
        reasons.append(executor_resolution.reason)

    # A record that carries its own capability_delta was ALREADY resolved once:
    # the stored reasoning_effort is the residue record_fields() wrote — which now
    # survives the queue snapshot and a crash-requeue — not a request from a
    # retired schema. A replay must not disclose a false "ignored" legacy note
    # about the resolver's own writing (XG-2R.1); a genuinely legacy record
    # pre-dates capability_delta and still gets the note.
    prior_resolution = bool(task.get("capability_delta")) and isinstance(task.get("capability_delta"), dict)
    legacy_ignored = {} if prior_resolution else {
        name: f"{name}={task.get(name)!r} ignored: {why}"
        for name, why in LEGACY_SUBAGENT_FIELDS.items()
        if str(task.get(name) or "").strip()
    }
    delta = CapabilityDelta(
        requested_lane=lane.requested_lane,
        resolved_lane=lane.resolved_from,
        effective_lane=lane.effective_lane,
        lane_provenance=lane.provenance,
        derived_effort=derived_effort,
        # Scheduling's pre-wire effort. Exact route/request adaptation, if needed,
        # is reported only after the physical call in usage.request_wire.
        effective_effort=derived_effort,
        requested_executor=requested_executor,
        effective_executor=executor,
        reduction_reasons=tuple(reasons),
        reason=derive_capability_reason(reasons),
        reduced=bool(reasons),
        legacy_note="; ".join(sorted(legacy_ignored.values())),
    )
    from ouroboros.tools.control_delegation import profile_from_task_constraint

    constraint = task.get("task_constraint") if isinstance(task.get("task_constraint"), dict) else {}
    return SubagentDispatch(
        lane=lane,
        # Pass the scheduling-derived effort unchanged. Each physical call owns any
        # exact route/request adaptation and reports it through usage.request_wire.
        effort=derived_effort,
        executor=executor,
        route="",
        profile=profile_from_task_constraint(constraint),
        delta=delta,
        executor_resolution=executor_resolution,
        legacy_ignored=legacy_ignored,
        effort_fact=effort_fact(task.get("requested_effort"), derived_effort, effort_source),
    )


def build_subagent_envelope(
    *,
    task_id: str,
    parent_task_id: str = "",
    root_task_id: str = "",
    task_group_id: str = "",
    depth: int = 0,
    role: str = "",
    requested_lane: str = "auto",
    effective_lane: str = "",
    model: str = "",
    reasoning_effort: str = "",
    executor: str = "",
    effective_executor: str = "",
    executor_route: str = "",
    tool_profile: str = "",
    capability_delta: Dict[str, Any] | None = None,
    status: str = "",
    usage: Dict[str, Any] | None = None,
    accounted_upper_bound_usd: float | None = None,
    execution_evidence: Dict[str, Any] | None = None,
    actual_substrate: str = "",
) -> Dict[str, Any]:
    # ABI-3 (fix-round-3): a STORED legacy usage snapshot may carry the
    # retired spelling — normalize BEFORE embedding, so the envelope's usage
    # plane rides the honest name only (deprecated-wins resolution kept).
    usage_data = with_cost_aliases(dict(usage or {}))
    cost_usd = accounted_upper_bound_usd
    if cost_usd is None:
        try:
            raw_cost = usage_data.get("cost")
            if raw_cost is None:
                # Read tolerance for a legacy usage snapshot's amount — the
                # stored spelling already resolved onto the honest name above.
                raw_cost = usage_data.get("accounted_upper_bound_usd")
            cost_usd = float(raw_cost) if raw_cost is not None else None
        except (TypeError, ValueError):
            cost_usd = None
    envelope = {
        "task_id": str(task_id or ""),
        "lineage": {
            "parent_task_id": str(parent_task_id or ""),
            "root_task_id": str(root_task_id or ""),
            "depth": int(depth or 0),
        },
        "task_group_id": str(task_group_id or ""),
        "role": str(role or ""),
        # Durable-data tolerance: this envelope is built for an ALREADY-RAN task from its
        # stored record, which may carry a legacy/unknown lane (e.g. a pre-v6.39 "code")
        # that the public schema now rejects. Coerce an unknown stored lane to a safe
        # default instead of raising (the public schedule_subagent schema stays strict —
        # this is NOT a "code"->"heavy" alias, just metadata robustness, symmetric with
        # the effective_lane guard that already existed). The unknown-lane default is
        # LANE_OF_RECORD, the same answer resolve_subagent_lane gives for "no lane on
        # record" — it was a hardcoded "light" here and another hardcoded "light" in the
        # completion-side caller, so the old default outlived itself in two copies.
        "requested_lane": normalize_subagent_model_lane(requested_lane if requested_lane in SUBAGENT_MODEL_LANES else "auto"),
        # EMPTY means NOT RESOLVED YET, and stays empty. A child between `requested`
        # and dispatch has an intent and no answer: the lane, the model and the
        # effort are derived when the child starts, from what is live then. The old
        # default said `light`, so a queued child's envelope named a lane, a slot and
        # a strength that no resolution had produced — a claim, not a record.
        "effective_lane": (
            normalize_subagent_model_lane(effective_lane if effective_lane in SUBAGENT_MODEL_LANES else LANE_OF_RECORD)
            if str(effective_lane or "").strip() else ""
        ),
        "model": str(model or ""),
        # DECIDED at dispatch (`resolve_subagent_dispatch`) inside the owner's range; the
        # parent's request rides `requested_effort`. Empty means the child has not been dispatched.
        "reasoning_effort": str(reasoning_effort or ""),
        "executor": str(executor or ""),
        # `executor` is the REQUEST (empty means "not requested"); this is who
        # actually ran the child. They were one field until v6.87.26, so a pin no
        # route could honor was reported back as if it had been honored — the
        # asymmetry `requested_model_lane`/`effective_model_lane` had avoided all
        # along, sitting one line above.
        "effective_executor": str(effective_executor or ""),
        # WHICH route ran it, and what the child could DO — the two remaining
        # derivations. A record naming `harness` without naming the route cannot be
        # audited, and the profile is the authority half of the same description.
        "executor_route": str(executor_route or ""),
        "tool_profile": str(tool_profile or ""),
        "capability_delta": dict(capability_delta or {}),
        "status": str(status or ""),
        "usage": usage_data,
        # ABI-3: the envelope's own amount rides the honest name — this
        # envelope reaches the public task-result payload (stored legacy
        # envelopes still resolve deprecated-wins at the projection boundary).
        "accounted_upper_bound_usd": round(float(cost_usd), 6) if cost_usd is not None else None,
    }
    if execution_evidence is not None:
        # ADDITIVE, completion-time only. `executor_route`/`effective_executor`
        # above are DISPATCH decisions and are never overwritten; this block is
        # the EVIDENCE those decisions are reconciled against — what the delegate
        # custody rows prove actually ran. Absent means "no evidence yet"
        # (pre-completion), never "ran natively".
        envelope["execution_evidence"] = dict(execution_evidence)
    if actual_substrate:
        # The FACT beside the plan (Q1A): harness_used / harness_attempted /
        # native_only, always beside the execution_evidence counts above.
        envelope["actual_substrate"] = str(actual_substrate)
        # C3 (additive): the counters are delegated-run FACTS; the metered/native
        # work interleaved beside them is not measurable from custody rows, so no
        # share, ratio, or dominance claim is derivable — said here so no reader
        # invents one from the enum.
        envelope["native_contribution"] = "unknown"
    return envelope


# The statuses at which execution evidence exists to reconcile: the child is over,
# so the custody rows are the complete story of its delegated runs. A RUNNING
# envelope carries no evidence — the neutral "dispatched" reading is the honest one.
_EVIDENCE_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled", "interrupted"})

# The substrate FACT vocabulary (owner decision Q1A, 2026-08-10 amendments):
# `effective_executor`/`executor_route` stay the dispatch PLAN, `actual_substrate`
# is what the durable custody rows PROVE ran. Derived from custody evidence ONLY —
# never from usage/rounds, where delegate_wait polling and real native thinking
# are indistinguishable, so any boundary would be a guess. The raw attested
# counts always ride beside the enum on every surface that carries it.
SUBSTRATE_HARNESS_USED = "harness_used"            # >=1 delegated run succeeded
SUBSTRATE_HARNESS_ATTEMPTED = "harness_attempted"  # >=1 started, none succeeded
SUBSTRATE_NATIVE_ONLY = "native_only"              # no delegated run ever started


def actual_substrate(evidence: Mapping[str, Any] | None) -> str:
    """Classify what ACTUALLY ran, from durable custody evidence alone (Q1A)."""
    evidence = evidence if isinstance(evidence, Mapping) else {}

    def _count(key: str) -> int:
        try:
            return int(evidence.get(key) or 0)
        except (TypeError, ValueError):
            return 0

    if _count("delegated_runs_succeeded"):
        return SUBSTRATE_HARNESS_USED
    if _count("delegated_runs_started"):
        return SUBSTRATE_HARNESS_ATTEMPTED
    return SUBSTRATE_NATIVE_ONLY


def effort_result_fields(task: Mapping[str, Any]) -> Dict[str, str]:
    """The dispatch's effort decision (``record_fields``) as the task carries it, for every
    task-result write — running, completion, exception: the parent's projections and the
    terminal chat frame read it from the result, not from the worker's memory."""
    return {key: task[key] for key in ("effort_level", "effort_requested", "effort_source")
            if isinstance(task.get(key), str)}


def substrate_result_fields(envelope: Mapping[str, Any]) -> Dict[str, Any]:
    """Top-level durable-result mirror of the substrate FACT plus its raw counts.

    The enum never travels without the attested counts it was derived from, so
    a consumer of the durable result sees the full fact, not a classification.
    """
    if not envelope.get("actual_substrate"):
        return {}
    ev = envelope.get("execution_evidence")
    ev = ev if isinstance(ev, Mapping) else {}
    return {
        "actual_substrate": str(envelope["actual_substrate"]),
        "delegated_runs_started": int(ev.get("delegated_runs_started") or 0),
        "delegated_runs_settled": int(ev.get("delegated_runs_settled") or 0),
        "delegated_runs_succeeded": int(ev.get("delegated_runs_succeeded") or 0),
        "delegated_runs_failed": int(ev.get("delegated_runs_failed") or 0),
        "delegated_runs_source_unresolved": int(
            ev.get("delegated_runs_source_unresolved") or 0
        ),
        # C3: delegated-run facts only — the native contribution is unknown and
        # no share is derivable (owner-approved replacement for harness_share).
        "native_contribution": "unknown",
    }


def _disclose_native_only_substrate(
    delta: Dict[str, Any], *, nudge_ignored: bool = False,
) -> Dict[str, Any]:
    """A harness dispatch that never started a delegated run is a REDUCED execution.

    Surfaced through the EXISTING capability_delta disclosure (owner decision:
    no new axis). Amends a COPY at the completion seam (the live task's dict
    stays untouched); facts land in ``substrate_disclosures`` and ``reason``
    re-derives (B4); a pre-lists legacy dict keeps its concatenated shape.
    ``nudge_ignored`` adds ``nanny_finalized_after_nudge_without_delegation``
    (3A): the nudge was really INJECTED (durable worker stamp, never the
    suppression-blind ctx flag) and the child COMPLETED with zero runs."""
    amended = dict(delta or {})
    facts = ["delegated_substrate_unused"]
    if nudge_ignored:
        facts.append("nanny_finalized_after_nudge_without_delegation")
    disclosures = [str(s) for s in (amended.get("substrate_disclosures") or [])]
    disclosures.extend(fact for fact in facts if fact not in disclosures)
    amended["substrate_disclosures"] = disclosures
    reduction = amended.get("reduction_reasons")
    if isinstance(reduction, list):
        amended["reason"] = derive_capability_reason(reduction, disclosures)
    else:
        # Legacy string-only record: preserve the historical concatenation idempotently.
        reason = str(amended.get("reason") or "")
        for fact in facts:
            if fact not in reason:
                reason = "; ".join(part for part in (reason, fact) if part)
        amended["reason"] = reason
    amended["reduced"] = True
    return amended


def _execution_evidence_for_task(task: Mapping[str, Any], status: str) -> Dict[str, Any] | None:
    """Evidence for the completion envelope, or None when there is nothing to say.

    Derived only for a child whose dispatch named a harness route — the native
    path has no delegation claim to reconcile — and only at a terminal status.
    Reads the same durable custody rows the delegate tools write, on the same
    canonical (budget) drive. Fail-soft: a completion must never break on a
    forensic read.
    """
    if str(status or "") not in _EVIDENCE_TERMINAL_STATUSES:
        return None
    if not str(task.get("executor_route") or "").strip():
        return None
    drive = str(task.get("budget_drive_root") or task.get("drive_root") or "").strip()
    if not drive:
        return None
    try:
        from ouroboros import delegate_custody as custody

        return custody.task_execution_evidence(drive, str(task.get("id") or ""))
    except Exception:
        log.debug("execution-evidence derivation failed", exc_info=True)
        return None


def envelope_from_task(
    task: Dict[str, Any],
    *,
    status: str,
    usage: Dict[str, Any] | None = None,
    accounted_upper_bound_usd: float | None = None,
) -> Dict[str, Any]:
    """Build a child's envelope from its durable task record — the ONE mapping.

    The scheduler builds the same envelope from live locals; this is its twin, and
    the two were separate field-by-field mappings living in different modules. They
    had already drifted: the completion side re-derived the effective-lane fallback
    as a hardcoded ``"light"``, so a record missing that field came back describing
    a lane the resolver would never produce. Keeping the record->envelope mapping
    beside the envelope schema means an added axis is one edit, not two.

    The derived half of the record is exactly ``SubagentDispatch.record_fields()``,
    so a child that has not been dispatched yet reports empty derivations rather
    than a substituted default.
    """
    usage = usage or {}
    evidence = _execution_evidence_for_task(task, status)
    # Unreadable custody log: zero counts are UNKNOWN (delegate_evidence.py).
    # Leave the substrate and reduction unclaimed; see ChatOutbound.execution_evidence.
    claimable = evidence is not None and not evidence.get("evidence_read_failed")
    substrate = actual_substrate(evidence) if claimable else ""
    capability_delta = task.get("capability_delta") if isinstance(task.get("capability_delta"), dict) else {}
    if substrate == SUBSTRATE_NATIVE_ONLY and str(task.get("effective_executor") or "") == "harness":
        # Q1A: a harness dispatch that ended native_only carries the amended
        # copy. B3: only COMPLETED + the durable stamp + ZERO durable attempts
        # (a nanny refused typed after TRYING delegate_start did not ignore
        # the nudge — this stays an obedience fact, never an accusation).
        capability_delta = _disclose_native_only_substrate(
            capability_delta,
            nudge_ignored=(str(status or "") == "completed"
                           and bool(evidence.get("nanny_nudge_recorded"))
                           and not evidence.get("delegate_start_attempted")),
        )
    return build_subagent_envelope(
        task_id=str(task.get("id") or ""),
        parent_task_id=str(task.get("parent_task_id") or ""),
        root_task_id=str(task.get("root_task_id") or ""),
        task_group_id=str(task.get("task_group_id") or ""),
        depth=int(task.get("depth") or 0),
        role=str(task.get("role") or ""),
        requested_lane=str(task.get("requested_model_lane") or task.get("model_lane") or "auto"),
        effective_lane=str(task.get("effective_model_lane") or ""),
        model=str(task.get("model") or ""),
        reasoning_effort=str(task.get("reasoning_effort") or ""),
        executor=str(task.get("requested_executor") or ""),
        effective_executor=str(task.get("effective_executor") or ""),
        executor_route=str(task.get("executor_route") or ""),
        tool_profile=str(task.get("tool_profile") or ""),
        capability_delta=capability_delta,
        status=status,
        usage={
            "prompt_tokens": int(usage.get("prompt_tokens") or 0),
            "completion_tokens": int(usage.get("completion_tokens") or 0),
            "rounds": int(usage.get("rounds") or 0),
        },
        accounted_upper_bound_usd=accounted_upper_bound_usd,
        execution_evidence=evidence,
        actual_substrate=substrate,
    )


# v7next F2 (D07): moved spans live in their owner leaves; re-exported here
# so this facade stays the single import surface for callers and tests.
from ouroboros.subagent_route_health import (  # noqa: E402, F401 -- intentional public re-exports
    _exhausted_window,
    family_admission,
    family_refusal_detail,
    route_health,
    route_refusal_detail,
)
