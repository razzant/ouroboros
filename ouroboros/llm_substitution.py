"""Which account the next request of a route should NOT ask for, and why.

Two facts share this leaf because they answer one question. A per-subject
refusal (auth, quota, an unusable credential) says the account that just failed
should not be preferred again, and is spent by the next matching dispatch. A
served-model mismatch says the account that just answered did so with the WRONG
MODEL, and every redo of that call names no account at all. Neither ranks
accounts: the engine remains the only chooser, and these facts only stop the
transport from asking it for the same account again.

## Refusing a round that ANOTHER model answered

A subscription account can answer a request for one model with a different
model: no error, nothing in its quota, and the same account keeps doing it for
tens of minutes while its siblings serve the requested model normally. The
ENGINE states that as a typed fact on its completed result and deprioritises
that account for a while; this leaf owns what the caller does with the fact.

The answer is never the round. It stays retained and acknowledged like any
other answer, because the horizon a round nearly ran under is evidence, but it
adopts no turn state, runs no tool call, and is replaced by a NEW operation
that names no account, so the engine's own ranking decides where every redo
lands. Some rounds are refused outright instead: a pin names ONE account, an
account that answers so twice has no sibling the engine could choose, and a
caller with no time or no send left cannot pay for another ask. A strict
single-send round spent its send on the mismatched answer. The check a round
binds to its sends judges a redo like any send. When no redo is left, the
typed `model_substituted` refusal reaches the caller, whose configured
fallback chain owns what happens next.

The budget is its own, never the no-start preparation loop's: a repair fixes a
request that was never sent, a redo buys a fresh generation. One call can need both.

## Asking again after a vendor refused one account's quota

The same question as a redo, for a refusal instead of an answer. The serving
engine (3.14.0) resolves ONE account per model operation before dispatch and
invokes it once, so a quota refusal before dispatch is the engine's own verdict
on its pool or a pin: it is never asked again, and only its ``poolCause`` says
that every compatible account is blocked. An HTTP-level vendor refusal is a
settled fact about the one account it names, refused before any response
stream began, so nothing was generated; the engine turns its reset evidence
into that account's cooldown. The SAME payload, naming no account, then lets
the engine choose again. An account it selects twice ends the rotation without
claiming the pool is spent, and so does every reason a redo is refused. A pin,
an unknown outcome and a stream-level refusal (generation may have begun) are
never asked again.

## One engine-granted retry on another account

A refusal before generation that the engine attributes to the account carries
the typed grant ``retryOnOtherAccount``. Only that grant lets this call send ONE
new operation correlated to the first (``retryOfOperationId``), every generation
input unchanged; the engine excludes the refusing account and decides from the
outcome whether to mark it. The call stops after that operation. When the typed
facts say no account can serve the model, the owner gets one notice per episode.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import datetime
import hashlib
import json
import logging
from typing import TYPE_CHECKING, Any, Callable, Iterator, Optional

from ouroboros.usage_accounting import PhysicalAttemptPreparationFailed, current_physical_attempt_context
# The typed field-refusal reader lives with the other provider-answer readers, outside the llm_* leaf graph.
from ouroboros.size_refusal import (  # noqa: F401 -- re-exported for the loop and its tests
    _STATUSLESS_FORMAT_CODE, UNREPAIRABLE_FIELD_CODES, request_parameter_refusal,
)

from ouroboros import config
from ouroboros.utils import append_jsonl, utc_now_iso

if TYPE_CHECKING:
    from ouroboros.context_window import WindowRecord

from ouroboros.failure_classification import (  # noqa: E402, F401
    _AVOID_PROFILES, avoid_profiles_scope, sync_round_avoid_profiles,
)
_FAILED_PROFILE = contextvars.ContextVar("claudexor_failed_profile", default=())
_PER_SUBJECT_REFUSALS = frozenset({
    "auth_required", "auth_refresh_failed", "credential_unusable", "provider_refused",
    "rate_limited", "subscription_window_exhausted",
})
_NON_PROVIDER_FAILURES = frozenset({
    "model_operation_cancelled", "model_operation_interrupted",
})


def _profile_key(target: dict, parameters: dict) -> tuple:
    return (parameters.get("cache_affinity"), target["source"], target["resolved_model"])

def failed_account_preference(target: dict, parameters: dict, *, consume: bool = False) -> str:
    failed = _FAILED_PROFILE.get()
    if len(failed) != 4 or failed[:3] != _profile_key(target, parameters):
        return ""
    if consume:
        _FAILED_PROFILE.set(())
    return failed[3]

def avoided_account_profiles(target: dict, parameters: dict, *, consume: bool = False) -> frozenset[str]:
    """Accounts no Auto send prefers: those that failed, and those that gave this round another model's answer."""
    key, scope = _profile_key(target, parameters), _AVOID_PROFILES.get()
    profiles = scope.get(key, frozenset()) if isinstance(scope, dict) else frozenset()
    legacy = failed_account_preference(target, parameters, consume=consume)
    other = _kept(parameters.get("model_turn_state"))[2].get(str(target.get("usage_model") or "")) or ()
    return profiles | {row["account"] for row in other} | ({legacy} if legacy else frozenset())

def clear_avoided_profiles(target: dict, parameters: dict) -> None:
    key, scope = _profile_key(target, parameters), _AVOID_PROFILES.get()
    if isinstance(scope, dict) and key in scope:
        _AVOID_PROFILES.set({k: v for k, v in scope.items() if k != key})
    failed_account_preference(target, parameters, consume=True)


_IDENTITY = ("source", "model", "credentialProfileId", "accountFingerprint")


def _identity(route: Any) -> dict:
    """The exact account a receipt-shaped route names, or ``{}``: a profile name without its fingerprint names none."""
    route = route if isinstance(route, dict) else {}
    return {key: str(route[key]) for key in _IDENTITY} if all(route.get(key) for key in _IDENTITY) else {}


def account_bounded_window(record, scope: str) -> Optional[WindowRecord]:
    """Trial-only window for a voluntary Max: both the configured frame and this account's fresh catalog limit."""
    from dataclasses import replace
    from ouroboros.capability_evidence import SOURCE_OWNER_ACK, SOURCE_PROVIDER_METADATA, SOURCE_USER_SETTING, _CONFIRMED_TTL_SEC
    from ouroboros.context_window import WindowLimit, _window_age

    proof = getattr(record, "account_window", None)
    if not proof or not scope or scope != record.route_fp:
        return None
    witnessed_scope, tokens, kind, stamp = proof
    if witnessed_scope != scope or tokens <= 0 or kind not in {"input", "total"} or _window_age(stamp) > _CONFIRMED_TTL_SEC:
        return None
    # Ordinary admission may have raised a declared limit after an acceptance. Max still honours the declaration.
    caps = [cap for cap in record.declared if cap.source in {SOURCE_OWNER_ACK, SOURCE_USER_SETTING}]
    narrower = {}
    for cap in (*caps, WindowLimit(tokens, kind, SOURCE_PROVIDER_METADATA, stamp)):
        current = narrower.get(cap.kind) or getattr(record, cap.kind)
        if current is None or cap.tokens < current.tokens:
            narrower[cap.kind] = cap
    return replace(record, **narrower) if narrower else record


def plan_account(plan: Any, target: dict, role: str, *, require_window_proof: bool = True) -> dict:
    """The account a plan of this route and role rests on, pinned or Auto: its exact account-bound record of the same
    source and model with a known, fresh window, on the same engine (a plan built for another engine's route, the owned
    one or a named remote one, names none of this engine's accounts). A pool bound, an unknown window, a claim without
    its account's own fresh record and a profile without its fingerprint qualify nothing (``{}``). Ordinary Auto's
    soft preference keeps its earlier confirmed-plan rule; it is not a recipient proof."""
    from ouroboros.provider_models import claudexor_engine

    route = _identity(getattr(plan, "model_route", None))
    if (not route or getattr(plan, "provider", "") != "claudexor"
            or claudexor_engine(str(getattr(plan, "model", "") or ""), use_local=False) != str(target.get("connection") or "")
            or str(getattr(plan, "model_role", "") or "") != str(role or "")
            or not getattr(plan, "window_witness_bound", False) or getattr(plan, "stale", True)
            or (route["source"], route["model"]) != (target["source"], target["resolved_model"])):
        return {}
    if not require_window_proof:
        return route if getattr(plan, "status", "") == "confirmed" else {}
    from ouroboros.capability_evidence import is_known, route_fingerprint

    scope = route_fingerprint(provider="claudexor", model=plan.model, base_url=getattr(plan, "route_base_url", ""),
                              options=dict(zip(("source_id", "credential_profile_id", "account_fingerprint"),
                                               (route[key] for key in _ACCOUNT))))
    return route if is_known(plan, require_fresh=True) and account_bounded_window(
        getattr(plan, "window_record", None), scope) is not None else {}


# The issuer stays in saved history. Neither the send copy nor its witness includes this host-only field.
CONTINUATION_ENGINE_KEY = "_host_engine"
_ACCOUNT = ("source", "credentialProfileId", "accountFingerprint")  # what the engine compares before a dispatch
# By source, the message continuation whose account the engine compares before any dispatch, refusing another
# (``invalid_continuation``): its contract at the build this host ships pinned (its docs/MODEL_CAPABILITY_ROUTING.md,
# ``codex.responses.v1``; ``harness-codex`` ``responses.ts`` ``replay``), known of that build alone
# (``binds_continuations``). A source without a form here, and a row of another form or of none, name no recipient.
# Maintenance: advancing ``claudexor_runtime_pin.json`` reads that contract again at the new build
# (``tests/test_max_return.py`` holds the build it was read at).
_BOUND_FORMS = {"codex": "codex.responses.v1"}
_SOUGHT = contextvars.ContextVar("claudexor_sought_continuation", default=None)


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:24]


def route_account(route: Any) -> str:
    """A digest of the account ``route`` names as the engine compares it (source, profile and fingerprint, each
    present), else ""."""
    named = [str((route if isinstance(route, dict) else {}).get(key) or "") for key in _ACCOUNT]
    return _digest(named) if all(named) else ""


def continuation_witness(message: Any, *, sought: str = "") -> str:
    """The opaque witness of one assistant row's native continuation as a send copy carries it (``llm_claudexor.
    _request`` drops only the host's own engine record from its route): ``"<account>:<row>"``, the account its route
    names (``route_account``) and a digest of the whole continuation, its form, model and payload too. "" where the row
    carries no continuation (the engine reads a null one as none) or names its account incompletely. Only this module
    reads its parts: given the witness ``sought``, the row of another account is not read whole ("")."""
    native = message.get("nativeContinuation") if isinstance(message, dict) and message.get("role") == "assistant" else None
    if not isinstance(native, dict):
        return ""
    route = native.get("route") if isinstance(native.get("route"), dict) else {}
    account = route_account(route)
    if not account or (sought and not sought.startswith(f"{account}:")):
        return ""
    row = _digest({**native, "route": {key: value for key, value in route.items() if key != CONTINUATION_ENGINE_KEY}})
    return f"{account}:{row}"


def answered_continuation(message: Any, route: Any) -> str:
    """``continuation_witness`` of an answer whose own continuation binds the next request to the operation that
    produced it (``route``): the form known bound for its source (``_BOUND_FORMS``: a source without one binds none,
    whatever form its row names or lacks), its route naming exactly that operation's account and model (all of
    ``_identity``). "" otherwise: a row of another model or account in my history is never the answering one."""
    identity = _identity(route)
    form = _BOUND_FORMS.get(identity.get("source", ""))
    native = message.get("nativeContinuation") if isinstance(message, dict) else None
    if (not form or not isinstance(native, dict) or _identity(native.get("route")) != identity
            or native.get("format") != form):
        return ""
    return continuation_witness(message)


def binds_continuations(engine: Any) -> bool:
    """Whether ``engine`` is the one whose contract ``_BOUND_FORMS`` states: the version and build proven now for the
    gateway a send opened (``claudexor_metadata.remembered_engine``: a normal handshake of its current descriptor
    generation, never a route's label, a remote's name or the properties a client kept) is the very build this host
    ships pinned (``claudexor_runtime_pin.json``). No engine declares since or until which version that contract holds,
    so another build, one unproven, and a pin not published or not readable prove nothing. No request is made."""
    from ouroboros.claudexor_runtime import ClaudexorRuntimeError, load_runtime_pin

    try:
        pin = load_runtime_pin()
    except ClaudexorRuntimeError:
        return False
    return pin is not None and engine == (pin.version, pin.build_sha)


@contextlib.contextmanager
def seeking_continuation(sought: Callable[[], str]) -> Iterator[None]:
    """Around one call that may carry a Max asked on an engine's answer (``loop_routes.first_contact_guard``):
    ``sought()`` names the row that answer left (``continuation_witness``), else "", as each send is prepared."""
    token = _SOUGHT.set(sought)
    try:
        yield
    finally:
        _SOUGHT.reset(token)


def sought_continuation(messages: Any) -> str:
    """The row that binds a send copy to the account of an answer (``llm_claudexor._accounted_request``), on Auto and for
    a pinned profile alike: the one its call seeks (``seeking_continuation``) where its final ``messages`` carry it, else
    "". The engine of the pinned build (``binds_continuations``, asked of the gateway that send opens) dispatches a
    request carrying that row only to its account; on another, the one Auto chose or the one a pinned profile is signed
    in to now, it refuses the request before any dispatch (``invalid_continuation``), as for any other row bound
    elsewhere. Only that account's rows are read whole, newest first; a send that seeks none reads nothing."""
    lookup = _SOUGHT.get()
    sought = lookup() if lookup is not None else ""
    return sought if sought and any(continuation_witness(message, sought=sought) == sought
                                    for message in reversed(messages or ())) else ""


def send_account(target: dict, messages: list, parameters: dict, *, plan: Any = None, work: Any = None,
                 consume: bool = False) -> tuple[dict, dict]:
    """``(account, identity)`` of the next send of ``target``: what the engine is asked for, and the exact account its
    evidence binds (``{}``: none). The send and every rebind ask this one question.

    A pin stays a pin. On Auto the order is the last answer of this model in ``messages`` (the conversation's
    account), else the account an Auto ``plan`` was built on (``plan_account``), else the account that answered the
    last Auto call of ``work`` on this route (``answered_on_auto``; ``work`` carries its plan too), else none; it is
    named as ``preferredProfileId``, a preference the engine may overrule, never a pin. The account that just failed is
    preferred by nothing (read here; ``consume`` spends it, which only a dispatch does), nor is any after a redo or re-ask
    in the same call (``_no_account_preference``); a correlated retry is built without this function and names no account.
    A preferred profile without a fingerprint stays advice; only a complete route is an identity.
    A role's pin belongs to its configured source on its engine (``model_role_option`` with the actual send model).
    """
    from ouroboros.compatible_profiles import check_active_forced_retry_after
    from ouroboros.llm_observability import answered_on_auto
    from ouroboros.llm_route_options import send_account_pin

    override = parameters.get("model_account_override")
    if override is not None and not isinstance(override, str): raise ValueError("model_account_override must be a profile name, empty Auto, or None")
    role, plan = parameters.get("model_role", ""), getattr(work, "context_fit_plan", plan)
    pin = send_account_pin(role, target.get("usage_model"), override)  # a network send: no label makes it local
    if not parameters.get("prospective"): check_active_forced_retry_after(role, str(target.get("usage_model") or ""), False, pin, account=override)
    avoided = avoided_account_profiles(target, parameters, consume=consume)
    answered = next((route for route in (((message.get("nativeContinuation") or {}).get("route") or {}) for message in reversed(messages) if isinstance(message, dict)) if route.get("source") == target["source"] and route.get("model") == target["resolved_model"]), None)
    if pin:
        held = answered if answered is not None else getattr(plan, "model_route", None)
        return {"mode": "pin", "profileId": pin}, (_identity(held) if (held or {}).get("credentialProfileId") == pin else {})
    route = {} if parameters.get("_no_account_preference") else (answered if answered is not None else {} if getattr(plan, "account_pin", "") else plan_account(plan, target, role, require_window_proof=False) or answered_on_auto(work, target, role))
    profile = str(route.get("credentialProfileId") or "")
    return ({"mode": "auto"}, {}) if not profile or profile in avoided else ({"mode": "auto", "preferredProfileId": profile}, _identity(route))


def says_nothing_about_the_account(error: Any) -> bool:
    """A typed context-length refusal with no account evidence: the next dispatch keeps the
    conversation's soft preference, so its shrunk retry stays where its prefix is cached (C2 S5,
    06.11.2026). Auth, quota, rate-limit, account and pool refusals and unknown outcomes keep the
    one-dispatch exclusion. A request that never reached the engine carries no account and is
    remembered by nobody; an engine verdict before dispatch (``model_account_unavailable``) is an
    account refusal, though it classifies as a transport wait."""
    from ouroboros.model_wait import model_wait_reason

    problem = getattr(error, "problem", None)
    context = problem.get("context") if isinstance(problem, dict) else None
    if (getattr(error, "code", "") in _PER_SUBJECT_REFUSALS or model_wait_reason(error)
            or (isinstance(context, dict) and context.get("poolCause"))):
        return False
    from ouroboros.loop_llm_call import classify_llm_exception

    return classify_llm_exception(error).kind == "context_overflow"


def remember_failed_profile(target: dict, parameters: dict, error: Any) -> None:
    if getattr(error, "stream_rejected", False) or says_nothing_about_the_account(error):
        return
    from ouroboros.failure_classification import should_avoid_failed_profile
    profile_id = should_avoid_failed_profile(
        target, parameters, error,
        non_provider_failures=_NON_PROVIDER_FAILURES, per_subject_refusals=_PER_SUBJECT_REFUSALS)
    if not profile_id:
        return
    expected = _profile_key(target, parameters)
    scope = _AVOID_PROFILES.get()
    if isinstance(scope, dict):
        _AVOID_PROFILES.set({**scope, expected: scope.get(expected, frozenset()) | {profile_id}})
    else:
        _FAILED_PROFILE.set((*expected, profile_id))


def same_route_refusal(accumulated_usage: dict, *, compare_output_limit: bool = False,
                       refused_key_cleared: bool = False) -> bool:
    """Did this round already get a refusal that a repeat of it cannot cure?"""
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY

    # An unsent fallback's size says nothing about the still-acting route's rejected request.
    walk = accumulated_usage.get(FALLBACK_PRESEND_SIZE_KEY) or {}
    displaced = walk.get("failure") or {}
    reached = walk.get("reached") or {}
    acting = accumulated_usage.get("_acting_route_failure") or {}
    return (str(accumulated_usage.get("_last_llm_error_kind") or "") == "model_substituted"
            or str(accumulated_usage.get("_last_llm_provider_code") or "") == "invalid_continuation"
            or (displaced.get("failure_code") == "bad_request" and acting.get("llm_call_id")
                and displaced.get("llm_call_id") == acting["llm_call_id"]
                and not (compare_output_limit and _comparable_output_limit(acting)))
            or (walk.get("trailing_skip") and reached.get("failure_code") == "content_filter"
                and acting.get("llm_call_id") and reached.get("llm_call_id") == acting["llm_call_id"])
            # A fallback failure leaves the acting route closed unless its stamped payer changed.
            or (bool(acting.get("resource_refusal")) and not (refused_key_cleared and acting.get("refused_key")))
            or capability_refused(accumulated_usage) or unsent_policy_refusal(accumulated_usage)
            or unrepairable_field_refused(accumulated_usage, compare_output_limit=compare_output_limit))


def stamp_parameter_refusal(failure: dict, code: str | None, limit: dict | None) -> None:
    """Keep one refusal on its own row, with a wire value only from that same physical attempt."""
    if code and failure.get("failure_code") in {"bad_request", "provider_body_error"}:
        failure["request_parameter_code"] = code
        if limit and limit["attempt_id"] == failure.get("physical_attempt_id"):
            failure["refused_output_limit"] = limit


def received_parameter_refusal(failure: dict) -> bool:
    from ouroboros.loop_transport import ended_provider_failure

    kind, stamped = failure.get("failure_code"), failure.get("request_parameter_code")
    code = stamped or (failure.get("provider_code") if kind == "bad_request" else None)
    status = failure.get("status_code")
    return (kind in {"bad_request", "provider_body_error"} and ended_provider_failure(failure)
            and not failure.get("provider_not_dispatched") and status in (None, 0, 400, 422)
            and isinstance(code, str) and (code in UNREPAIRABLE_FIELD_CODES
                 or (stamped == _STATUSLESS_FORMAT_CODE and status in (None, 0))))


def recap_parameter_failure(usage: dict) -> dict:
    """Snapshot the deciding field refusal before the next logical call clears the last-attempt slots."""
    failure = usage.get("_acting_route_failure", usage.get("_last_llm_failure")) or {}
    return failure if received_parameter_refusal(failure) else {}


def _comparable_output_limit(failure: dict) -> dict:
    limit = failure.get("refused_output_limit") or {}
    return limit if received_parameter_refusal(failure) and limit else {}


def unrepairable_field_refused(usage: dict, *, compare_output_limit: bool = False) -> bool:
    failure = recap_parameter_failure(usage)
    return bool(failure and not (compare_output_limit and _comparable_output_limit(failure)))


class UnrelievedOverflow(PhysicalAttemptPreparationFailed):
    """A late directive grew a final request the provider had already measured as too large."""


class UnrepairedRequestParameter(PhysicalAttemptPreparationFailed):
    """A recap did not demonstrate a repaired field on the rejecting route."""

    def __init__(self, failure: dict):
        super().__init__("The final candidate did not repair its route's rejected request field.")
        self.failure = failure


def recap_parameter_predicate(failure: dict, *, model: str, use_local: bool):
    """Re-use this rail's refusal after a pause; an explicitly changed model/local route has its own evidence.

    Only a positive different value in the final prepared request can repair the same route's output allowance.
    Changed wording or requested allowances that clamp to the same value prove nothing about that field.
    """
    if not failure or (failure.get("model"), bool(failure.get("use_local"))) != (model, use_local):
        return None
    limit = _comparable_output_limit(failure)
    if not limit:
        raise UnrepairedRequestParameter(failure)
    from ouroboros.request_wire_recovery import output_limit_evidence

    def admit(request):
        candidate = output_limit_evidence(limit["field"], request)
        if not candidate or candidate["binding"] != limit["binding"] or candidate["value"] == limit["value"]:
            raise UnrepairedRequestParameter(failure)
        return True

    return admit


def capability_refused(accumulated_usage: dict) -> bool:
    """The acting route's own current failure, not an earlier sticky code nor a failed configured
    fallback's (``_acting_route_failure``, left by a walk with no answer), is an engine capability refusal."""
    failure = accumulated_usage.get("_acting_route_failure") or accumulated_usage.get("_last_llm_failure") or {}
    return str(failure.get("provider_code") or "") == "model_capability_refused"


def unsent_policy_refusal(accumulated_usage: dict) -> bool:
    """The acting route's own current failure (read as ``capability_refused`` reads it) is a typed policy refusal that
    sent nothing (``credential_refusal.CredentialMissing``): a salvage send on that route is refused the same way."""
    failure = accumulated_usage.get("_acting_route_failure") or accumulated_usage.get("_last_llm_failure") or {}
    return failure.get("failure_code") == "provider_policy_refusal" and failure.get("provider_not_dispatched") is True


def stamp_substitutions(accumulated_usage: dict, error: Any) -> None:
    """Carry the discarded generations into the round's record for disclosure.

    A refusal names the horizon the round would have run under; an accepted
    answer whose redo recovered carries its own list on the usage row, which
    the disclosure owner reads there. Neither is the transport's business.
    """
    context = (getattr(error, "problem", {}) or {}).get("context") or {}
    if context.get("requested_model"):
        accumulated_usage["_model_substitutions"] = [{
            "requested": str(context.get("requested_model") or ""),
            "observed": str(context.get("observed_model") or ""),
            "account": str((getattr(error, "route", {}) or {}).get("credentialProfileId") or ""),
            "disposition": str(context.get("reason") or ""),
        }]


def round_substitutions(accumulated_usage: dict) -> list[dict]:
    """What the owner is told: the last call's own substitutions, then the last answer discarded for each model the
    round asked, whatever model or failure ended it. ``_model_substitutions`` itself speaks of the answering route."""
    asked = (accumulated_usage.get(REDONE_ROUND_KEY) or {}).get("asked") or {}
    return [*(accumulated_usage.get("_model_substitutions") or ()), *(rows[-1] for rows in asked.values() if rows)]


def substitution_fact(result: dict) -> dict | None:
    """The engine's typed fact that ANOTHER model answered this request.

    Only the engine compares model identity: the host never matches model
    strings of its own, so a dated snapshot, an alias or another transport
    cannot turn into a host-invented mismatch here.
    """
    fact = result.get("modelMismatch")
    if not isinstance(fact, dict):
        return None
    requested, observed = str(fact.get("requested") or ""), str(fact.get("observed") or "")
    return {"requested": requested, "observed": observed} if requested and observed else None


def _redo_allowed(payload: dict) -> str:
    """Empty when the same round may be asked again, else why it may not be.

    A pin names ONE account, so re-asking it is the same account and the same
    answer; the caller's configured model fallback owns that case.
    """
    from ouroboros.llm_attempt import physical_attempt_headroom

    if (payload.get("account") or {}).get("mode") == "pin":
        return "pinned_account"
    from ouroboros.model_wait import dispatch_deadline_remaining_sec

    remaining = dispatch_deadline_remaining_sec()
    if remaining is not None and remaining <= 0:
        # The round already spent its window. Another send would be paid for
        # out of time the caller no longer has.
        return "deadline_spent"
    headroom = physical_attempt_headroom()
    if headroom is not None and headroom < 1:
        # A bounded actor (a density probe, a packet review) owns those sends.
        # With none left, asking again would raise that rail's own budget error
        # instead of this refusal, and the caller would read the wrong cause.
        return "send_budget_spent"
    return ""


# In the loop's usage: its latest round another model answered, ``{"round": its ID, "asked": {model: its discarded answers}}``.
REDONE_ROUND_KEY = "_model_redone_round"


def _kept(slot: Any) -> tuple[dict | None, str, dict]:
    """``(memory, round, {model: its discarded answers})``: the round's own in the loop's usage, else, for a caller
    without a turn (``ModelTurnState``) or a round, what its one call keeps over its waits."""
    from ouroboros.model_wait import WAITED_CALL

    round_id = getattr(current_physical_attempt_context(), "round_id", "") if slot is not None else ""
    memory = getattr(slot, "usage", None) if round_id else WAITED_CALL.get()
    kept = (memory or {}).get(REDONE_ROUND_KEY) or {}
    return memory, round_id, kept["asked"] if kept and kept["round"] == round_id else {}


def choose_again(usage: dict, model: str, account: str) -> None:
    """The human named ``account`` for ``model`` on a card: only its own earlier answers no longer refuse it (``refuse_spent``).

    The round also keeps what was chosen — an account, or Auto (``""``) — not only that something was: a later call
    asking exactly that choice is asked once more (``refuse_spent``), and a choice of another account or of Auto leaves
    a pin refused. Where the round discarded no answer of this model there is no limit to lift, and nothing is kept."""
    kept = usage.get(REDONE_ROUND_KEY) or {}
    rows = (kept.get("asked") or {}).get(model) or ()
    for row in rows:
        row["chosen_again"] = row["account"] == account
    if rows:
        kept["chosen"] = {**(kept.get("chosen") or {}), model: account}
        usage[REDONE_ROUND_KEY] = kept


class SubstitutionBudget:
    """The redos of a round that ANOTHER model answered: a loop's round has one budget for each model it asks, a caller
    without a turn has one for each call, its waits included.

    A round can take several calls: its engine was silent or replaced, a quota was waited for, a Pause ended, or another
    model was tried in between. The discarded answers themselves are kept for the later ones, in the usage every saved
    state holds: they are the count, the accounts not to prefer again (``avoided_account_profiles``) and what the
    accepted answer discloses. The next round's first one replaces them.
    """

    def __init__(self, error: type, slot: Any = None, model: str = "") -> None:
        self.error, self.model = error, model
        self.memory, self.round_id, self.asked = _kept(slot)
        self.redos = config.get_model_substitution_redos()
        self.discarded = self.asked.get(model) or []
        self.chosen = self._chosen()
        self.refusal: Any = None  # of this call's own last discarded answer

    def _chosen(self) -> dict:
        """What this round's latest fresh choice named for each model (``choose_again``): an account, or Auto ("")."""
        kept = (self.memory or {}).get(REDONE_ROUND_KEY) or {}
        return dict(kept.get("chosen") or {}) if kept.get("round") == self.round_id else {}

    def _spend_choice(self) -> None:
        """The fresh choice bought this one request: spend it, so a later call of the round meets the limit again."""
        if self.memory is None:
            return
        kept = self.memory.get(REDONE_ROUND_KEY) or {}
        kept["chosen"] = {name: named for name, named in (kept.get("chosen") or {}).items() if name != self.model}
        self.memory[REDONE_ROUND_KEY] = kept

    def refuse_spent(self, role: str, account: dict) -> None:
        """The last answer this round may buy from this model is already discarded: nothing is sent. An account pinned
        since that gave none of them, or named again since on a card, is a new choice of the human's: it is asked once.
        A fresh choice for exactly this call's model and account — Auto (``""``) for an Auto send, an account for its
        pin — buys that one request and is spent; a choice that named another account, or Auto against a pin, holds
        nothing back. The forced rail's own last ask is a new request, never a redo of the answer another model gave,
        and the round's limit does not bind it."""
        from ouroboros.compatible_profiles import is_acting_forced_call

        if is_acting_forced_call():
            return
        pin = account.get("profileId") if account.get("mode") == "pin" else ""
        fresh = self.chosen.get(self.model)
        if fresh is not None and fresh == pin:
            self._spend_choice()
            return
        tried = [row for row in self.discarded if pin and row["account"] == pin and not row.get("chosen_again")]
        once = any(row["disposition"] == "pinned_account" for row in tried)
        if once or (len(self.discarded) > self.redos and (tried or not pin)):
            raise self._refusal((tried or self.discarded)[-1], "pinned_account" if once else "redos_exhausted",
                                model_role=role)

    def stands_over(self, unreached: bool) -> None:
        """A call no round remembers, whose redo then reached no engine (``unreached``), ends as the answer it discarded:
        its caller would ask again as a new call, with all the redos anew and no word of the answer already paid for."""
        if unreached and self.refusal is not None and not self.round_id:
            self.refusal.problem["context"]["reason"] = "engine_not_reached"
            raise self.refusal from None

    def disclose(self, answer: tuple[dict, dict]) -> tuple[dict, dict]:
        """Carry the discarded generations into the accepted answer's usage row.

        The owner learns which horizon this round nearly ran under even when the
        redo recovered silently; money and tokens stay the ledger's, per attempt.
        """
        message, usage = answer
        if self.discarded and isinstance(usage.get("claudexor"), dict):
            usage["claudexor"]["substituted"] = copy.deepcopy(self.discarded)
        return message, usage

    def admit(self, invocation: Any, result: dict) -> Exception | None:
        """The refusal this substituted generation is discarded with, once the round may be re-asked.

        None leaves an ordinary answer untouched; a round that may not be
        re-asked raises instead, so the other model's answer never becomes the
        caller's — whatever the reason the redo is unavailable.
        """
        from ouroboros.transport_custody import single_physical_send_active

        fact = substitution_fact(result)
        if fact is None:
            return None
        account = str((result.get("route") or {}).get("credentialProfileId")
                      or (invocation.payload.get("account") or {}).get("profileId") or "")  # a pin's own name
        again = account and any(row["account"] == account for row in self.discarded)
        reason = _redo_allowed(invocation.payload) or (
            "" if len(self.discarded) < self.redos and not again else "redos_exhausted")
        if not reason and single_physical_send_active():
            reason = "send_budget_spent"
        row = {**fact, "account": account, "disposition": reason or "redo"}
        self.discarded.append(row)
        if self.memory is not None:
            self.asked = {**self.asked, self.model: self.discarded}
            self.memory[REDONE_ROUND_KEY] = {"round": self.round_id, "asked": self.asked}
        row["result_custody"] = self._discard(invocation, row, result)
        self.refusal = self._refusal(
            fact, reason or "admitted_candidate", model_role=invocation.role,
            operation_id=invocation.operation_id, route=result.get("route") or {})
        if invocation.capture is not None:
            self.refusal.physical_attempt_capture = invocation.capture
        if reason:
            raise self.refusal
        return self.refusal

    def _discard(self, invocation: Any, row: dict, result: dict) -> dict:
        """Keep the paid generation reconstructible: retained and acknowledged exactly as an accepted answer is."""
        usage = result.get("usage") or {}
        # Say what custody it actually has: a durable row that hid a failed
        # retention or ACK would be a false receipt.
        custody = invocation.acknowledge() if invocation.response_ref else {"state": "absent"}
        recorded = append_jsonl(invocation.root / "logs" / "events.jsonl", {
            "ts": utc_now_iso(), "type": "model_served_mismatch", "task_id": invocation.task_id,
            "model_role": invocation.role, "operation_id": invocation.operation_id,
            "physical_attempt_id": invocation.invocation_id, "disposition": row["disposition"],
            "redo": len(self.discarded), "redos": self.redos, "requested": row["requested"], "observed": row["observed"],
            "route": copy.deepcopy(result.get("route") or {}),
            "discarded_usage": {key: usage.get(key) for key in
                                ("input_tokens", "output_tokens", "cached_input_tokens")},
            "result_custody": copy.deepcopy(custody),
        })
        return {**custody, **({} if recorded else {"event_recorded": False})}

    def _refusal(self, fact: dict, reason: str, **told: Any) -> Any:
        """The typed refusal a caller sees once no further redo is available."""
        return self.error({
            "code": "model_substituted",
            "message": (f"The route answered with {fact['observed']} instead of the requested "
                        f"{fact['requested']}; the answer was not accepted."),
            "context": {"requested_model": fact["requested"], "observed_model": fact["observed"],
                        "reason": reason, "redos": len(self.discarded) - 1},
        }, **told)


class AccountRotation:
    """One call's unpinned re-asks of the same payload after a vendor quota refusal.

    A re-ask follows only a newly refused account, so the engine's pool bounds
    it; the ceiling is defensive and, like every other stop, claims nothing
    about the accounts that were not tried.
    """

    CEILING = 8

    def __init__(self) -> None:
        self.refused: list[str] = []

    def refused_call(self, target: dict, parameters: dict, invocation: Any, error: Any) -> bool:
        """Record one refusal; True only when this call may ask the engine again.

        A refusal leaves its account unpreferred for the next matching dispatch;
        the answer of another account clears that.
        """
        from ouroboros.model_wait import model_wait_reason

        remember_failed_profile(target, parameters, error)
        if model_wait_reason(error) not in {"quota", "auth_quota"}:
            return False
        account = str((error.route or {}).get("credentialProfileId") or "")
        repeated = account in self.refused
        if account and not repeated:
            self.refused.append(account)
        state = getattr(getattr(error, "physical_attempt_capture", None), "state", None)
        stop = ("pinned_account" if (invocation.payload.get("account") or {}).get("mode") == "pin"
                else "pool_exhausted" if ((error.problem or {}).get("context") or {}).get("poolCause") in {"quota", "mixed"}
                else "refused_before_dispatch" if state == "released"
                else "outcome_not_settled" if state != "settled"
                else "generation_not_excluded" if not error.status_code
                else "account_unobserved" if not account
                else "engine_reselected_refused_account" if repeated
                else "rotation_ceiling" if len(self.refused) > self.CEILING
                else _redo_allowed(invocation.payload))
        append_jsonl(invocation.root / "logs" / "events.jsonl", {
            "ts": utc_now_iso(), "type": "model_account_rotation", "task_id": invocation.task_id,
            "model_role": invocation.role, "operation_id": invocation.operation_id, "account": account,
            "disposition": stop or "reask", "refused_accounts": list(self.refused)})
        error.account_rotation = {"refused_accounts": list(self.refused), "stop": stop or "admitted_candidate",
                                  "pool_exhausted": stop == "pool_exhausted"}
        return not stop

    @staticmethod
    def reask(parameters: dict, payload: dict) -> tuple[None, dict, dict]:
        """No preparation to rebind, and no account preference on any later request of this call."""
        return None, {**parameters, "_no_account_preference": True}, {**payload, "account": {"mode": "auto"}}

    def disclose(self, answer: tuple[dict, dict]) -> tuple[dict, dict]:
        """An answer that followed a rotation names the accounts that refused first."""
        message, usage = answer
        if self.refused and isinstance(usage.get("claudexor"), dict):
            usage["claudexor"]["account_rotation"] = {"refused_accounts": list(self.refused)}
        return message, usage


def capability_refusal_text(problem: dict) -> str:
    """Human diagnostics from typed fields only; provider prose is never policy."""
    context = problem.get("context") or {}
    model = context.get("requestedModel")
    accounts = context.get("accountsTried") or [context]
    reasons = [f"{row['credentialProfileId']}: {row['providerReason']}"
               for row in accounts if row.get("credentialProfileId") and row.get("providerReason")]
    if not model or not reasons:
        return ""
    # A retry grant's nextStep instructs the host, not the account owner.
    next_step = "" if context.get("retryOnOtherAccount") is True else str(context.get("nextStep") or "")
    return "\n".join([f"Could not serve {model}.", *reasons, next_step]).strip()


def _brief(text: Any, limit: int = 240) -> str:
    words = " ".join(str(text or "").split())
    return words if len(words) <= limit else words[: limit - 1].rstrip() + "\u2026"


def _moment(value: Any) -> str:
    """An engine timestamp in the server's zone, named as an offset."""
    try:
        at = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone()
    except ValueError:
        return ""
    minutes = int((at.utcoffset() or datetime.timedelta()).total_seconds() // 60)
    zone = "UTC" if not minutes else f"UTC{'+' if minutes > 0 else '-'}{abs(minutes) // 60}" + (
        f":{abs(minutes) % 60:02d}" if minutes % 60 else "")
    return f"{at:%Y-%m-%d %H:%M} ({zone})"


OWNER_STEP = "Check the requested model and the account plans, or choose another model."


def capability_notice(problem: dict) -> tuple[str, str] | None:
    """The owner's ``(delivery_id, text)`` when no account can serve the model, else None.

    Typed engine facts decide, never wording: a pinned ``model_capability_refused``,
    or an Auto refusal whose own account is among the live marks (``modelMarks``)
    with no other unmarked account left (``alternativeRemains`` false). A refusal
    on an unmarked account blames no account: it may belong to the request. The id
    is the episode, each mark's start (``since``): helpers of one burst and later
    repeats share it and the durable delivered registry sends it once while it
    retains the id, while another account, or a failure that returns after its mark
    cleared, is a new id. A step the engine addresses to the sender (``retryBlockedBy``)
    is replaced by the owner's.
    """
    context = problem.get("context") or {}
    model, mode = context.get("requestedModel"), context.get("accountMode")
    marks = [mark for mark in context.get("modelMarks") or []
             if isinstance(mark, dict) and mark.get("credentialProfileId")]
    pinned = mode == "pin" and problem.get("code") == "model_capability_refused"
    own = any(mark["credentialProfileId"] == context.get("credentialProfileId") for mark in marks)
    if not model or not (pinned or (mode == "auto" and context.get("alternativeRemains") is False and own)):
        return None
    if pinned:
        if not context.get("credentialProfileId"):
            return None
        marks = [{**context, "since": ""}]
    named = {str(mark["credentialProfileId"]) for mark in marks}
    others = [row for row in context.get("accountsTried") or []
              if isinstance(row, dict) and row.get("credentialProfileId") and str(row["credentialProfileId"]) not in named]
    episode = sorted([str(mark["credentialProfileId"]), str(mark.get("accountFingerprint") or ""),
                      str(mark.get("since") or "") or "pin"] for mark in marks)
    digest = hashlib.sha256(json.dumps([context.get("source"), model, episode]).encode("utf-8")).hexdigest()[:24]
    lines = [f"The pinned account {marks[0]['credentialProfileId']} cannot serve {model}." if pinned
             else f"No account can serve {model} right now."]
    for mark in marks:
        since = _moment(mark.get("since")) if mark.get("since") else ""
        lines.append(f"{mark['credentialProfileId']}: {_brief(mark.get('providerReason'))}"
                     + (f" Temporary mark since {since}." if since else ""))
    lines += [f"{row['credentialProfileId']}: {_brief(row.get('providerReason'))} It refused this request too."
              for row in others]
    step = OWNER_STEP if context.get("retryBlockedBy") else context.get("nextStep")
    if step:
        lines.append(_brief(step))
    return f"model-capability:{digest}", "\n".join(lines)


class CapabilityRetry:
    """One engine-granted differential operation, inside the existing send loop.

    The engine's grant counts whatever the refusal's code; the host adds only its own
    custody facts. The already-stamped clock goes again too, unlike in a redo, and no
    rotation, processing or native repair stacks on this operation.
    """

    def __init__(self) -> None:
        self.original = None
        self.attempts: list[str] = []

    def refused(self, invocation: Any, error: Any) -> dict | None:
        """The correlated payload when the engine granted the retry, else None.

        A refusal that ends the call is offered to the owner notice, which speaks
        only when the typed facts say no account can serve the model. An invalid
        correlation re-raises the original refusal, unannounced.
        """
        capture = getattr(error, "physical_attempt_capture", None)
        attempt_id = getattr(capture, "attempt_id", "")
        if attempt_id:
            self.attempts.append(attempt_id)
        if self.original is not None and error.code == "model_retry_invalid":
            self.original.ledger_attempt_ids = list(dict.fromkeys(self.attempts))
            raise self.original from None
        context = (getattr(error, "problem", None) or {}).get("context") or {}
        payload = invocation.payload
        if (self.original is None and context.get("retryOnOtherAccount") is True
                and context.get("generationStarted") is False and error.code != "model_outcome_unknown"
                and getattr(capture, "state", None) in {"settled", "released"}
                and not payload.get("retryOfOperationId")
                and (payload.get("account") or {}).get("mode") == "auto"
                and invocation.operation_id and context.get("operationId") == invocation.operation_id
                and not _redo_allowed(payload)):
            self.original = error
            return {**copy.deepcopy(payload), "account": {"mode": "auto"},
                    "retryOfOperationId": invocation.operation_id}
        self.announce(invocation, error)
        return None

    @staticmethod
    def announce(invocation: Any, error: Any) -> None:
        announce_capability_refusal(error, drive_root=invocation.root)

    def ends_chain(self, error: Any) -> bool:
        """After the correlated operation, or for a capability refusal, nothing re-asks."""
        return self.original is not None or error.code == "model_capability_refused"

    def disclose(self, answer: tuple[dict, dict]) -> tuple[dict, dict]:
        message, usage = answer
        if self.original is not None:
            usage["ledger_attempt_ids"] = list(dict.fromkeys(
                [*self.attempts, *usage.get("ledger_attempt_ids", [])]))
        return message, usage


def first_refusal_stands(first: Any, failure: Any, capability: CapabilityRetry) -> None:
    """A new ask that the round's own check refused ends as ``first``, the refusal that asked for it: a forced last answer
    may leave only as it was admitted, and without its account it is another request. Only that exact class: Stop, Pause
    and deadline subclasses stay their own control."""
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed

    if first is None or type(failure) is not PhysicalAttemptPreconditionFailed:
        return
    if first is capability.original:
        first.ledger_attempt_ids = list(dict.fromkeys(filter(None, [*capability.attempts, failure.attempt_id])))
    raise first from None


def _enqueue_owner_route_notice(*, root: Any, delivery_id: str, text: str,
                                event_queue: Any = None, notice_fields: dict | None = None,
                                label: str = "", about: str = "") -> None:
    """Single durable-outbox producer for ``model_capability_notice`` (engine and API connection episodes). ``about``:
    the work that waits on it. Its card says the same whole, so a page that shows that card keeps the line inside it
    (``web/modules/chat_row_placement.js``); every other reader has Main's ordinary System line."""
    from supervisor.schedule_notes import owner_chat_id
    from supervisor.terminal_delivery import enqueue_terminal_delivery_outcome

    body = text + (f"\nFirst seen in {label}." if label else "")
    payload = {
        "type": "send_message", "chat_id": owner_chat_id(root), "task_id": "",
        "text": body, "role": "system",
        "system_type": "model_capability_notice", "delivery_id": delivery_id,
    }
    if notice_fields:
        payload["progress_meta"] = {**notice_fields, **({"about_work_task_id": about} if about else {})}
    enqueue_terminal_delivery_outcome(root, payload, event_queue=event_queue)


def _work_label(root: Any, task_id: str, task: Any, **options: str) -> str:
    """The name of the work a notice speaks of. The notice outranks it: a name that cannot be read is left out."""
    try:
        from ouroboros.projects_registry import task_presentation_snapshot

        return task_presentation_snapshot(root, task_id, task=task, **options).get("target_label") or ""
    except Exception:
        return ""


def announce_capability_refusal(error: Exception, *, drive_root: Any) -> None:
    """One owner notice per account/model episode when no account can serve a model.

    An account-service fact, not a helper's answer and not a timer: the engine's
    typed facts decide (``capability_notice``), its episode is the delivery id, and
    the unchanged durable outbox sends one row however many helpers hit it; a
    successful differential call never enters here. The task that first saw it is
    named, not part of the id. A bare library caller gets the same diagnostics on
    its error and no chat side effect.
    """
    from ouroboros.model_wait import current_model_wait

    owner = current_model_wait()
    if owner is None or owner.closed:
        return
    notice = capability_notice(getattr(error, "problem", None) or {})
    if notice is None:
        return
    delivery_id, text = notice
    root = owner.canonical_root or drive_root
    label = _work_label(root, owner.task_id, owner.task)
    try:
        _enqueue_owner_route_notice(root=root, delivery_id=delivery_id, text=text,
                                    event_queue=owner.event_queue, label=label)
    except Exception:
        logging.getLogger(__name__).warning("Capability refusal notice could not be queued", exc_info=True)


def announce_api_connection_refusal(
    drive_root: Any,
    *,
    model: str,
    failure: dict[str, Any] | None = None,
    event_queue: Any = None,
    task_id: str = "",
    task: Any = None,
    waits: bool = False,
) -> bool:
    """Emit one episode-deduplicated Main System notice when an API connection refused and work could not continue:
    its key, its money or the connection itself (``route_health.names_the_key``), never one refused request.
    ``waits``: the work holds on that refusal, and its own card says so where it is shown.

    Funnels through ``_enqueue_owner_route_notice`` (keeping ``model_capability_notice`` as the single producer)
    and ``host_notice.phrase``, placing ``connection_display`` and a bounded 1-line provider reason in the
    top-level phrase so Telegram Bot Chat and headless CLI show why the key failed, while raw details stay behind
    ``details``. Returns True if queued.
    """
    from ouroboros import host_notice, route_health
    from ouroboros.provider_connections import PROVIDER_KINDS, connection_id
    from ouroboros.provider_models import parse_model_route

    fail = dict(failure or {})
    if not drive_root or not model or fail.get("use_local") is True:
        return False
    parsed = parse_model_route(str(model or ""), use_local=False)
    if not parsed.valid or parsed.kind not in PROVIDER_KINDS:
        return False
    cid = connection_id(parsed.kind, parsed.connection)
    # Key waits supply their dispatch revision ('' when unknown); legacy callers still read current health.
    bound = fail.get("connection_revision")
    eligible, ep = route_health.failure_health(drive_root, parsed, fail)
    if not eligible:
        return False
    status, code, words, upstream, from_episode = route_health.refusal_notice_facts(fail, ep)
    err_kind = str(fail.get("failure_code") or "").strip()
    if not from_episode and not route_health.is_connection_refusal_episode(
        status_code=status if isinstance(status, int) else None,
        error_kind=err_kind,
        code=code,
        provider_code=code,
        words=words,
        is_in_flight_budget=(code.lower() == "openrouter_in_flight_budget"),
    ):
        return False
    # A cited episode is judged by its own code; a refusal of this send also by the cause its row typed.
    typed, kind = (code, "") if from_episode else (code or str(fail.get("resource_refusal") or ""), err_kind)
    if not route_health.names_the_key(status, typed, kind, words):
        return False  # one refused request: its own work's card says so, the connection answers others
    conn_disp = route_health.connection_display_for_id(parsed.kind, parsed.connection) or cid
    words = " ".join(words.split())  # whole, as ``extract_provider_words`` bounds them: a link cut short leads nowhere
    status_tag = f"HTTP {status}" if isinstance(status, int) else (
        {route_health.API_KEY_AUTH: "API key rejected", route_health.API_KEY_BILLING: "Provider declined billing"}.get(code)
        or code or err_kind or "refusal")
    reason = f"{status_tag}: {words}" if words else status_tag
    step = "contact_org_admin_key" if route_health.is_org_fixed_connection(cid) else "check_api_connection"
    observed_model = ep.get("model") if from_episode else model
    detail_parts = [f"connection={cid}"] + ([f"model={observed_model}"] if observed_model else [])
    if isinstance(status, int):
        detail_parts.append(f"status={status}")
    if code:
        detail_parts.append(f"code={code}")
    if ep and ep.get("failing_since"):
        detail_parts.append(f"since={ep['failing_since']}")
    if upstream:
        detail_parts.append(f"upstream={upstream}")
    if words:
        detail_parts.append(f"provider={words}")
    label = _work_label(drive_root, task_id, task, fallback="") if task_id else ""
    template = "{connection} refused this request ({reason})." if bound == "" else "{connection} is refusing requests ({reason})."
    if label:
        template += " First seen in {label}."
    phrase_vals = {"connection": conn_disp, "reason": reason, **({"label": label} if label else {})}
    text, notice_fields = host_notice.phrase(
        "api_connection_refusal",
        template,
        step=step,
        details="; ".join(detail_parts),
        **phrase_vals,
    )
    rev = (ep or {}).get("connection_revision") or (route_health.live_connection_revision_key(str(model)) if bound is None else bound) or "unknown"
    since = str((ep or {}).get("failing_since") or (fail.get("ts") or "")[:10])
    digest = hashlib.sha256(f"{cid}|{rev}|{since}".encode("utf-8")).hexdigest()[:20]
    delivery_id = f"api-connection:{digest}"
    try:
        _enqueue_owner_route_notice(
            root=drive_root, delivery_id=delivery_id, text=text,
            event_queue=event_queue, notice_fields=notice_fields, label="", about=str(task_id) if waits else "",
        )
        return True
    except Exception:
        logging.getLogger(__name__).warning("API connection refusal notice could not be queued", exc_info=True)
        return False
