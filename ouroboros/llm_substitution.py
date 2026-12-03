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
already admitted candidate is bound to exact bytes a redo would change, and a
caller with no time or no send left cannot pay for another ask. A strict
single-send round spent its send on the mismatched answer. When no redo is
left, the typed `model_substituted` refusal reaches the caller, whose
configured fallback chain owns what happens next.

The budget is its own counter, never the transport's no-start preparation
loop: a repair fixes a request that was never sent, while a redo spends a
fresh generation on an answer that already arrived.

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

import contextvars
import copy
import datetime
import hashlib
import json
from typing import Any

from ouroboros.usage_accounting import PhysicalAttemptPreparationFailed

from ouroboros import config
from ouroboros.utils import append_jsonl, utc_now_iso

_FAILED_PROFILE = contextvars.ContextVar("claudexor_failed_profile", default=())
_PER_SUBJECT_REFUSALS = frozenset({
    "auth_required", "auth_refresh_failed", "credential_unusable", "provider_refused",
    "rate_limited", "subscription_window_exhausted",
})
_NON_PROVIDER_FAILURES = frozenset({
    "model_operation_cancelled", "model_operation_interrupted",
})


def failed_account_preference(target: dict, parameters: dict) -> str:
    """The account this route must not prefer right now, if one is remembered."""
    failed = _FAILED_PROFILE.get()
    key = (parameters.get("cache_affinity"), target["source"], target["resolved_model"])
    return failed[3] if len(failed) == 4 and failed[:3] == key else ""


def take_failed_account_preference(target: dict, parameters: dict) -> str:
    """Read that account and spend the fact: it names ONE next dispatch."""
    profile = failed_account_preference(target, parameters)
    if profile:
        _FAILED_PROFILE.set(())
    return profile


_IDENTITY = ("source", "model", "credentialProfileId", "accountFingerprint")


def _identity(route: Any) -> dict:
    """The exact account a receipt-shaped route names, or ``{}``: a profile name without its fingerprint names none."""
    route = route if isinstance(route, dict) else {}
    return {key: str(route[key]) for key in _IDENTITY} if all(route.get(key) for key in _IDENTITY) else {}


def plan_account(plan: Any, target: dict, role: str) -> dict:
    """The account an Auto plan of this route and role rests on: its exact account-bound record of the same source
    and model with a known, fresh window, on the same engine (a plan built for another engine's route, the owned one
    or a named remote one, names none of this engine's accounts). A pool bound, an unknown window and a profile
    without its fingerprint qualify nothing (``{}``)."""
    from ouroboros.provider_models import claudexor_engine

    route = _identity(getattr(plan, "model_route", None))
    if (not route or getattr(plan, "provider", "") != "claudexor" or getattr(plan, "account_pin", "")
            or claudexor_engine(str(getattr(plan, "model", "") or "")) != str(target.get("connection") or "")
            or str(getattr(plan, "model_role", "") or "") != str(role or "")
            or not getattr(plan, "window_witness_bound", False) or getattr(plan, "stale", True)
            or getattr(plan, "status", "") != "confirmed"
            or (route["source"], route["model"]) != (target["source"], target["resolved_model"])):
        return {}
    return route


def send_account(target: dict, messages: list, parameters: dict, *, plan: Any = None,
                 consume: bool = False) -> tuple[dict, dict]:
    """``(account, identity)`` of the next send of ``target``: what the engine is asked for, and the exact account its
    evidence binds (``{}``: none). The send and every rebind ask this one question.

    A pin stays a pin. On Auto the order is the last answer of this model in ``messages`` (the conversation's
    account), else the account ``plan`` was built on (``plan_account``), else none; it is named as
    ``preferredProfileId``, a preference the engine may overrule, never a pin. The account that just failed is
    preferred by nothing (read here; ``consume`` spends it, which only a dispatch does), nor after a redo or re-ask
    (``_no_account_preference``); a correlated retry is built without this function and names no account.
    A preferred profile without a fingerprint stays advice; only a complete route is an identity.
    A role's pin is read for the route sent (``model_role_option`` with ``model``): a pin is its engine's own.
    """
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option

    override = parameters.get("model_account_override")
    if override is not None and not isinstance(override, str):
        raise ValueError("model_account_override must be a profile name, empty Auto, or None")
    role = parameters.get("model_role", "")
    pin = override.strip() if override is not None else model_role_option(MODEL_ACCOUNTS_KEY, role,
                                                                           model=target.get("usage_model"))
    failed = (take_failed_account_preference if consume else failed_account_preference)(target, parameters)
    answered = next((route for route in (((message.get("nativeContinuation") or {}).get("route") or {})
                                         for message in reversed(messages) if isinstance(message, dict))
                     if route.get("source") == target["source"] and route.get("model") == target["resolved_model"]), None)
    if pin:
        held = answered if answered is not None else getattr(plan, "model_route", None)
        return {"mode": "pin", "profileId": pin}, (_identity(held) if (held or {}).get("credentialProfileId") == pin else {})
    route = {} if parameters.get("_no_account_preference") else (
        answered if answered is not None else plan_account(plan, target, role))
    profile = str(route.get("credentialProfileId") or "")
    if not profile or profile == failed:
        return {"mode": "auto"}, {}
    return {"mode": "auto", "preferredProfileId": profile}, _identity(route)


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
    if getattr(error, "stream_rejected", False):
        return  # Local message normalization says nothing about account readiness.
    if says_nothing_about_the_account(error):
        return
    route = error.route or {}
    key = (parameters.get("cache_affinity"), route.get("source"), route.get("model"))
    if (key == (parameters.get("cache_affinity"), target["source"], target["resolved_model"])
            and key[0] and route.get("credentialProfileId")
            and ((error.status_code == 0 and error.code not in _NON_PROVIDER_FAILURES)
                 or error.code in _PER_SUBJECT_REFUSALS)):
        _FAILED_PROFILE.set((*key, route["credentialProfileId"]))


def same_route_refusal(accumulated_usage: dict, *, compare_output_limit: bool = False) -> bool:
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
            or capability_refused(accumulated_usage) or unsent_policy_refusal(accumulated_usage)
            or unrepairable_field_refused(accumulated_usage, compare_output_limit=compare_output_limit))


# Invalid continuation has its own wire repair; a bare status code is not a parameter refusal.
UNREPAIRABLE_FIELD_CODES = frozenset({"unsupported_parameter", "unsupported_value", "invalid_parameter", "invalid_value"})
_STATUSLESS_FORMAT_CODE = "invalid_request_error"
_OUTPUT_FIELDS = ("max_completion_tokens", "max_tokens", "max_output_tokens")


def request_parameter_refusal(error: Any) -> tuple[str, str]:
    """Only typed evidence; absence of a named, comparable output field does not undo the rejection."""
    from ouroboros._usage_response import provider_failure_payload
    from ouroboros.llm_claudexor import ClaudexorModelError

    if isinstance(error, ClaudexorModelError):
        # The wrapper's established vendor type preserves its own classification; display-only fields grant nothing.
        code, param = error.type, (error.problem.get("context") or {}).get("parameter")
        if (code == _STATUSLESS_FORMAT_CODE and error.code == "provider_failed" and not error.status_code
                and not error.retryable and getattr(error, "provider_response_received", False) is True
                and getattr(getattr(error, "physical_attempt_capture", None), "state", None) == "settled"):
            return code, ""  # a received format refusal names no field that a wire repair may change
    else:
        body = provider_failure_payload(error) if isinstance(error, BaseException) else error
        node = body.get("error", body) if isinstance(body, dict) else {}
        node = node if isinstance(node, dict) else {}
        code = node.get("code") or getattr(error, "code", None)
        if isinstance(error, dict) and type(code) is int:
            code = node.get("type") if code in (400, 422) else None  # translated Responses terminal
        param = node.get("param") or getattr(error, "param", None)
    if not isinstance(code, str) or code not in UNREPAIRABLE_FIELD_CODES:
        return "", ""
    return code, param if code != "unsupported_parameter" and param in _OUTPUT_FIELDS else ""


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


def _acting_parameter_failure(usage: dict) -> dict:
    return (usage.get("_acting_route_failure", usage.get("_last_llm_failure")) or {})


def recap_parameter_failure(usage: dict) -> dict:
    """Snapshot the deciding field refusal before the next logical call clears the last-attempt slots."""
    failure = _acting_parameter_failure(usage)
    return failure if received_parameter_refusal(failure) else {}


def _comparable_output_limit(failure: dict) -> dict:
    limit = failure.get("refused_output_limit") or {}
    return limit if received_parameter_refusal(failure) and limit else {}


def unrepairable_field_refused(usage: dict, *, compare_output_limit: bool = False) -> bool:
    failure = recap_parameter_failure(usage)
    return bool(failure and not (compare_output_limit and _comparable_output_limit(failure)))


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


def _redo_allowed(payload: dict, *, identical: bool = False) -> str:
    """Empty when the same round may be asked again, else why it may not be.

    A pin names ONE account, so re-asking it is the same account and the same
    answer; the caller's configured model fallback owns that case. An admitted
    candidate is bound to exact bytes, and a redo sends no account preference,
    so re-asking would break that admission instead of honoring it. An
    ``identical`` resend keeps those bytes, and every physical send re-runs the
    bound predicate before dispatch, so the admission judges that send itself.
    """
    from ouroboros.llm_attempt import physical_attempt_headroom
    from ouroboros.usage_accounting import current_physical_attempt_predicate

    if (payload.get("account") or {}).get("mode") == "pin":
        return "pinned_account"
    if current_physical_attempt_predicate() is not None and not identical:
        return "admitted_candidate"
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


def _discard(invocation: Any, fact: dict, result: dict,
             disposition: str, redo: int, redos: int) -> dict:
    """Keep the paid generation reconstructible, then refuse it as this round's answer.

    The bytes stay retained and acknowledged exactly as an accepted answer's
    would be, because a discarded answer is still evidence of what the horizon
    was. What it does NOT do is become the round: no turn state is adopted from
    it, no tool call runs, and the caller builds the next request with no
    account preference, so the engine's selection is free to land elsewhere.
    """
    route = result.get("route") or {}
    usage = result.get("usage") or {}
    # A discarded answer is only evidence while its bytes are reachable. Say
    # what custody it actually has instead of assuming retention and the ACK
    # both worked; a durable row that hid a failed one would be a false receipt.
    custody = invocation.acknowledge() if invocation.response_ref else {"state": "absent"}
    recorded = append_jsonl(invocation.root / "logs" / "events.jsonl", {
        "ts": utc_now_iso(), "type": "model_served_mismatch", "task_id": invocation.task_id,
        "model_role": invocation.role, "operation_id": invocation.operation_id,
        "physical_attempt_id": invocation.invocation_id, "disposition": disposition,
        "redo": redo, "redos": redos, **fact, "route": copy.deepcopy(route),
        "discarded_usage": {key: usage.get(key) for key in
                            ("input_tokens", "output_tokens", "cached_input_tokens")},
        "result_custody": copy.deepcopy(custody),
    })
    return {**custody, **({} if recorded else {"event_recorded": False})}


class SubstitutionBudget:
    """One call's budget for re-asking a round that ANOTHER model answered.

    Its own counter, never the preparation loop's: a no-start repair fixes the
    request that was never sent, while this spends a fresh generation on an
    answer that already arrived. Both axes can occur in one call.
    """

    def __init__(self, error: type) -> None:
        self.error = error
        self.redos = config.get_model_substitution_redos()
        self.used = 0
        self.discarded: list[dict] = []

    def disclose(self, answer: tuple[dict, dict]) -> tuple[dict, dict]:
        """Carry the discarded generations into the accepted answer's usage row.

        The owner learns which horizon this round nearly ran under even when the
        redo recovered silently; money and tokens stay the ledger's, per attempt.
        """
        message, usage = answer
        if self.discarded and isinstance(usage.get("claudexor"), dict):
            usage["claudexor"]["substituted"] = copy.deepcopy(self.discarded)
        return message, usage

    def admit(self, invocation: Any, result: dict) -> bool:
        """True once this substituted generation is discarded and the round re-asked.

        False leaves an ordinary answer untouched; a round that may not be
        re-asked raises instead, so the other model's answer never becomes the
        caller's — whatever the reason the redo is unavailable.
        """
        from ouroboros.transport_custody import single_physical_send_active

        fact = substitution_fact(result)
        if fact is None:
            return False
        reason = _redo_allowed(invocation.payload) or (
            "" if self.used < self.redos else "redos_exhausted")
        if not reason and single_physical_send_active():
            reason = "send_budget_spent"
        self.used += 1
        account = str((result.get("route") or {}).get("credentialProfileId") or "")
        self.discarded.append({**fact, "account": account, "disposition": reason or "redo"})
        custody = _discard(invocation, fact, result, reason or "redo", self.used, self.redos)
        self.discarded[-1]["result_custody"] = custody
        if reason:
            raise _refusal(self, invocation, fact, result, reason, self.used - 1)
        return True


def _refusal(budget: "SubstitutionBudget", invocation: Any, fact: dict,
             result: dict, reason: str, redos: int) -> Exception:
    """The typed refusal a caller sees once no further redo is available."""
    error = budget.error({
        "code": "model_substituted",
        "message": (f"The route answered with {fact['observed']} instead of the requested "
                    f"{fact['requested']}; the answer was not accepted."),
        "context": {"requested_model": fact["requested"], "observed_model": fact["observed"],
                    "reason": reason, "redos": redos},
    }, model_role=invocation.role, operation_id=invocation.operation_id,
        route=result.get("route") or {})
    if invocation.capture is not None:
        error.physical_attempt_capture = invocation.capture
    return error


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

        A refusal that reaches the caller leaves its account unpreferred for the next
        matching dispatch; a re-ask names no account, so it remembers nothing.
        """
        from ouroboros.model_wait import model_wait_reason

        if model_wait_reason(error) not in {"quota", "auth_quota"}:
            remember_failed_profile(target, parameters, error)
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
        if stop:
            remember_failed_profile(target, parameters, error)
            error.account_rotation = {"refused_accounts": list(self.refused), "stop": stop,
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

    The engine grants it with ``retryOnOtherAccount=true`` for a refusal before
    generation that it attributes to the account, whatever the code; the host adds
    only its own custody facts. Unlike a substitution redo this preserves every
    generation input, including the already-stamped clock. The engine owns marks,
    bound history and the alternative; after the one correlated operation the chain
    stops, so no rotation, processing or native repair stacks on it.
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
                and not _redo_allowed(payload, identical=True)):
            self.original = error
            return {**copy.deepcopy(payload), "account": {"mode": "auto"},
                    "retryOfOperationId": invocation.operation_id}
        self.announce(invocation, error)
        return None

    def ends_chain(self, error: Any) -> bool:
        """After the correlated operation, or for a capability refusal, nothing re-asks."""
        return self.original is not None or error.code == "model_capability_refused"

    def unsent(self, failure: Any) -> None:
        """A correlated send the round's bound check refused (an exact admitted candidate
        is not this request) ends as the original refusal, like an invalid correlation.
        Only that exact class: Stop, Pause and deadline subclasses stay their own control."""
        from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed

        if self.original is not None and type(failure) is PhysicalAttemptPreconditionFailed:
            self.original.ledger_attempt_ids = list(dict.fromkeys(
                [*self.attempts, *([failure.attempt_id] if failure.attempt_id else [])]))
            raise self.original from None

    @staticmethod
    def announce(invocation: Any, error: Any) -> None:
        from ouroboros.model_wait import announce_capability_refusal

        announce_capability_refusal(error, drive_root=invocation.root)

    def disclose(self, answer: tuple[dict, dict]) -> tuple[dict, dict]:
        message, usage = answer
        if self.original is not None:
            usage["ledger_attempt_ids"] = list(dict.fromkeys(
                [*self.attempts, *usage.get("ledger_attempt_ids", [])]))
        return message, usage
