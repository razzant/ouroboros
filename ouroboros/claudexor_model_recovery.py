"""Project Claudexor model results and recover one operation by its original create identity.

Use retained receipts and proven local refusal before reading the recorded engine. Never create or resend.
Only an interrupted sender hands off a request to cancel its own unfinished operation.
``llm_claudexor`` owns the send and its live custody."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import time

import httpx

from ouroboros import config
from ouroboros._usage_open_sets import expired_model_call
from ouroboros._usage_response import ModelResponse, provider_cost_value, stamp_physical_timing
from ouroboros.claudexor_model_source import refused_by_size
from ouroboros.context_budget import CONTEXT_OVERFLOW_CODES
from ouroboros.credit_admission_evidence import (
    FIELD as CREDIT_ADMISSIONS, OPERATION as CREDIT_OPERATION, from_dispatch, host_refused_create, raw_fields,
)
from ouroboros.failure_classification import CLAUDEXOR_FAILURE_CAUSES, OVERLOAD_WIRE_CODES
from ouroboros.gateways.claudexor import (
    _READ_TIMEOUT_SEC, MODEL_OPERATION_LOOKUP_PATH, ClaudexorUnavailable,
    model_failure_evidence_supported, operation_query_supported,
)
from ouroboros.gateways.claudexor_images import image_result_data
from ouroboros.gateways.claudexor_metadata import routes_listed
from ouroboros.observability import persist_call
from ouroboros.utils import read_json_dict

log = logging.getLogger(__name__)
_CAPTURE_FLAGS = ("capture_failure_evidence", "capture_effort_evidence")
_LIMITS_FLAG = "include_model_limits"  # in a request's record only where its create asked for them
REVIEW_RECOVERY_SET = "raw_credit_review_recovery"
# The closed cause an engine refusal code proves, and the one a provider's code proves inside the engine's generic wrappers.
_ENGINE_CODE_CAUSES = {
    "processing_unavailable": "processing_unavailable", "response_rejected": "response_rejected",
    "rate_limited": "rate_limit", "subscription_window_exhausted": "quota", "invalid_request": "bad_request",
    "provider_content_refused": "content_refusal", "model_capability_refused": "capability",
    **dict.fromkeys(("auth_required", "auth_unavailable", "auth_refresh_failed"), "auth"),
}
_VENDOR_CODE_CAUSES = {
    **dict.fromkeys(OVERLOAD_WIRE_CODES, "overload"), **dict.fromkeys(CONTEXT_OVERFLOW_CODES, "context_overflow"),
    "server_error": "server_error", "rate_limit_exceeded": "rate_limit", "rate_limit_error": "rate_limit",
    "usage_limit_reached": "quota", "quota_exceeded": "quota", "insufficient_quota": "billing",
    "invalid_token": "auth", "cyber_policy": "content_refusal", "model_not_supported": "capability",
    **dict.fromkeys(("invalid_request", "invalid_request_error", "invalid_value", "invalid_encrypted_content",
                     "unsupported_parameter"), "bad_request"),
}


class ModelLookupMissing(ClaudexorUnavailable):
    """A miss from the exact noncreating endpoint, never from discovery or catalog."""


class ModelLookupUnsupported(ClaudexorUnavailable):
    """The serving catalog lists routes but no lookup for this create identity."""

    def __init__(self, generation):
        super().__init__("model_lookup_unsupported", "The engine declares no model-operation lookup that can find this request")
        self.generation = generation


class ModelOperationGone(ClaudexorUnavailable):
    """An exact operation GET ended the search; its retained selection still stands."""

    def __init__(self, error, evidence):
        super().__init__(error.code, str(error), status_code=error.status_code)
        self.credit_evidence = evidence


def connection_not_made(error: ClaudexorUnavailable) -> bool:
    """Positive evidence for this HTTP request alone. No conclusion about any earlier POST."""
    return error.code == "daemon_unreachable" and not error.status_code and isinstance(
        error.__cause__, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))


def read_operation(gateway, operation_id, *, timeout_sec, evidence=None):
    """Only a definitive miss on the operation itself ends observation. A generic 404 can be temporary."""
    try:
        return gateway.get_model_operation(operation_id, timeout_sec=timeout_sec)
    except ClaudexorUnavailable as exc:
        if exc.status_code == 410 or (exc.status_code == 404 and exc.code == "model_operation_not_found"):
            raise ModelOperationGone(exc, evidence) from exc
        raise


def owe_review_model_recovery(root, attempt_id: str) -> None:
    """Publish the exact raw review money row before freezing credit approval.

    Old review rows do not owe this read. A matching durable request, not this
    address, carries the original identity; neither one proves any dispatch.
    """
    from ouroboros.usage_accounting import current_usage_scope

    scope = current_usage_scope()
    if scope and scope.review_slot_id and scope.task_id and not scope.non_task_operation:
        from ouroboros import obligations

        obligations.add(root, REVIEW_RECOVERY_SET, attempt_id, {"task_id": scope.task_id})


def _lookup_generation(endpoint):
    from ouroboros.gateways.claudexor_metadata import endpoint_generation

    key = endpoint_generation(endpoint)
    return hashlib.sha256(repr(key).encode()).hexdigest() if key is not None else None


def owned_lookup_generation():
    """Read only the descriptor, without a handshake or operation catalog call."""
    from ouroboros.claudexor_daemon import attach_home, attached_endpoint, owned_config_dir
    from ouroboros.gateways.claudexor import discover_daemon_at

    try:
        home = attach_home()
        return _lookup_generation(attached_endpoint(home) if home is not None
                                  else discover_daemon_at(owned_config_dir()))
    except (OSError, ClaudexorUnavailable):
        return None


def operation_dispatch_facts(payload: dict, detail: dict, result: dict) -> dict:
    """What the engine's own operation record says of this send's account and start, beside the round's receipt: the
    profile the send preferred, the engine's ``routing.selectionReason``, and ``engine_until_dispatch_ms``, the time
    until dispatch started by the engine's record (``startedAt`` to ``dispatch.startedAt``; the dispatch mark precedes
    the vendor request's bytes, so it is no wire time); from the result, the ``model_limits`` it states
    (``stated_limits``). An absent field adds nothing."""
    from ouroboros.deadline_utils import parse_deadline_ts

    preferred = (payload.get("account") or {}).get("preferredProfileId")
    reason = (result.get("routing") or detail.get("routing") or {}).get("selectionReason")
    started, dispatched = (parse_deadline_ts(value) for value in (detail.get("startedAt"),
                                                                    (detail.get("dispatch") or {}).get("startedAt")))
    return {**({"preferred_profile": str(preferred)} if preferred else {}),
            **({"selection_reason": reason} if isinstance(reason, str) and reason else {}),
            **({"engine_until_dispatch_ms": round((dispatched - started).total_seconds() * 1000)}
               if started and dispatched and dispatched >= started else {}),
            **({"model_limits": limits} if (limits := stated_limits(result)) else {})}


def stated_limits(result: dict) -> dict | None:
    """A result's ``modelLimits``, whole: what the program that answered states of ``model`` on that login, in tokens;
    its own numbers, no provider measurement, null where it names none. ``firstInputTokens`` is the size this request
    became as a prompt; an engine that does not count it, or could not prove it, leaves it out, and no total stands in
    for it. A shape not known here in full, one more field included, states nothing."""
    limits, stated, counted = result.get("modelLimits"), {"model", "contextWindow", "maxOutputTokens"}, "firstInputTokens"
    if (not isinstance(limits, dict) or not stated <= set(limits) <= {*stated, counted}
            or not isinstance(limits["model"], str) or not limits["model"].strip()
            or any(type(value) is not int or value <= 0 for name, value in limits.items()
                   if name != "model" and (value is not None or name == counted))):
        return None
    return dict(limits)


def processing_failure(result: dict) -> bool:
    problem = result.get("problem")
    return isinstance(problem, dict) and problem.get("code") == "processing_unavailable"


def result_rejection(result: dict, operation_state: str | None) -> str | None:
    """One chat terminal test for delivery, density and the live or recovered receipt."""
    problem = result.get("problem") or {}
    if (result.get("outcome") == "failed" or operation_state == "cancelled"
            or not isinstance(problem, dict) or processing_failure(result) or refused_by_size(result)):
        return "operation"
    return None if isinstance(result.get("message"), dict) else "message"


def _refusal_cause(problem, context: dict) -> str | None:
    """A failed reply's closed cause: the engine's specific typed one, else what its codes prove, never its words."""
    failure = context.get("failure")
    typed = failure.get("cause") if isinstance(failure, dict) else None
    typed = typed if isinstance(typed, str) and typed in CLAUDEXOR_FAILURE_CAUSES else None
    if typed and typed != "unknown":
        return typed
    code = problem.get("code") if isinstance(problem, dict) else None
    code = code if isinstance(code, str) else ""
    vendor = context.get("vendorCode") if code in ("provider_failed", "invalid_request") else None
    named = _VENDOR_CODE_CAUSES.get(vendor.strip().lower()) if isinstance(vendor, str) else None
    return named or _ENGINE_CODE_CAUSES.get(code) or typed


def operation_receipt(result: dict, operation_state: str | None, *, dispatch_state=None, verified_images=None) -> dict:
    """Record the usable reply or the typed failure without changing the delivery path."""
    from ouroboros.llm_substitution import substitution_fact

    outcome = result.get("outcome")
    if operation_state == "cancelled" or dispatch_state == "unknown" or outcome not in ("completed", "incomplete", "failed"):
        return {"outcome": "unknown"}
    problem = result.get("problem")
    context = problem.get("context") if isinstance(problem, dict) else None
    context = context if isinstance(context, dict) else {}
    if outcome == "failed":
        cause = _refusal_cause(problem, context)
    elif processing_failure(result):
        cause = "processing_unavailable"
    elif verified_images is not None:
        rows, failures = verified_images
        if rows and not (failures or problem):  # same empty-problem convention as image delivery
            return {"outcome": "accepted"}
        cause = "response_rejected"
    elif substitution_fact(result):
        return {"outcome": "failed", "cause": "model_substituted"}
    elif refused_by_size(result):
        cause = "context_overflow"
    else:
        if result_rejection(result, operation_state) is None:
            message = result["message"]
            text = message.get("content")
            if message.get("tool_calls") or (isinstance(text, str) and text.strip()):
                return {"outcome": "accepted"}
        cause = "response_rejected"
    receipt = {"outcome": "failed"}
    if cause:
        receipt["cause"] = cause
    if type(status := context.get("httpStatus")) is int and 100 <= status <= 599:
        receipt["status"] = status
    return receipt


def observed_model_result(result: dict, attempt_id: str, operation_state: str | None, *, image=False, dispatch_state=None,
                          started_mono=None, received_mono=None) -> ModelResponse:
    images = image_result_data(result) if image else None
    observation = operation_receipt(result, operation_state, dispatch_state=dispatch_state, verified_images=images)
    response = ModelResponse(result, attempt_id, observation)
    if images is not None:
        response.verified_images = images
    if started_mono is not None:
        stamp_physical_timing(response, started_mono, ended_mono=received_mono)
    return response


def model_operation_usage(result: dict, effort: dict | None = None, *, request_kind: str = "chat") -> tuple[dict, float | None, bool]:
    """Normalize explicit model usage; never run the generic body-error/free branch."""
    from ouroboros.effort_evidence import model_effort_usage

    counters = result.get("usage") or {}
    cost_evidence = result.get("cost") or {}
    cash = provider_cost_value(cost_evidence.get("cashUsd"))
    knowledge = cost_evidence.get("knowledge")
    cost = cash if knowledge in {"exact", "estimated"} else None
    if knowledge == "estimated" and cost is None:
        cost = provider_cost_value(cost_evidence.get("estimatedUsd"))
    if request_kind == "image":
        # Image units are not text tokens; preserve evidence without invoking
        # the ledger's text tariff estimator when cash knowledge is unknown.
        return {"cost_basis": "image_generation", "cost_evidence": {
            "usage": copy.deepcopy(counters), "cost": copy.deepcopy(cost_evidence)}}, cost, cost is not None and knowledge == "exact"
    usage = {key: counters.get(native) for key, native in (
        ("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"),
        ("cached_tokens", "cached_input_tokens"), ("cache_write_tokens", "cache_write_tokens"),
        ("reasoning_tokens", "reasoning_tokens"))}
    usage.update(model_effort_usage(result, effort))
    if isinstance(result.get("processing"), dict):
        usage["processing"] = copy.deepcopy(result["processing"])
    if cost_evidence:
        usage["cost_evidence"] = copy.deepcopy(cost_evidence)
    # Only what the reply confirms: the asked lifetime stays among the request's options (``requested_options``).
    if (applied := (result.get("appliedOptions") or {}).get("promptCacheTtl")) in ("5m", "1h"):
        usage["prompt_cache_ttl"] = applied
    usage["total_tokens"] = (
        int(usage["prompt_tokens"] or 0) + int(usage["completion_tokens"] or 0)
        if all(usage[key] is not None for key in ("prompt_tokens", "completion_tokens")) else None
    )
    return usage, cost, cost is not None and knowledge == "exact"


def _takes_limits(operations: list, path: str) -> bool:
    return operation_query_supported(operations, method="POST", path=path, name="includeModelLimits", value="true")


def capture_flags(operations: list) -> dict[str, bool]:
    """Freeze the create's optional query identity before either create or lookup. The result's limits are asked for
    only where the lookup takes that choice too: one that cannot repeat it would not find this create."""
    limits = all(_takes_limits(operations, path) for path in ("/v2/model-operations", MODEL_OPERATION_LOOKUP_PATH))
    return {**dict(zip(_CAPTURE_FLAGS, (
        model_failure_evidence_supported(operations),
        operation_query_supported(operations, method="POST", path="/v2/model-operations",
                                  name="captureEffortEvidence", value="true"),
    ))), **({_LIMITS_FLAG: True} if limits else {})}


def operation_store(gateway):
    """Bind to the store, or to this descriptor alone for an engine predating storeId.
    A superseded descriptor supplies neither. Never save the endpoint or its token."""
    store = getattr(gateway, "store_identity", "")
    if store or getattr(gateway, "_store_identity", ""):
        return store or None  # a contradicted identity is not a legacy descriptor
    endpoint = getattr(gateway, "_endpoint", None)
    if not getattr(endpoint, "descriptor_path", ""):
        return ""  # an unversioned transport is reusable only in place
    generation = _lookup_generation(endpoint)
    return {"engine_generation": generation} if generation else None


def same_operation_store(gateway, store):
    actual = operation_store(gateway)
    return actual is not None and (store is None or store == actual)


def reopen_operation(call, owned, *, remaining, recovery: OperationRecovery) -> bool:
    """Rejoin the original store while recovering an operation."""
    binding = call.engine_binding().get("engine_ref")
    options = {"timeout_sec": recovery.renewal_window(remaining)}
    try:
        if binding:
            from ouroboros.remote_engines import SSH_ATTACH_SEC, bound_gateway

            if (left := recovery.remaining(remaining)) is not None:
                # _open_tunnel proves the store. The caller then authenticates its own gateway.
                options["attach"] = left >= SSH_ATTACH_SEC + _READ_TIMEOUT_SEC + options["timeout_sec"]
                options["renew_until"] = time.monotonic() + left
            replacement = bound_gateway(binding, **options)
        else:
            replacement = owned(**options)
    except ClaudexorUnavailable as error:
        # If renewal failed, handshaken re-raises the first refusal. Give the old forward another chance.
        if error.code != "remote_engine_changed" and not (
                binding and recovery.limit is not None and error.status_code in (401, 403)
                and getattr(error, "forward_renewed", False)):
            return False
        call.check_control(defer_cancel=True)
        raise call.error({"code": error.code, "message": str(error)}, unknown=True, rejoinable=True) from None
    if replacement is None or replacement is call.gateway:
        return False
    store = operation_store(replacement)
    if not call.store or call.store != store:
        replacement.close()
        if not call.store or store is None:
            return False  # no cross-generation proof
        call.check_control(defer_cancel=True)
        raise call.error({"code": "model_engine_replaced", "message":
            "The original engine store could not be confirmed."}, unknown=True, rejoinable=True)
    previous, call.gateway = call.gateway, replacement
    previous.close()
    return True


def cancel_pending_call(call, remaining):
    """Use only this gateway. Its last user closes it, even if the caller stops waiting first."""
    from concurrent.futures import Future, TimeoutError
    import threading

    gateway, store, operation_id = call.gateway, call.store, call.operation_id
    bound = min(2.0, remaining) if remaining is not None else 2.0
    deadline = time.monotonic() + bound
    done = Future()

    def cancel():
        requested = False
        try:
            if same_operation_store(gateway, store) and (left := deadline - time.monotonic()) > 0:
                gateway.cancel_model_operation(operation_id, reason_code="host_cancelled", timeout_sec=left)
                requested = True
        except Exception:
            pass
        finally:
            done.set_result(requested)

    try:
        threading.Thread(target=cancel, name="model-cancel", daemon=True).start()
        call.cancel_done = done
        return done.result(timeout=max(0, deadline - time.monotonic()))
    except (OSError, RuntimeError, TimeoutError):
        return False


class OperationRecovery:
    """One live control outage. A lookup miss permits one replay on the original store."""

    def __init__(self, call, owned, now):
        self.call, self.owned, self.now = call, owned, now
        self.episode = self.silent_since = self.miss = self.refusal = self.limit = None
        self.backoff = config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC
        self.last_read = self.renewed_auth = False

    def last_pause(self, delay, left, tick):
        """Poll a known operation each full tick. Allow only one immediate read in a partial tick."""
        if self.call.operation_id and left >= tick:
            return min(delay, tick)
        if self.last_read or (self.miss and delay < left):
            return delay
        # After an exact miss, allow at least one tick for the key to appear.
        pause = max(tick if self.miss else 0, left - 2 * tick)
        self.last_read, self.miss = True, None
        return pause

    def take_miss(self):
        gateway, self.miss = self.miss, None
        if gateway is not self.call.gateway:
            return False
        # An unchanged SSH forward can reach a new store. Prove the binding again before replay.
        if self.call.engine_binding().get("engine_ref") and not self._reopen():
            raise ClaudexorUnavailable("daemon_descriptor_changed", "Cannot confirm the original store for replay")
        return True

    def remaining(self, remaining):
        """Time to the actual end of the outage or caller window, independent of any single read."""
        if self.limit is not None:
            left = self.limit - self.now()
            remaining = left if remaining is None else min(remaining, left)
        if remaining is not None and remaining <= 0:
            self._unreachable()
        return remaining

    def _unreachable(self):
        self.call.check_control()  # a coincident caller deadline takes precedence
        problem = self.refusal if self.call.operation_id else None
        raise self.call.error(problem or {"code": "model_control_unreachable", "message":
            "Control connection lost; the same model operation may still finish."}, self.call.detail,
            unknown=True, rejoinable=True) from None

    def window(self, remaining):
        left = self.remaining(remaining)
        return min(self.call.timeout, _READ_TIMEOUT_SEC, left if left is not None else float("inf"))

    def renewal_window(self, remaining):
        """A stale descriptor can be the first sign of the outage, before a read has failed."""
        self._begin(self.now())
        return self.window(remaining)

    def finished(self, *, by_id, invalid_fields):
        """Create and lookup may supply just the id. Only a known status can keep a GET loop alive."""
        from ouroboros.delegate_custody import TERMINAL_STATES

        state = self.call.detail.get("state")
        if not invalid_fields and isinstance(state, str) and state in TERMINAL_STATES:
            return True
        if invalid_fields or (by_id and state not in ("queued", "running")):
            self.call.check_control()
            error = self.call.error({"code": "malformed_response", "message":
                "The engine returned invalid operation fields: " + ", ".join(invalid_fields) if invalid_fields else
                "The engine returned no recognized state for the accepted model operation."},
                self.call.detail, unknown=True, rejoinable=True)
            error.new_generation_forbidden = True
            raise error from None
        return False

    def answered(self):
        if self.silent_since is None:
            return
        from ouroboros.loop_transport import emit_network_wait_event
        from ouroboros.reply_wait import engine_wait

        if self.episode:
            call = self.call
            emit_network_wait_event(call.root / "logs", task_id=call.task_id, phase="recovered",
                elapsed_sec=self.episode.waited_sec, redials=0, model=call.target["usage_model"],
                detail="same_model_operation_rejoined", outcome_custody={"operation_id": call.operation_id})
        engine_wait(None)
        self.episode = self.silent_since = self.limit = self.refusal = None
        self.last_read = self.renewed_auth = False
        self.backoff = config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC

    def lost_create(self, asked, problem):
        self.refusal = problem if 400 <= problem["context"]["httpStatus"] < 500 else None
        if self.refusal:
            problem["context"]["errorCode"] = problem["code"]
        self._wait(asked, after_create=True)  # always look up the original key next

    def _reopen(self):
        return reopen_operation(self.call, self.owned, remaining=self.call.check_control(), recovery=self)

    def failed_read(self, asked, error, *, downloading):
        # Even a failed connection here says nothing about the original create.
        call = self.call
        if isinstance(error, ModelOperationGone):
            call.check_control()
            lost = call.error({"code": error.code, "message": str(error)}, call.detail, unknown=True)
            lost.new_generation_forbidden = True
            raise lost from None
        if downloading and error.status_code == 404:
            # Only a status GET can return a temporary 404. Keep the operation and its typed dispatch evidence.
            call.check_control()
            raise call.error({"code": error.code, "message": str(error)}, call.detail, unknown=True, rejoinable=True) from None
        if error.status_code in (401, 403) and call.engine_binding().get("engine_ref"):
            # The remote token can rotate behind a live SSH session. Retry only the read.
            if self._wait(asked):
                return
            if self.renewed_auth:
                self._unreachable()
            self.renewed_auth = self._reopen()
            if not self.renewed_auth:
                self._back_off(False)
            return
        transient = error.code in {"daemon_unreachable", "daemon_busy", "daemon_descriptor_changed"} or 500 <= error.status_code < 600
        if not call.operation_id:
            missed = isinstance(error, ModelLookupUnsupported) or (
                isinstance(error, ModelLookupMissing) and error.code == "model_operation_not_found")
            if missed and "credit_approval" not in call.create_options and not self.refusal:
                self.miss = call.gateway
                transient = True
            elif not error.status_code and error.code == "model_lookup_catalog_unread":
                transient = True
            elif 400 <= error.status_code < 500 or not transient:
                call.check_control()
                problem = self.refusal if missed and self.refusal else {"code": error.code, "message": str(error)}
                raise call.error(problem, unknown=True) from None
        else:
            self.refusal = ({"code": "model_control_unreachable", "message":
                f"Last operation read returned HTTP {error.status_code}. The same model operation may still finish."}
                if error.status_code in (404, 409) else None)
        if self._wait(asked, reopen=not self.miss and error.code not in {"daemon_descriptor_changed", "daemon_busy"}):
            return
        if not transient and not (call.operation_id and (
                error.status_code == 404 or error.status_code == 409 and error.code == "model_result_not_ready")):
            raise call.error({"code": error.code, "message": str(error)}, call.detail, unknown=True, rejoinable=True) from None
        # A forward to the old port can accept the connection and close it without a reply.
        closed = error.code == "daemon_unreachable" and not error.status_code and isinstance(
            error.__cause__, (httpx.RemoteProtocolError, httpx.ReadError, httpx.WriteError))
        self._back_off((connection_not_made(error) or closed) and self._reopen())

    def _back_off(self, replaced):
        if self.call.response_ref:
            self.backoff = min(self.backoff, config.NETWORK_WAIT_BACKOFF_START_SEC)
        if not replaced or self.backoff > config.CLAUDEXOR_MODEL_POLL_INTERVAL_SEC:
            self.call._pause(self.backoff, recovery=self)
        self.backoff = min(self.backoff * 2, config.NETWORK_WAIT_BACKOFF_MAX_SEC)

    def _begin(self, asked):
        if self.silent_since is not None:
            return
        from ouroboros.model_wait import current_model_wait
        from ouroboros.transport_custody import physical_attempt_tracker
        from ouroboros.loop_transport import managed_transport_continuation

        self.silent_since = asked
        live = managed_transport_continuation(getattr(current_model_wait(), "tool_context", None))
        if physical_attempt_tracker() is None or not live:
            self.limit = self.now() + self.call.timeout

    def _wait(self, asked, *, after_create=False, reopen=True):
        from ouroboros.reply_wait import engine_wait
        from ouroboros.loop_transport import TransportWaitEpisode, emit_network_wait_event

        call = self.call
        self._begin(asked)
        call.observe_operation(phase="rejoining")
        if self.limit is not None or (after_create and not call.row_engine):
            return False
        if self.episode is None:
            self.episode = TransportWaitEpisode(started_monotonic=self.now())
        episode = self.episode
        # A ready answer needs only its download. Keep the wait's age even when the delay resets.
        step = 0 if call.response_ref else min(episode.wait_iterations, 4)
        replaced = reopen and self._reopen()
        delay = 0 if replaced and not episode.wait_iterations else min(
            config.NETWORK_WAIT_BACKOFF_START_SEC * 2 ** step, config.NETWORK_WAIT_BACKOFF_MAX_SEC)
        emit_network_wait_event(call.root / "logs", task_id=call.task_id, phase="waiting",
            elapsed_sec=episode.waited_sec, redials=0, model=call.target["usage_model"],
            next_sleep_sec=delay, detail="same_model_operation_pending",
            outcome_custody={"operation_id": call.operation_id, "invocation_id": call.invocation_id})
        engine_wait(self.now() - self.silent_since, sent=True)
        episode.wait_iterations += 1
        call._pause(delay, recovery=self)
        return True


def lookup_model_operation(gateway, request_ref, *, timeout_sec, store_identity=None, **create_identity):
    """A lookup must take every frozen option. An unread catalog proves no absence, and a 404 from
    discovery says nothing about the key. Keep the code of a 404 from the lookup itself."""
    from ouroboros.llm_capability_policy import read_optional_operations

    deadline = time.monotonic() + timeout_sec
    operations = read_optional_operations(lambda: gateway.operations(timeout_sec=timeout_sec))
    if not same_operation_store(gateway, store_identity):
        raise ClaudexorUnavailable("daemon_descriptor_changed", "The descriptor changed during discovery")
    if not routes_listed(operations):
        raise ClaudexorUnavailable("model_lookup_catalog_unread", "The engine listed no routes for model lookup")
    if not any(row.get("method") == "POST" and row.get("path") == MODEL_OPERATION_LOOKUP_PATH for row in operations) or (
            create_identity.get(_LIMITS_FLAG) and not _takes_limits(operations, MODEL_OPERATION_LOOKUP_PATH)):
        raise ModelLookupUnsupported(_lookup_generation(getattr(gateway, "_endpoint", None)))
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise ClaudexorUnavailable("daemon_unreachable", "The model lookup read window elapsed", observation_timeout=True)
    try:
        return gateway.lookup_model_operation(request_ref, timeout_sec=remaining, **create_identity)
    except ClaudexorUnavailable as exc:
        if exc.status_code != 404:
            raise
        missing = ModelLookupMissing(exc.code, str(exc), status_code=404)
        missing.retry_after = exc.retry_after
        raise missing from exc


def _retained_lookup_identity(request: dict) -> dict:
    flags = {flag: request.get(flag) for flag in (*_CAPTURE_FLAGS, *([_LIMITS_FLAG] if _LIMITS_FLAG in request else []))}
    if (request.get("call_type") != "llm_claudexor_request" or not isinstance(request.get("request_ref"), dict)
            or not request.get("invocation_id") or any(type(flag) is not bool for flag in flags.values())):
        return {}
    if "creditApproval" in request:
        if not isinstance(request["creditApproval"], dict) or not request["creditApproval"]:
            return {}
        flags["credit_approval"] = request["creditApproval"]
    return {"idempotency_key": request["invocation_id"], **flags}


def keep_model_outcome(drive_root, response, evidence: dict | None = None) -> None:
    """After a received reply could not be retained or billed: the attempt's own row gains the known outcome and nothing
    else. Recovered usage already includes the host's credit binding; a raw response needs it separately. A failure
    here is logged; the caller's own error stands."""
    if not isinstance(response, ModelResponse):
        return
    from ouroboros import usage_store

    attempt_id, outcome = response.model_observation
    try:
        with usage_store.hold(drive_root) as txn:
            if current := txn.attempt(attempt_id):
                txn.keep_model_response(current, {**(response if evidence is None else evidence), "model_response": outcome})
    except Exception:
        log.exception("Failed to keep the outcome of a received model reply: %s", attempt_id)


def _operation_kind(row: dict, request: dict, manifest: dict) -> str | None:
    """``chat`` or ``image`` by the request, the retained response and the money row together; None where they
    disagree. A record without the fact is silent, and only silence everywhere means chat."""
    stated = set()
    for record in (request, manifest):
        if kind := record.get("request_kind"):
            if kind not in ("chat", "image"):
                return None
            stated.add(kind)
    if category := row.get("category"):
        stated.add("image" if category == "image_generation" else "chat")
    return next(iter(stated), "chat") if len(stated) < 2 else None


def _received_reply(raw: str | None, attempt_id: str, operation_state, dispatch_state, *, image: bool) -> ModelResponse | None:
    """The terminal reply these exact bytes state, or None where they prove no provider answer."""
    if raw is None or dispatch_state == "not_started" or (not image and dispatch_state != "response_received"):
        return None
    result = json.loads(raw)
    outcomes = {"completed", "failed", "unknown"} if image else {"completed", "incomplete", "failed"}
    if not isinstance(result, dict) or result.get("outcome") not in outcomes:
        return None
    return observed_model_result(result, attempt_id, operation_state, image=image, dispatch_state=dispatch_state)


def nothing_to_recover(drive_root, row: dict, *, unanswered: bool, lookup_deferred: bool, unavailable: set) -> bool:
    """Spare a full task read for an unchanged absence or a key that cannot be probed this pass.
    Local evidence, including a review request without approval, still gets its ordinary reader."""
    from ouroboros.observability import call_manifest_path
    from ouroboros.execution_domain import engine_key

    if not (unanswered or lookup_deferred or unavailable):
        return False
    task_id, attempt_id = str(row.get("task_id") or ""), str(row.get("attempt_id") or "")
    try:
        if host_refused_create(row, attempt_id) or call_manifest_path(
                drive_root, task_id, f"{attempt_id}_model_response").exists():
            return False
        request = read_json_dict(call_manifest_path(drive_root, task_id, f"{attempt_id}_model_request")) or {}
    except (OSError, ValueError):
        return False
    if request.get("operation_id") or (row.get("review_slot_id") and "creditApproval" not in request):
        return False
    if _retained_lookup_identity(request):
        return lookup_deferred or engine_key(request) in unavailable
    return unanswered


def recover_model_attempt(drive_root, row: dict, *, gateway_factory=None, lookup_factory=None, owned=None, credit_only=False):
    """Read retained receipts offline; without terminal facts (custody's ``TERMINAL_STATES``, ``interrupted`` too),
    read the exact operation. Missing/live/unknown custody defers, unknown dispatch abandons at unknown price; never
    create. An operation created on a remote engine is read only there: ``gateway_factory(request)`` opens
    its recorded engine (the caller's own probe policy, Retry-After included), else ``run_gateway`` does; ``owned``
    opens the local one. A caller limiting key lookups can supply a separate factory with the same signature.
    Its engine's typed answer to a work attempt's Standard retry marks that attempt once
    (``terminal_projection.mark_standard_retry``), whatever its body, price or a failed read."""
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.execution_domain import is_remote_ref, run_gateway
    from ouroboros.observability import call_manifest_path, read_call_payload, update_call_manifest_metadata
    from ouroboros.task_custody import canonical_owner_root
    from ouroboros.terminal_projection import mark_standard_retry
    from ouroboros.usage_ledger import known_model_outcome

    task_id, attempt_id = str(row.get("task_id") or ""), str(row.get("attempt_id") or "")
    call_id = f"{attempt_id}_model_response"
    manifest, payload = {}, {}
    refused = host_refused_create(row, attempt_id)
    response_absent = False
    try:
        manifest, payload, _ = read_call_payload(drive_root, task_id=task_id, call_id=call_id)
    except FileNotFoundError as exc:
        # Missing payload bytes are not a missing response manifest.
        if refused:
            response_absent = not getattr(exc, "call_manifest_present", False) and exc.filename == str(
                call_manifest_path(drive_root, task_id, call_id).resolve())
    if manifest and manifest.get("invocation_id") != attempt_id:
        return None
    request = read_json_dict(call_manifest_path(drive_root, task_id, f"{attempt_id}_model_request")) or {}
    if request and (request.get("invocation_id") != attempt_id or request.get("task_id") != task_id):
        return None
    operation_id = manifest.get("operation_id") or request.get("operation_id")
    frozen = _retained_lookup_identity(request)
    raw_request = request.get("call_type") == "llm_claudexor_request"
    # An approval write may fail on either side of replace. Only the host's
    # exact non-handoff evidence, not either version of those bytes, proves no create.
    if (refused and response_absent and raw_request and (frozen or "creditApproval" not in request)
            and not known_model_outcome(row) and not (request.get("engine_ref") and "creditApproval" in request)
            and not any(key in request for key in ("operation_id", CREDIT_OPERATION, CREDIT_ADMISSIONS))):
        return "released", {}, None, False  # the ordinary terminal duty retries only the local ledger CAS
    if refused and task_id.startswith("system:"):
        return None  # conflicting or incomplete evidence cannot authorize I/O without a task
    expired = expired_model_call(row) and raw_request
    if credit_only and not expired and "credit_approval" not in frozen:
        # The addressed debt was published before writing approval. A readable
        # original without approval cannot have handed off a credit request.
        return ("not_applicable", {}, None, False) if not refused and request and "creditApproval" not in request else None
    lookup = frozen if not operation_id else {}
    if lookup and lookup_factory is not None:
        gateway_factory = lookup_factory
    if (not operation_id and not lookup) or (request.get("operation_id") and request["operation_id"] != operation_id):
        return None
    if operation_id and (not isinstance(operation_id, str) or row.get(CREDIT_OPERATION) not in (None, operation_id)):
        return None  # contradictory persisted admission cannot be displaced by this read
    operation_state = manifest.get("operation_state")
    dispatch_state = kept = manifest.get("dispatch_state")  # a kept answer stays one, whatever a later read says
    request_evidence = raw_fields(request, operation_id) if raw_request and request.get("operation_id") == operation_id else {}
    evidence = raw_fields(row, operation_id) or request_evidence or raw_fields(manifest, operation_id)
    if (kind := _operation_kind(row, request, manifest)) is None:
        return None  # neither a chat ACK and price nor an image's may be guessed
    image = kind == "image"
    raw = payload.get("result_json_utf8") if isinstance(payload, dict) else None
    reply = None
    gateway, remote = None, is_remote_ref(request.get("engine_ref"))
    store = request["engine_ref"].get("store") if remote else request.get("store_identity")
    if not remote and (generation := request.get("engine_generation")):
        store = {"engine_generation": generation}

    def check_store():
        # This pass borrows a gateway. Let the next pass rediscover it if its descriptor changed.
        if not same_operation_store(gateway, store):
            raise ClaudexorUnavailable("model_engine_replaced", "The operation's original store is unconfirmed")

    try:
        try:
            if (lookup or operation_state not in TERMINAL_STATES or not dispatch_state
                    or (raw is None and (image or dispatch_state == "response_received"))):
                # The engine this operation was created on, never another (``remote_engines``).
                if remote:
                    gateway = (gateway_factory or (lambda bound: run_gateway(bound, owned)))(request)
                else:
                    gateway = (gateway_factory or owned)()
                check_store()
                if lookup:
                    try:
                        detail = lookup_model_operation(gateway, request["request_ref"], timeout_sec=_READ_TIMEOUT_SEC,
                                                        store_identity=store, **lookup)
                    except (ModelLookupMissing, ModelLookupUnsupported) as exc:
                        unsupported = isinstance(exc, ModelLookupUnsupported)
                        basis = {"code": "model_lookup_unsupported" if unsupported else "model_lookup_missing"}
                        if exc.retry_after:
                            basis["retry_after"] = exc.retry_after
                        if unsupported and not remote and exc.generation:
                            basis["engine_generation"] = exc.generation
                        return "lookup_deferred", basis, None, False
                    operation_id = detail.get("id")
                    if not isinstance(operation_id, str) or not operation_id or row.get(CREDIT_OPERATION) not in (None, operation_id):
                        return None
                    evidence = raw_fields(row, operation_id)
                else:
                    detail = read_operation(gateway, operation_id, timeout_sec=_READ_TIMEOUT_SEC, evidence=evidence)
                if detail.get("id") != operation_id:
                    return None
                operation_state = detail.get("state")
                dispatch = detail.get("dispatch")
                dispatch_state = dispatch.get("state") if isinstance(dispatch, dict) else None
                observed = {} if evidence else from_dispatch(detail, operation_id)
                evidence = evidence or observed
                # Keep the selection with its exact operation before downloading
                # the result or attempting ledger CAS. Neither proves a bill.
                if lookup or (observed and raw_request):
                    update_call_manifest_metadata(drive_root, task_id=task_id, call_id=f"{attempt_id}_model_request",
                                                  metadata={"operation_id": operation_id, **evidence})
        finally:
            retried = request.get("standard_retry")
            if not credit_only and not image and type(retried) is int and "response_received" in (kept, dispatch_state):
                mark_standard_retry(canonical_owner_root(drive_root), task_id, retried)
        if gateway is not None:  # this operation was read now
            if operation_state not in TERMINAL_STATES:
                if (expired and not image and store and operation_state in {"queued", "running"}
                        and raw is None and not known_model_outcome(row) and dispatch_state != "response_received"
                        and (row.get("physical_failure") or {}).get("cancel_pending", True) is True
                        and (detail.get("response") or {}).get("state") != "ready"
                        and request.get("cancel_requested") != operation_id):
                    check_store()
                    gateway.cancel_model_operation(operation_id, reason_code="host_cancelled", timeout_sec=_READ_TIMEOUT_SEC)
                    update_call_manifest_metadata(drive_root, task_id=task_id, call_id=f"{attempt_id}_model_request",
                                                  metadata={"cancel_requested": operation_id})
                return ("pending", evidence, None, False) if evidence else None
            response = detail.get("response") or {}
            response_ref = response.get("ref") or manifest.get("response_ref") or {}
            if raw is None and response.get("state") == "ready":
                check_store()
                raw = gateway.get_model_result(operation_id, expected_ref=response_ref,
                                               timeout_sec=_READ_TIMEOUT_SEC, raw_bytes=True).decode("utf-8")
            payload = {"result_json_utf8": raw} if raw is not None else {"operation": detail}
            persist_call(drive_root, task_id=task_id, call_id=call_id,
                         call_type="llm_claudexor_response", payload=payload, keep_raw=True,
                         manifest={"operation_id": operation_id, "invocation_id": attempt_id,
                                   "response_ref": response_ref, "operation_state": operation_state,
                                   "dispatch_state": dispatch_state, "request_kind": kind, **evidence})
            # Money-only review recovery and image artifacts leave ACK to their
            # own consumers. Neither mere monetary collection nor persistence
            # under this address grants authority over a review answer.
            if not credit_only and not image and raw is not None and response.get("state") == "ready":
                try:
                    check_store()
                    gateway.acknowledge_model_result(operation_id, response_ref["sha256"])
                except Exception:
                    log.debug("Recovered model response retained without ACK", exc_info=True)
        if dispatch_state == "not_started":
            return "released", evidence, None, False
        reply = _received_reply(raw, attempt_id, operation_state, dispatch_state, image=image)
        if reply is None:
            return "abandoned", evidence, None, False
        usage, cost, final = model_operation_usage(reply, row.get("effort"), request_kind=kind)
        reported = ModelResponse({**usage, **evidence}, *reply.model_observation)
        if image:
            reported.verified_image_source = raw, reply.verified_images
        return "settled", reported, cost, final
    except BaseException as exc:
        if isinstance(exc, ClaudexorUnavailable) and operation_id:
            exc.operation_id = operation_id  # a late failure after lookup belongs to the bound operation
        if reply is None and raw is not None and operation_state in TERMINAL_STATES:
            # Retention precedes parsing so even an unreadable result stays available to recovery.
            try:
                reply = _received_reply(raw, attempt_id, operation_state, dispatch_state, image=image)
            except Exception:
                log.debug("No usable receipt after recovery failed: %s", attempt_id, exc_info=True)
        keep_model_outcome(drive_root, reply, evidence)
        raise
    finally:
        if gateway is not None and (gateway_factory is None or remote):
            gateway.close()
