"""Project Claudexor model results and recover one operation by its original create identity.

Use retained receipts and proven local refusal before reading the recorded engine. Never creates, cancels or resends.
``llm_claudexor`` owns the send and its live custody."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import time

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
    """A readable nonempty catalog may establish absence for this descriptor generation."""

    def __init__(self, generation):
        super().__init__("model_lookup_unsupported", "The engine declares no model-operation lookup that can find this request")
        self.generation = generation


class ModelOperationGone(ClaudexorUnavailable):
    """An exact operation GET ended the search; its retained selection still stands."""

    def __init__(self, error, evidence):
        super().__init__(error.code, str(error), status_code=error.status_code)
        self.credit_evidence = evidence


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


def lookup_credit_operation(gateway, request_ref, *, timeout_sec, **create_identity):
    """Negotiate the read-only POST on the gateway serving this read, never on the creating path. A create that asked for
    limits is found only by asking for them again: an engine whose lookup does not take that choice (an older one after
    a restart) is asked nothing, for without it the key would name another request."""
    deadline = time.monotonic() + timeout_sec
    operations = gateway.operations(timeout_sec=timeout_sec)
    if not any(row.get("method") == "POST" and row.get("path") == MODEL_OPERATION_LOOKUP_PATH for row in operations) or (
            create_identity.get(_LIMITS_FLAG) and not _takes_limits(operations, MODEL_OPERATION_LOOKUP_PATH)):
        raise ModelLookupUnsupported(_lookup_generation(getattr(gateway, "_endpoint", None)) if operations else None)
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
            or not isinstance(request.get("creditApproval"), dict) or not request["creditApproval"]
            or any(type(flag) is not bool for flag in flags.values())):
        return {}
    return {"idempotency_key": request["invocation_id"], "credit_approval": request["creditApproval"], **flags}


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


def nothing_to_recover(drive_root, row: dict) -> bool:
    """Nobody can answer for this attempt of a task yet: no response is kept, and its request names neither an operation
    nor a credit approval. ``recover_model_attempt`` returns None on these facts, whoever owns the task; the sender
    writes both files beside the ledger that holds the row, so two small local looks tell when one appears. A look that
    fails decides nothing: the reader itself meets the fault and names it for this attempt alone."""
    from ouroboros.observability import call_manifest_path

    task_id, attempt_id = str(row.get("task_id") or ""), str(row.get("attempt_id") or "")
    try:
        if host_refused_create(row, attempt_id) or call_manifest_path(
                drive_root, task_id, f"{attempt_id}_model_response").exists():
            return False
        request = read_json_dict(call_manifest_path(drive_root, task_id, f"{attempt_id}_model_request")) or {}
    except (OSError, ValueError):
        return False
    return not request.get("operation_id") and not request.get("creditApproval")


def recover_model_attempt(drive_root, row: dict, *, gateway_factory=None, owned=None, credit_only=False):
    """Read retained receipts offline; without terminal facts (custody's ``TERMINAL_STATES``, ``interrupted`` too),
    read the exact operation. Missing/live/unknown custody defers, unknown dispatch abandons at unknown price; never
    create or cancel. An operation created on a remote engine is read only there: ``gateway_factory(request)`` opens
    its recorded engine (the caller's own probe policy, Retry-After included), else ``run_gateway`` does; ``owned``
    opens the local one. Its engine's typed answer to a work attempt's Standard retry marks that attempt once
    (``terminal_projection.mark_standard_retry``), whatever its body, price or a failed read."""
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.execution_domain import is_remote_ref, run_gateway
    from ouroboros.observability import call_manifest_path, read_call_payload, update_call_manifest_metadata
    from ouroboros.task_custody import canonical_owner_root
    from ouroboros.terminal_projection import mark_standard_retry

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
            and not request.get("engine_ref")
            and not any(key in request for key in ("operation_id", CREDIT_OPERATION, CREDIT_ADMISSIONS))):
        return "released", {}, None, False  # the ordinary terminal duty retries only the local ledger CAS
    if credit_only and not frozen:
        # The addressed debt was published before writing approval. A readable
        # original without approval cannot have handed off a credit request.
        return ("not_applicable", {}, None, False) if not refused and request and "creditApproval" not in request else None
    lookup = frozen if not operation_id else {}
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
    try:
        try:
            if (lookup or operation_state not in TERMINAL_STATES or not dispatch_state
                    or (raw is None and (image or dispatch_state == "response_received"))):
                # The engine this operation was created on, never another (``remote_engines``).
                if remote:
                    gateway = (gateway_factory or (lambda bound: run_gateway(bound, owned)))(request)
                else:
                    gateway = (gateway_factory or owned)()
                if lookup:
                    try:
                        detail = lookup_credit_operation(gateway, request["request_ref"], timeout_sec=_READ_TIMEOUT_SEC, **lookup)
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
                    try:
                        detail = gateway.get_model_operation(operation_id, timeout_sec=_READ_TIMEOUT_SEC)
                    except ClaudexorUnavailable as exc:
                        if exc.status_code in {404, 410}:
                            raise ModelOperationGone(exc, evidence) from exc
                        raise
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
                return ("pending", evidence, None, False) if evidence else None
            response = detail.get("response") or {}
            response_ref = response.get("ref") or manifest.get("response_ref") or {}
            if raw is None and response.get("state") == "ready":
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
    except BaseException:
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
