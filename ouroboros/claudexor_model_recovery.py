"""Reconcile one Claudexor model operation after a restart: its retained receipts offline, else one read of that
exact operation on the engine it was created on. Never creates, cancels or resends. ``llm_claudexor`` keeps the
entry point its callers name; the send and its live custody stay there."""

from __future__ import annotations

import contextlib
import json
import logging

from ouroboros._usage_response import model_operation_usage
from ouroboros.gateways.claudexor import _READ_TIMEOUT_SEC
from ouroboros.observability import persist_call
from ouroboros.utils import read_json_dict

log = logging.getLogger(__name__)


def recover_model_attempt(drive_root, row: dict, *, gateway_factory=None, owned=None):
    """Read retained receipts offline; without terminal facts (custody's ``TERMINAL_STATES``, ``interrupted`` too),
    read the exact operation. Missing/live/unknown custody defers, unknown dispatch abandons at unknown price; never
    create or cancel. An operation created on a remote engine is read only there: ``gateway_factory(request)`` opens
    its recorded engine (the caller's own probe policy, Retry-After included), else ``run_gateway`` does; ``owned``
    opens the local one. Its engine's typed answer to a work attempt's Standard retry marks that attempt once
    (``terminal_projection.mark_standard_retry``), whatever its body, price or a failed read."""
    from ouroboros.delegate_custody import TERMINAL_STATES
    from ouroboros.execution_domain import is_remote_ref, run_gateway
    from ouroboros.observability import call_manifest_path, read_call_payload
    from ouroboros.task_custody import canonical_owner_root
    from ouroboros.terminal_projection import mark_standard_retry

    task_id, attempt_id = str(row.get("task_id") or ""), str(row.get("attempt_id") or "")
    call_id = f"{attempt_id}_model_response"
    manifest, payload = {}, {}
    with contextlib.suppress(FileNotFoundError):
        manifest, payload, _ = read_call_payload(drive_root, task_id=task_id, call_id=call_id)
    if manifest and manifest.get("invocation_id") != attempt_id:
        return None
    request = read_json_dict(call_manifest_path(drive_root, task_id, f"{attempt_id}_model_request")) or {}
    if request and (request.get("invocation_id") != attempt_id or request.get("task_id") != task_id):
        return None
    operation_id = manifest.get("operation_id") or request.get("operation_id")
    if not operation_id or (request.get("operation_id") and request["operation_id"] != operation_id):
        return None
    operation_state = manifest.get("operation_state")
    dispatch_state = kept = manifest.get("dispatch_state")  # a kept answer stays one, whatever a later read says
    image = request.get("request_kind") == "image"
    raw = payload.get("result_json_utf8") if isinstance(payload, dict) else None
    gateway, remote = None, is_remote_ref(request.get("engine_ref"))
    try:
        try:
            if (operation_state not in TERMINAL_STATES or not dispatch_state
                    or (raw is None and (image or dispatch_state == "response_received"))):
                # The engine this operation was created on, never another (``remote_engines``).
                if remote:
                    gateway = (gateway_factory or (lambda bound: run_gateway(bound, owned)))(request)
                else:
                    gateway = (gateway_factory or owned)()
                detail = gateway.get_model_operation(operation_id, timeout_sec=_READ_TIMEOUT_SEC)
                operation_state = detail.get("state")
                dispatch_state = (detail.get("dispatch") or {}).get("state")
        finally:
            retried = request.get("standard_retry")
            if not image and type(retried) is int and "response_received" in (kept, dispatch_state):
                mark_standard_retry(canonical_owner_root(drive_root), task_id, retried)
        if gateway is not None:  # this operation was read now
            if operation_state not in TERMINAL_STATES:
                return None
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
                                   "dispatch_state": dispatch_state,
                                   "request_kind": request.get("request_kind", "chat")})
            # Image ACK belongs to its artifact consumer AFTER ledger reconciliation.
            # Terminal maintenance retains the receipt but cannot claim artifact custody.
            if not image and raw is not None and response.get("state") == "ready":
                try:
                    gateway.acknowledge_model_result(operation_id, response_ref["sha256"])
                except Exception:
                    log.debug("Recovered model response retained without ACK", exc_info=True)
        if dispatch_state == "not_started":
            return "released", {}, None, False
        if raw is None or (not image and dispatch_state != "response_received"):
            return "abandoned", {}, None, False
        result = json.loads(raw)
        outcomes = {"completed", "failed", "unknown"} if image else {"completed", "incomplete", "failed"}
        if not isinstance(result, dict) or result.get("outcome") not in outcomes:
            return "abandoned", {}, None, False
        kind = request.get("request_kind", "chat")
        usage, cost, final = model_operation_usage(result, row.get("effort"), request_kind=kind)
        return "settled", usage, cost, final
    finally:
        if gateway is not None and (gateway_factory is None or remote):
            gateway.close()
