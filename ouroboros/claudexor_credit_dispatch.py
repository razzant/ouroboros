"""Optional per-send approval for the local engine's native account credits.

This adapter joins the host's paid admission with the engine's negotiated grant
reader. It never substitutes an account, a route or a cached grant. The engine
still decides what may run and checks grant revisions at its admission boundary.
"""

from __future__ import annotations

import logging
from typing import Any

from ouroboros.credit_admission_evidence import HOST_REFUSAL
from ouroboros.physical_attempt_context import invoke_review_paid_stamp


def native_credit_route(harness_id: str, gateway: Any) -> bool:
    """V1 is Codex text on the owned engine, not a remote, work or peer engine."""
    return gateway is not None and harness_id == "codex" and not getattr(gateway, "engine_ref", None)


def approval_for_send(gateway, harness_id: str, model: str, profile_id: str = "", *,
                      ctx=None, operations=None, timeout_sec: float = 3.0,
                      require_eligible: bool = False, role: str = "") -> dict | None:
    """Read a grant for this send, or a positive candidate for its quota preflight.

    An unsupported engine, unreadable binding or policy refusal leaves SUBSCRIPTION
    admission intact. Only the request author calls this; passive observers never do.
    A named harness may let the engine choose its model; read consent without a
    model in that case, and leave the model selector unchanged on the wire.
    """
    if not native_credit_route(harness_id, gateway) or timeout_sec <= 0:
        return None
    from ouroboros.claudexor_credits import credit_approval, credit_client, credits_supported, read_credits
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_choice import primary_wait_holds
    from ouroboros.usage_accounting import current_usage_scope

    scope = current_usage_scope()
    ctx = ctx or getattr(current_model_wait(), "tool_context", None)
    if (scope is None or not scope.task_id or scope.non_task_operation
            or primary_wait_holds(ctx, role) or not credit_client()):
        return None
    try:
        if operations is None:
            read = getattr(gateway, "operations", None)
            operations = read(timeout_sec=timeout_sec) if callable(read) else []
        if not credits_supported(operations):
            return None
        snapshot = read_credits(gateway, model=model, timeout_sec=timeout_sec)
    except (ClaudexorUnavailable, TimeoutError):
        return None  # this optional resource cannot grant approval on error
    snapshot = {**snapshot, "accounts": [row for row in snapshot["accounts"]
        if row.get("reason") != "provider_spending_blocked" and (not require_eligible or row.get("eligible") is True)]}
    approval = credit_approval(snapshot, harness_id=harness_id, profile_id=profile_id)
    return approval if approval is not None and paid_dispatch_allowed(ctx) else None


def paid_dispatch_allowed(ctx=None) -> bool:
    """Recheck host money after preparation, without restamping a stored request."""
    from ouroboros.model_wait import current_model_wait
    from ouroboros.usage_admission import optional_paid_dispatch_allowed

    return optional_paid_dispatch_allowed(ctx or getattr(current_model_wait(), "tool_context", None))


def add_session_approval(gateway, request: dict, *, ctx=None) -> None:
    """Set the field only on a newly prepared one-harness subscription run/turn."""
    harness = request.get("primaryHarness")
    if (request.get("authPreference") != "subscription" or request.get("harnesses") != [harness]
            or request.get("attachments")):
        return
    if approval := approval_for_send(gateway, harness, request.get("model", ""),
                                    request.get("credentialProfileId") or "", ctx=ctx):
        request["creditApproval"] = approval


def require_paid_dispatch(request: dict, *, ctx=None, retained_gateway=None) -> None:
    """A freshly frozen body stays exact if policy closes before handoff."""
    frozen = request.get("creditApproval")
    if frozen is None:
        return
    if retained_gateway is not None:
        # An explicit continuation's unsent START may survive a long Pause.
        # Check its original revisions, but never substitute today's grants.
        current = approval_for_send(retained_gateway, request.get("primaryHarness", ""), request.get("model", ""),
                                    request.get("credentialProfileId") or "", ctx=ctx)
        allowed = bool(current and frozen["client"] == current["client"]
                       and set(frozen["revisions"]).issubset(current["revisions"]))
    else:
        allowed = paid_dispatch_allowed(ctx)
    if not allowed:
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        raise ClaudexorUnavailable("credit_dispatch_not_admitted", "The budget or recorded account-credit permission "
                                    "does not admit this start now. Nothing was sent.")


def raw_text_approval(gateway, payload: dict, operations: list, *, timeout_sec: float, role: str) -> dict | None:
    """Only text-shaped raw operations may include credit approval."""
    if not native_credit_route(payload.get("source", ""), gateway) or not payload.get("model"):
        return None
    for message in payload.get("messages", []):
        content = message.get("content")
        if content is not None and not isinstance(content, str) and not (
            isinstance(content, list) and all(isinstance(part, dict) and part.get("type") == "text" for part in content)
        ):
            return None
    account = payload.get("account") or {}
    pin = account.get("profileId") or "" if account.get("mode") == "pin" else ""
    return approval_for_send(gateway, payload["source"], payload["model"], pin,
                             operations=operations, timeout_sec=timeout_sec, role=role)


def freeze_raw_approval(invocation):
    """Persist the exact approval before it can be handed to create or used for lookup."""
    approval = raw_text_approval(invocation.gateway, invocation.payload, invocation.credit_operations,
                                 timeout_sec=min(invocation.timeout, 3.0), role=invocation.role)
    if approval is None:
        return {}  # An unfrozen request can still ask for included usage.
    from ouroboros.usage_accounting import current_usage_scope

    if getattr(current_usage_scope(), "review_slot_id", ""):
        from ouroboros.claudexor_model_recovery import owe_review_model_recovery
        from ouroboros.store import StoreError

        try:
            owe_review_model_recovery(invocation.root, invocation.invocation_id)
        except (StoreError, OSError) as error:
            logging.getLogger(__name__).warning("Account credits withheld: review recovery unavailable (%s)", type(error).__name__)
            return {}  # The optional recovery record did not settle; no credit body was frozen.
    try:
        invocation.update_request_metadata(creditApproval=approval)
    except OSError as exc:
        # The replacement might have landed, but create has not been entered.
        error = _withhold_raw_credit(invocation, "Account-credit approval could not be recorded. Nothing was sent.")
        _mark_unsent_create(invocation, error)
        raise error from exc
    return {"credit_approval": approval}


def _withhold_raw_credit(invocation, message):
    error = invocation.error({"code": "credit_dispatch_not_admitted", "message": message})
    error.credit_withheld_before_create = True
    return error


def _mark_unsent_create(invocation, error) -> None:
    if not (invocation.posted or invocation.operation_id):
        setattr(error, HOST_REFUSAL, invocation.invocation_id)


def admit_raw_create(invocation) -> None:
    """Retain a typed non-handoff for this attempt, never for a previous create or a lookup."""
    from ouroboros.transport_custody import ProviderNotDispatched

    try:
        _admit_raw_create(invocation)
    except ProviderNotDispatched as exc:
        if "credit_approval" in invocation.create_options:
            _mark_unsent_create(invocation, exc)
        raise


def _admit_raw_create(invocation) -> None:
    """Check money before stamping; controls and the first-create clock still bind after the stamp."""
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_choice import primary_wait_holds
    from ouroboros.store import StoreBusy
    from ouroboros.transport_custody import ProviderNotDispatched

    blocked = "credit_approval" in invocation.create_options and (
        primary_wait_holds(getattr(current_model_wait(), "tool_context", None), invocation.role)
        or not paid_dispatch_allowed())
    stamp = invocation.create_stamp if not invocation.posted else None
    if blocked:
        invocation.check_control()  # Stop wins over the money refusal.
        raise _withhold_raw_credit(invocation, "The current host policy does not admit account credits. Nothing was sent.")
    if not callable(stamp):
        invocation.check_control(starting=True)
        return

    def check(*, starting=False):
        try:
            invocation.check_control(starting=starting, before_create=True)
        except StoreBusy as exc:
            raise invocation.error({"code": "model_operation_interrupted", "message":
                                    "Review launch controls are unreadable. Nothing was sent."}) from exc

    try:
        invoke_review_paid_stamp(stamp, require_current=check)
    except ProviderNotDispatched:
        raise  # The seat's own typed refusal, not a stamp write failure.
    except Exception as exc:
        # The ledger has claimed this attempt, but no create was called. Keep the release typed.
        raise invocation.error({"code": "review_paid_stamp_unavailable", "message":
                                "The paid review stamp could not be recorded. Nothing was sent."}) from exc
    check(starting=True)  # Enter create custody only after checking the fresh clock and controls.


def reprepare_included_only(invocation, error, repaired: set) -> bool:
    """Release an unsent credit option, never the request or a strict single-send claim."""
    from ouroboros.transport_custody import single_physical_send_active

    capture = getattr(error, "physical_attempt_capture", None)
    if (not getattr(error, "credit_withheld_before_create", False) or single_physical_send_active()
            or getattr(error, HOST_REFUSAL, None) != invocation.invocation_id
            or "included_only" in repaired or invocation.posted or invocation.operation_id
            or capture is None or capture.attempt_id != invocation.invocation_id or capture.state != "released"):
        return False
    repaired.add("included_only")
    return True
