"""Claudexor credit selection and host create refusal, neither a bill."""

from __future__ import annotations

from typing import Any

FIELD = "credit_admissions"
OPERATION = "credit_operation_id"
HOST_REFUSAL = "credit_create_refused_attempt_id"
# What only the host may state, so no usage report carries it: the last four are an attempt's send facts, kept in its row.
HOST_USAGE_FIELDS = (FIELD, OPERATION, "credit_selection_observed", "cost_included", "attempt_execution",
                     "queue_ms", "request_written", "response_started", "network_error")
_KEYS = ("client", "harnessId", "profileId", "payerId")


def drop_host_facts(usage: dict) -> None:
    """Take ``HOST_USAGE_FIELDS`` out of ``usage``, the caller's own copy of a report, and out of the report nested as
    evidence of its cost. A shallow copy still shares that one with the reply: it is replaced, never edited."""
    for key in HOST_USAGE_FIELDS:
        usage.pop(key, None)
    evidence = usage.get("cost_evidence")
    if isinstance(evidence, dict) and isinstance(report := evidence.get("usage"), dict):
        usage["cost_evidence"] = {
            **evidence, "usage": {key: value for key, value in report.items() if key not in HOST_USAGE_FIELDS}}


def admission(value: Any) -> dict | None:
    """A typed control record must carry all four identities on one object."""
    if not isinstance(value, dict) or not all(
        isinstance(value.get(key), str) and value[key].strip() for key in _KEYS
    ):
        return None
    return {key: value[key] for key in _KEYS}


def raw_fields(kept: Any, operation_id: str) -> dict:
    """The only raw ledger/manifest shape. A retained observation must name its own operation."""
    if (not isinstance(operation_id, str) or not operation_id or not isinstance(kept, dict)
            or kept.get(OPERATION) != operation_id
            or not isinstance(items := kept.get(FIELD), list) or len(items) != 1
            or (item := admission(items[0])) is None):
        return {}
    return {OPERATION: operation_id, FIELD: [item]}


def from_dispatch(detail: Any, operation_id: str) -> dict:
    """Read the engine's operation detail, never its result body or usage."""
    if not isinstance(operation_id, str) or not operation_id or not isinstance(detail, dict) or detail.get("id") != operation_id:
        return {}
    dispatch = detail.get("dispatch")
    item = admission(dispatch.get("creditAdmission")) if isinstance(dispatch, dict) else None
    return {OPERATION: operation_id, FIELD: [item]} if item is not None else {}


def failure_fields(error: BaseException | None, attempt_id: str) -> dict:
    """Only the host adapter stamps the checked operation onto its local exception."""
    if attempt_id and getattr(error, "credit_invocation_id", None) == attempt_id:
        return raw_fields(getattr(error, "credit_observation", None), getattr(error, "operation_id", ""))
    return {}


def create_refusal_fields(error: BaseException | None, attempt_id: str) -> dict:
    """Only the host adapter sets this attribute, before any create handoff."""
    if (attempt_id and getattr(error, HOST_REFUSAL, None) == attempt_id
            and not any(getattr(error, key, None) for key in (
                "response_body_error", "provider_response_received", "operation_id", "credit_observation"))):
        return {HOST_REFUSAL: attempt_id}
    return {}


def captured_create_refusal(error: BaseException | None) -> bool:
    """The live counterpart to ``host_refused_create``, not a release receipt."""
    capture = getattr(error, "physical_attempt_capture", None)
    return (getattr(capture, "provider", None) == "claudexor"
            and getattr(capture, "state", None) in {"dispatched", "unresolved"}
            and bool(create_refusal_fields(error, getattr(capture, "attempt_id", ""))))


def host_refused_create(row: dict, attempt_id: str) -> bool:
    """A positive local refusal of this attempt, without contrary ledger evidence."""
    failure = row.get("physical_failure")
    return (bool(attempt_id) and row.get("provider") == "claudexor"
            and row.get("state") in {"dispatched", "unresolved"}
            and isinstance(failure, dict) and failure.get("stage") == "raised_exception"
            and failure.get(HOST_REFUSAL) == attempt_id
            and OPERATION not in row and FIELD not in row)


def of_attempt_execution(attempts: Any):
    """Iterate each attempt's typed admissions in order, including duplicates across sends."""
    if isinstance(attempts, list):
        for attempt in attempts:
            items = attempt.get("creditAdmissions") if isinstance(attempt, dict) else None
            if isinstance(items, list):
                yield from (kept for item in items if (kept := admission(item)) is not None)
