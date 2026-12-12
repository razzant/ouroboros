"""Account routing evidence beside the Accounts listing: a passive, optional read.

The engine owns the evidence (model-scoped refusals, temporary capability marks,
last service); this leaf only negotiates the capability rows from the serving
operation catalog and preserves the body. An engine that does not advertise the
query is not asked: older engines keep their strict response shape.
"""
from __future__ import annotations

from typing import Any, Dict, List

ROUTING_EVIDENCE_PATH = "/v2/accounts/routing-evidence"


def capability_marks_supported(operations: List[dict]) -> bool:
    from ouroboros.gateways.claudexor import operation_query_supported

    return operation_query_supported(operations, method="GET", path=ROUTING_EVIDENCE_PATH,
                                     name="includeCapabilities", value="true")


def observation_marks_supported(operations: List[dict]) -> bool:
    from ouroboros.gateways.claudexor import operation_query_supported

    return operation_query_supported(operations, method="GET", path=ROUTING_EVIDENCE_PATH,
                                     name="includeObservations", value="true")


def read_capability_marks(gateway: Any, *, include_observations: bool = False) -> Dict[str, Any]:
    """The evidence with its ``capabilities`` rows (and optional ``overloads`` / ``duplicateIdentities``
    when supported); a malformed body is unavailable, never empty."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    query = "?includeCapabilities=true&includeObservations=true" if include_observations else "?includeCapabilities=true"
    try:
        body = gateway._request("GET", ROUTING_EVIDENCE_PATH + query)
    except Exception as exc:
        if not include_observations or getattr(exc, "status_code", None) not in (400, 404):
            raise
        body = gateway._request("GET", ROUTING_EVIDENCE_PATH + "?includeCapabilities=true")
    if not isinstance(body, dict) or not isinstance(body.get("capabilities"), list):
        raise ClaudexorUnavailable("malformed_response", "Invalid account routing evidence")
    return body


def read_routing_observations(gateway: Any) -> Dict[str, Any] | None:
    """Passive optional read of overload marks and duplicate-identity disclosures.
    Returns None when unadvertised or on 400/404; raises on malformed modern bodies or transport faults."""
    ops = gateway.operations()
    if not observation_marks_supported(ops):
        return None
    try:
        body = gateway._request("GET", ROUTING_EVIDENCE_PATH + "?includeObservations=true")
    except Exception as exc:
        if getattr(exc, "status_code", None) in (400, 404):
            return None
        raise
    if (not isinstance(body, dict) or not isinstance(body.get("overloads"), list)
            or not isinstance(body.get("duplicateIdentities"), list)):
        from ouroboros.gateways.claudexor import ClaudexorUnavailable
        raise ClaudexorUnavailable("malformed_response", "Invalid routing observations")
    return {"overloads": body["overloads"], "duplicate_identities": body["duplicateIdentities"]}
