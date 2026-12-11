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
    except Exception:
        if not include_observations:
            raise
        body = gateway._request("GET", ROUTING_EVIDENCE_PATH + "?includeCapabilities=true")
    if not isinstance(body, dict) or not isinstance(body.get("capabilities"), list):
        raise ClaudexorUnavailable("malformed_response", "Invalid account routing evidence")
    return body


def read_routing_observations(gateway: Any) -> Dict[str, Any] | None:
    """Passive optional read of overload marks and duplicate-identity disclosures, 400/404-safe on older engines."""
    try:
        ops = gateway.operations()
        if not observation_marks_supported(ops):
            return None
        body = gateway._request("GET", ROUTING_EVIDENCE_PATH + "?includeObservations=true")
    except Exception:
        return None
    if not isinstance(body, dict):
        return None
    overloads = body.get("overloads") if isinstance(body.get("overloads"), list) else []
    dups = body.get("duplicateIdentities") if isinstance(body.get("duplicateIdentities"), list) else []
    return {"overloads": overloads, "duplicate_identities": dups}
