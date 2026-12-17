"""Claudexor start claims (#5147): issue, claimed create and settle, carried exactly and read strictly.

Transport only, beside ``gateways/claudexor.py`` (docs/DEVELOPMENT.md "Gateway Boundary Pattern"). The engine
owns each claim and its decision. This module carries a start's exact body and ``Idempotency-Key`` to the five
``/v2/start-claims`` operations its own catalog lists, and returns only answers whose every echo is the one the
caller recorded: issue and settle only from an HTTP 200, as their contract names. A path segment that is empty or a
dot segment is never sent. Which start goes through a claim, what an answer proves for custody, and whether an
accepted handle can be bound, is ``delegate_engine_claims``'s: it routes one wire key's create here (``routing``),
and ``start_run`` / ``start_thread_turn`` hand that key's create to it in place of the plain POST.
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from typing import Any, Callable, Dict, Iterator, Optional
from urllib.parse import quote

from ouroboros.gateways.claudexor_metadata import STORE_IDENTITY

RUN, TURN = "run.create", "thread.turn.create"
# The catalog rows, spelled as the engine lists them (``:id`` for every path parameter).
ROUTES = frozenset(("POST", path) for path in (
    "/v2/start-claims/runs", "/v2/start-claims/threads/:id/turns", "/v2/start-claims/:id/runs",
    "/v2/start-claims/:id/threads/:id/turns", "/v2/start-claims/:id/settle"))
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_CLAIM_ID = re.compile(r"sc-[0-9a-f]{32}")
_ECHOES = ("claimId", "storeId", "operation", "threadId", "requestDigest")
# The one wire key whose create is routed, and where: set only around that start's send (``routing``).
_ROUTED: ContextVar = ContextVar("claudexor_start_claim_route", default=None)


def _unavailable(code: str, message: str, **facts: Any) -> Exception:
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    return ClaudexorUnavailable(code, message, **facts)


def _segment(value: Any) -> str:
    """One opaque id as one path segment. Empty, ``.`` and ``..`` would be resolved away by a path normalizer and
    address another route, so they are refused before anything is sent."""
    text = str(value if value is not None else "")
    if text in ("", ".", ".."):
        raise _unavailable("malformed_request", "A start claim path segment is empty or a dot segment; nothing was sent")
    return quote(text, safe="")


def _text(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _timestamp(value: Any) -> bool:
    if not _text(value):
        return False
    try:
        return "T" in value and datetime.fromisoformat(value.replace("Z", "+00:00")).utcoffset() is not None
    except ValueError:
        return False


def valid_identity(claim: dict) -> bool:
    return (_text(claim.get("claim_id")) and bool(_CLAIM_ID.fullmatch(claim["claim_id"]))
        and _text(claim.get("store_id")) and _text(claim.get("request_digest"))
        and bool(_DIGEST.fullmatch(claim["request_digest"]))
        and (claim.get("operation") == RUN and claim.get("thread_id", ...) is None
             or claim.get("operation") == TURN and _text(claim.get("thread_id")) and claim["thread_id"] not in (".", "..")))


def valid_closure(receipt: Any, claim: dict) -> bool:
    """A durable refusal of the original command, with or without a retained turn."""
    if not (isinstance(receipt, dict) and _timestamp(receipt.get("decided_at"))
            and all(name in receipt and receipt[name] == value for name, value in claim.items())):
        return False
    extra = set(receipt) - {*claim, "status", "decided_at"}
    return (receipt.get("status") == "refused" and not extra
            or receipt.get("status") == "turn_sealed" and claim["operation"] == TURN
            and extra == {"turn_id", "sealed_at"} and _text(receipt["turn_id"]) and _timestamp(receipt["sealed_at"]))


@contextmanager
def routing(key: str, send: Callable[..., Dict[str, Any]]) -> Iterator[None]:
    """While inside, the create of wire key ``key`` goes to ``send(gateway, operation, thread_id, body)``."""
    token = _ROUTED.set((str(key), send))
    try:
        yield
    finally:
        _ROUTED.reset(token)


def routed(key: Any) -> Optional[Callable[..., Dict[str, Any]]]:
    """The send ``routing`` installed for exactly this wire key, else ``None`` (the plain create)."""
    route = _ROUTED.get()
    if route is None:
        return None
    if route[0] != str(key):
        raise _unavailable("engine_claim_key_changed", "The chosen start's wire key changed; nothing was sent.")
    return route[1]


def served(gateway: Any) -> bool:
    """Whether the serving engine's own catalog lists all five claim operations. A catalog that cannot be read now,
    or a gateway with none, says no: that start keeps the plain create and its lookups."""
    try:
        listed = gateway.operations()
    except Exception:
        return False
    return isinstance(listed, list) and ROUTES <= {(row["method"], row["path"]) for row in listed
        if isinstance(row, dict) and _text(row.get("method")) and _text(row.get("path"))}


def issue(gateway: Any, operation: str, thread_id: Optional[str], body: Dict[str, Any], key: str) -> Dict[str, Any]:
    """``POST /v2/start-claims/runs`` (a turn: ``/threads/:id/turns``) with the create's exact body and key: the
    claim (``claim_id``, ``store_id``, ``operation``, ``thread_id``, ``request_digest``) and its ``state``. Nothing
    starts. A repeated issue answers the same claim; an answer that is not exactly one claim of this request raises
    ``malformed_response``."""
    path = "/v2/start-claims/runs" if operation == RUN else f"/v2/start-claims/threads/{_segment(thread_id)}/turns"
    answer = gateway._request("POST", path, json_body=body, headers={"Idempotency-Key": key}, expect_status=200)
    if not (isinstance(answer, dict) and set(answer) == {*_ECHOES, "state", "issuedAt"}
            and _text(answer["claimId"]) and _CLAIM_ID.fullmatch(answer["claimId"])
            and _text(answer["storeId"]) and answer["operation"] == operation
            and answer["threadId"] == (thread_id if operation == TURN else None)
            and isinstance(answer["requestDigest"], str) and _DIGEST.fullmatch(answer["requestDigest"])
            and answer["state"] in ("open", "consumed", "settled") and _timestamp(answer["issuedAt"])):
        raise _unavailable("malformed_response", "Claudexor answered a start claim issue that is not one claim of "
                           "this request", status_code=200)
    return {"claim_id": answer["claimId"], "store_id": answer["storeId"], "operation": operation,
            "thread_id": answer["threadId"], "request_digest": answer["requestDigest"], "state": answer["state"]}


def create_path(claim: dict) -> str:
    claim_id = _segment(claim["claim_id"])
    return (f"/v2/start-claims/{claim_id}/runs" if claim["operation"] == RUN
            else f"/v2/start-claims/{claim_id}/threads/{_segment(claim['thread_id'])}/turns")


def create(gateway: Any, claim: Dict[str, Any], body: Dict[str, Any], key: str) -> Dict[str, Any]:
    """The claimed create: the same body and key, answered as the plain create answers, but only by a 200 or 202 that
    names its job and the claim's store. Any other answer raises: what it created, only a settlement says."""
    answer = gateway._request("POST", create_path(claim), json_body=body, headers={"Idempotency-Key": key, **STORE_IDENTITY},
                              expect_status=(200, 202))
    if not (isinstance(answer, dict) and _text(answer.get("jobId")) and answer.get("storeId") == claim["store_id"]
            and (claim["operation"] == RUN and not ("threadId" in answer or "turnId" in answer)
                 or claim["operation"] == TURN and answer.get("threadId") == claim["thread_id"] and _text(answer.get("turnId")))
            and (answer.get("runId") is None or _text(answer["runId"]))):
        raise _unavailable("malformed_response", "Claudexor answered a claimed start without its job in the claim's store")
    return answer


def settle(gateway: Any, claim: Dict[str, Any], key: str, *, observe_only: bool = False) -> Optional[Dict[str, Any]]:
    """``POST /v2/start-claims/:id/settle`` with the recorded tuple: the decision of exactly this claim, or ``None``
    for an HTTP 200 that is not one strictly valid settlement echoing every recorded field. Any other status raises
    (``unexpected_status`` for a non-200 success), as every engine problem does. ``observe_only`` never decides:
    its pending 409 is not a refusal, and does not authorize a send or cleanup."""
    answer = gateway._request("POST", f"/v2/start-claims/{_segment(claim['claim_id'])}/settle", expect_status=200,
                              headers={"Idempotency-Key": key, "X-Claudexor-Capabilities": "1"},
                              json_body={"storeId": claim["store_id"], "operation": claim["operation"],
                                         "threadId": claim["thread_id"], "requestDigest": claim["request_digest"],
                                         **({"observeOnly": True} if observe_only else {})})
    return settlement(answer, claim)


def settlement(answer: Any, claim: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A strict ``ControlStartClaimSettlement`` of this very claim, projected; ``None`` for anything else. An
    ``accepted`` handle is returned as received: its owning layer validates it before any binding."""
    if not isinstance(answer, dict) or not _timestamp(answer.get("decidedAt")):
        return None
    recorded = (claim["claim_id"], claim["store_id"], claim["operation"], claim["thread_id"], claim["request_digest"])
    if tuple(answer.get(name, ...) for name in _ECHOES) != recorded:
        return None
    status, extra = answer.get("status"), set(answer) - {*_ECHOES, "decidedAt", "status"}
    decided = {"status": status, "decided_at": answer["decidedAt"]}
    if status == "refused" and not extra:
        return decided
    if status == "accepted" and extra == {"handle"} and isinstance(handle := answer["handle"], dict):
        if (claim["operation"] == RUN and not ("threadId" in handle or "turnId" in handle)
                or claim["operation"] == TURN and handle.get("threadId") == claim["thread_id"] and _text(handle.get("turnId"))):
            return {**decided, "handle": dict(handle)}
    if status == "turn_sealed" and extra == {"turnId", "sealedAt"} and claim["operation"] == TURN:
        if _text(answer["turnId"]) and _timestamp(answer["sealedAt"]):
            return {**decided, "turn_id": answer["turnId"], "sealed_at": answer["sealedAt"]}
    if status in ("accepted_unretained", "accepted_unavailable"):
        return _accepted_without_handle(answer, claim, decided, extra)
    return None


def _accepted_without_handle(answer, claim, decided, extra):
    with_turn = "turnId" in extra
    reason = answer.get("reason")
    unavailable = decided["status"] == "accepted_unavailable"
    expected = {"acceptedAs", *({"turnId"} if with_turn else ()), *({"reason"} if unavailable else ())}
    if extra != expected or (unavailable and reason not in ("generation_unavailable", "first_dispatch_unknown")):
        return None
    accepted = answer["acceptedAs"]
    if not (isinstance(accepted, dict) and set(accepted) == {"kind", "id"} and _text(accepted["id"])):
        return None
    turn = claim["operation"] == TURN
    if accepted["kind"] == "turn":
        valid = turn and not with_turn and reason in (None, "first_dispatch_unknown")
    else:
        valid = (accepted["kind"] == "job" and turn == with_turn and reason != "first_dispatch_unknown"
                 and (not with_turn or _text(answer["turnId"])))
    if valid:
        return {**decided, "accepted_as": dict(accepted), **({"reason": reason} if unavailable else {}),
                **({"turn_id": answer["turnId"]} if with_turn else {})}
    return None


__all__ = ["ROUTES", "RUN", "TURN", "create", "issue", "routed", "routing", "served", "settle", "settlement"]
