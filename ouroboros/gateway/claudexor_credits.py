"""Owner HTTP surface for Claudexor paid-continuation consent.

Attach to the running owned engine, negotiate support and relay one request. Claudexor
stores the consent and checks its revision; the browser never supplies the engine client.
"""

from __future__ import annotations

import asyncio
import logging

from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ouroboros.claudexor_credits import (
    CREDITS_PATH,
    credit_client,
    credits_supported,
    read_credits,
    validate_credits,
    wire_identifier,
)
from ouroboros.gateway._helpers import json_error, request_json_or
from ouroboros.gateways.claudexor import ClaudexorUnavailable

log = logging.getLogger(__name__)

_OWNER_PATH = "/api/owner/claudexor/account-credits"
_TIMEOUT_SEC = 10.0
_PATCH_IDS = ("harnessId", "profileId", "payerId", "revision")
_PATCH_KEYS = {*_PATCH_IDS, "enabled"}
_NO_STORE = {"Cache-Control": "no-store"}
_ENGINE_PROBLEMS = {
    (403, "credits_not_allowed"): "Credit spending is disabled by account or routing policy.",
    (404, "credential_profile_not_found"): "Claudexor could not find that account.",
    (409, "credits_binding_changed"): "The payer or consent changed. Read the current account credits before trying again.",
    (409, "credits_prior_payer_enabled"): "Revoke the previous payer's consent before enabling this payer.",
    (501, "credits_provider_managed"): "Credit spending is managed by the provider.",
    (503, "daemon_unreachable"): "Claudexor did not return the account credits.",
    (503, "malformed_response"): "Claudexor returned an invalid account credits response.",
    (503, "install_identity_unavailable"): "This installation does not have an identity for account credits yet.",
}
_STATUS_PROBLEMS = {
    400: ("account_credits_bad_request", "Claudexor rejected the account credits request."),
    401: ("account_credits_engine_unauthenticated", "Claudexor did not authenticate this request."),
    403: ("account_credits_engine_forbidden", "Claudexor did not permit this request."),
    404: ("account_credits_not_found", "Claudexor could not find the account or operation."),
    409: ("account_credits_conflict", "The account credits state changed. Read it again."),
    501: ("account_credits_unsupported", "This Claudexor engine does not support account credits."),
    503: ("account_credits_unavailable", "Claudexor could not confirm the account credits state. Read it again."),
}


def _unsupported() -> ClaudexorUnavailable:
    return ClaudexorUnavailable("account_credits_unsupported", "Account credits unsupported", status_code=501)


def _problem_response(exc: ClaudexorUnavailable) -> JSONResponse:
    # The transport may have retained an untyped response body, URL or provider detail.
    # Publish fixed sentences and known codes instead of those bytes (including actions).
    status = 501 if exc.code == "engine_too_old" else exc.status_code
    if status not in _STATUS_PROBLEMS:
        status = 503
    message = _ENGINE_PROBLEMS.get((status, exc.code))
    code = exc.code
    if message is None:
        code, message = _STATUS_PROBLEMS[status]
    return json_error(message, status, code=code, required_actions=[])


def _account_credits(*, model: str = "", change: dict | None = None) -> dict:
    from ouroboros.claudexor_daemon import owned_config_dir
    from ouroboros.gateways.claudexor import ClaudexorGateway, discover_daemon_at

    # read_owned_gateway also refreshes program facts and the served-runtime record.
    # This route only needs the explicit owned target and a handshake, like quota/reset.
    with ClaudexorGateway(discover_daemon_at(owned_config_dir())) as gateway:
        gateway.handshake(timeout_sec=_TIMEOUT_SEC)
        if not credits_supported(gateway.operations(timeout_sec=_TIMEOUT_SEC)):
            raise _unsupported()
        if change is None:
            try:
                return read_credits(gateway, model=model, timeout_sec=_TIMEOUT_SEC)
            except ClaudexorUnavailable as exc:
                if exc.status_code == 404:  # The GET resource addresses no account; 404 is a missing operation.
                    raise _unsupported() from exc
                raise
        client = credit_client()
        if not client:
            raise ClaudexorUnavailable("install_identity_unavailable", "No installation identity")
        body = gateway._request("PATCH", CREDITS_PATH, json_body={"client": client, **change},
                                timeout_sec=_TIMEOUT_SEC)
        return validate_credits(body, client)


async def api_claudexor_account_credits(request: Request) -> JSONResponse:
    """HEAD shares the passive GET path; only an explicit PATCH can alter consent."""
    method = request.method
    if method not in ("GET", "HEAD", "PATCH"):
        raise HTTPException(405, headers={"Allow": "GET, HEAD, PATCH"})
    try:
        if method != "PATCH":
            query = request.query_params.multi_items()
            if query and (len(query) != 1 or query[0][0] != "model" or not wire_identifier(query[0][1])):
                return json_error("Expected one optional exact model id (at most 512 characters).", 400)
            snapshot = await asyncio.to_thread(_account_credits, model=query[0][1] if query else "")
            return JSONResponse(snapshot, headers=_NO_STORE)
        if request.query_params:
            return json_error("Account credits PATCH does not take query parameters.", 400)
        change = await request_json_or(request, None)
        if (not isinstance(change, dict) or change.keys() != _PATCH_KEYS or not isinstance(change["enabled"], bool)
                or not all(wire_identifier(change[key], revision=key == "revision") for key in _PATCH_IDS)):
            return json_error("Expected harnessId, profileId, payerId, revision and enabled.", 400)
        return JSONResponse(await asyncio.to_thread(_account_credits, change=change), headers=_NO_STORE)
    except ClaudexorUnavailable as exc:
        return _problem_response(exc)
    except Exception as exc:
        log.warning("Claudexor account credits request failed (%s)", type(exc).__name__)
        return json_error(_STATUS_PROBLEMS[503][1], 503)


def account_credits_routes() -> list[Route]:
    return [Route(_OWNER_PATH, endpoint=api_claudexor_account_credits, methods=["GET", "PATCH"])]


__all__ = ["api_claudexor_account_credits", "account_credits_routes"]
