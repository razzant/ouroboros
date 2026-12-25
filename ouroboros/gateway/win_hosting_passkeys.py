"""Passkey endpoints under ``/api/windows-hosting/passkeys``: the list, binding a passkey, removing passkeys and
approving one previewed change with a passkey from another device.

Transport only; the rules live in ``ouroboros.win_hosting_passkeys``. The site of a ceremony is the request's own
``Origin`` (the browser boundary already refused another site's request); the owner sees it in the ``add_passkey``
preview before any passkey counts. Adding or removing a passkey is a hosting change like the others (``approval``):
the first one is approved in the desktop app on this computer, and a removal in that app or with a passkey. These
are owner routes like their siblings: a peer-admitted request is refused, and off Windows a GET answers
``{"supported": false}`` and a POST 501.
"""

from __future__ import annotations

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ouroboros import win_hosting_passkeys
from ouroboros.gateway._helpers import request_drive_root, run_sync_to_completion
from ouroboros.gateway.owner_settings import owner_audit
from ouroboros.gateway.win_hosting import _NO_STORE, PREFIX, _body, _owner_route, _press

BASE = f"{PREFIX}/passkeys"
_CEREMONY = {"token": str, "credential": dict}


def _origin(request: Request) -> str:
    return request.headers.get("origin", "")


@_owner_route
async def api_passkeys(request: Request) -> JSONResponse:
    view = await run_sync_to_completion(win_hosting_passkeys.view, request_drive_root(request))
    return JSONResponse(view, headers=_NO_STORE)


@_owner_route
async def api_passkeys_register_begin(request: Request) -> JSONResponse:
    body = await _body(request, {"name": str})
    answer = await run_sync_to_completion(win_hosting_passkeys.register_begin, request_drive_root(request),
                                          _origin(request), body.get("name", ""))
    return JSONResponse(answer, headers=_NO_STORE)


@_owner_route
async def api_passkeys_register_finish(request: Request) -> JSONResponse:
    body = await _body(request, _CEREMONY)
    answer = await run_sync_to_completion(win_hosting_passkeys.register_finish, request_drive_root(request),
                                          _origin(request), body.get("token"), body.get("credential"))
    return JSONResponse(answer, headers=_NO_STORE)


@_owner_route
async def api_passkeys_add(request: Request) -> JSONResponse:
    change, consent = await _press(request, "add_passkey")
    view = await run_sync_to_completion(win_hosting_passkeys.add_passkey, request_drive_root(request),
                                        change["pending"], consent=consent)
    owner_audit(request, "windows_hosting_passkey_add", {"count": len(view["passkeys"])})
    return JSONResponse(view, headers=_NO_STORE)


@_owner_route
async def api_passkeys_remove(request: Request) -> JSONResponse:
    """One passkey (``id``), or every one (no ``id``): approval from other devices off."""
    change, consent = await _press(request, "remove_passkey")
    view = await run_sync_to_completion(win_hosting_passkeys.remove, request_drive_root(request), change["id"],
                                        consent=consent)
    owner_audit(request, "windows_hosting_passkey_remove", {"all": not change["id"], "count": len(view["passkeys"])})
    return JSONResponse(view, headers=_NO_STORE)


@_owner_route
async def api_passkeys_approve_begin(request: Request) -> JSONResponse:
    body = await _body(request, {"preview_id": str})
    answer = await run_sync_to_completion(win_hosting_passkeys.approve_begin, request_drive_root(request),
                                          _origin(request), body.get("preview_id", ""))
    return JSONResponse(answer, headers=_NO_STORE)


@_owner_route
async def api_passkeys_approve_finish(request: Request) -> JSONResponse:
    body = await _body(request, _CEREMONY)
    answer = await run_sync_to_completion(win_hosting_passkeys.approve_finish, request_drive_root(request),
                                          _origin(request), body.get("token"), body.get("credential"))
    owner_audit(request, "windows_hosting_passkey_approve", {"preview_id": answer["preview_id"][:8]})
    return JSONResponse(answer, headers=_NO_STORE)


def passkey_routes() -> list[Route]:
    return [
        Route(BASE, endpoint=api_passkeys, methods=["GET"]),
        Route(f"{BASE}/register/begin", endpoint=api_passkeys_register_begin, methods=["POST"]),
        Route(f"{BASE}/register/finish", endpoint=api_passkeys_register_finish, methods=["POST"]),
        Route(f"{BASE}/add", endpoint=api_passkeys_add, methods=["POST"]),
        Route(f"{BASE}/remove", endpoint=api_passkeys_remove, methods=["POST"]),
        Route(f"{BASE}/approve/begin", endpoint=api_passkeys_approve_begin, methods=["POST"]),
        Route(f"{BASE}/approve/finish", endpoint=api_passkeys_approve_finish, methods=["POST"]),
    ]
