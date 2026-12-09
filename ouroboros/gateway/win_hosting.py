"""Windows hosting endpoints under ``/api/windows-hosting/``: readiness, the hosting switch, Setup, Undo, one pasted
key and the Copy commands.

Transport and composition only. Detection, the state file and key rules live in ``ouroboros.win_hosting``, the
elevated steps in ``ouroboros.win_hosting_setup``; the TLS letters door (``peer_door``, ``peer_channel``), which those
core modules may not import, is composed here. Every route is mounted on every platform: off Windows the status
answers ``{"supported": false}`` and every POST 501 ``windows_hosting_unsupported``. They are owner routes; a request
that a peer rule admitted (``scope["ouroboros_caller"]``) is refused before any handler runs.
"""

from __future__ import annotations

import functools
import logging
from typing import Any, Callable

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ouroboros import (
    desktop_autostart,
    packaged_cli,
    packaged_cli_install,
    peer_channel,
    peer_door,
    win_hosting,
    win_hosting_setup,
)
from ouroboros.gateway._helpers import json_error, request_drive_root, request_json_or, run_sync_to_completion
from ouroboros.gateway.owner_settings import owner_audit, settings_document_mutation, settings_write_refusal
from ouroboros.peer_link_store import PeerLinkError
from ouroboros.win_hosting import HostingError

log = logging.getLogger(__name__)

PREFIX = "/api/windows-hosting"
_NO_STORE = {"Cache-Control": "no-store"}


def _owner_route(endpoint: Callable) -> Callable:
    """Refuse a peer-admitted request, answer off Windows, and map a typed hosting refusal to its JSON error."""

    @functools.wraps(endpoint)
    async def guarded(request: Request) -> JSONResponse:
        if request.scope.get("ouroboros_caller"):
            return json_error("this route belongs to the owner of this computer", 403, code="peer_route_forbidden")
        if not win_hosting.supported():
            if request.method == "GET":
                return JSONResponse({"supported": False}, headers=_NO_STORE)
            return json_error("Windows hosting is available only on Windows", 501, code="windows_hosting_unsupported")
        try:
            return await endpoint(request)
        except HostingError as exc:
            extra = {"reason": exc.reason} if exc.reason else {}
            return json_error(exc.message, exc.status, code=exc.code, **extra)

    return guarded


async def _body(request: Request, allowed: dict[str, type]) -> dict:
    """The JSON object body holding only ``allowed`` keys of their types (an empty body is ``{}``)."""
    body = await request_json_or(request, {})
    if not isinstance(body, dict) or not set(body) <= set(allowed) or any(
            not isinstance(body[name], kind) or (kind is int and isinstance(body[name], bool))
            for name, kind in allowed.items() if name in body):
        names = ", ".join(f'"{name}"' for name in allowed) or "no fields"
        raise HostingError("invalid_request", f"the request body is a JSON object with {names}", 400)
    return body


def _status_view(root: Any) -> dict:
    view = win_hosting_setup.running_view() or win_hosting.detect(root)
    return {**view, "door": peer_channel.tls_door_status(root), "operation": win_hosting_setup.operation_view()}


@_owner_route
async def api_windows_hosting_status(request: Request) -> JSONResponse:
    view = await run_sync_to_completion(_status_view, request_drive_root(request))
    return JSONResponse(view, headers=_NO_STORE)


def _cli_step(force: bool) -> dict:
    """Install this app's ``ouroboros`` command; a different program already named so stops Enable unless forced."""
    try:
        bundle_root = packaged_cli.resolve_packaged_runtime().bundle_root
    except packaged_cli.PackagedCLIError:
        return {"state": "not_applicable", "code": "source_install"}
    try:
        plan = packaged_cli_install.plan_windows_install(bundle_root, force=force)
        packaged_cli_install.install_windows(plan, force=force)
    except packaged_cli.PackagedCLIError as exc:
        if str(exc).startswith("refusing to overwrite"):
            raise HostingError("cli_foreign", f"{exc}; send force to replace it", 409) from None
        return {"state": "failed", "error": str(exc)}
    except OSError as exc:
        return {"state": "failed", "error": str(exc)}
    return {"state": "installed", "action": str(getattr(plan, "action", ""))}


def _switch_step(status: Callable[[bool], dict], *, settings: bool = False) -> dict:
    """Turn one desktop switch on; a refused or failed write is that step's result, not the whole request's."""
    try:
        if not settings:
            return dict(status(True))
        with settings_document_mutation():
            return dict(status(True))
    except Exception as exc:
        if not isinstance(exc, OSError) and settings_write_refusal(exc) is None:
            raise
        return {"state": "failed", "error": str(exc)}


def _door_step(root: Any) -> dict:
    try:
        status = peer_door.ensure_tls_door_running(root)
    except PeerLinkError as exc:
        return {"state": "failed", "code": exc.code, "error": str(exc)}
    if status.get("listening"):
        return {"state": "listening", "door_port": int(status.get("door_port") or 0)}
    return {"state": "failed", "code": str(status.get("error_code") or "peer_door_not_running"),
            "error": str(status.get("error") or "")}


def _enable(root: Any, enabled: bool, force: bool) -> dict:
    """Each step in order with its own result; nothing done is rolled back when a later step fails."""
    if not enabled:
        win_hosting.set_hosting(root, False)
        peer_door.set_tls_hosting(root, False)
        steps = {"hosting": {"state": "off"}}
    else:
        steps = {"cli": _cli_step(force),
                 "starts_at_sign_in": _switch_step(desktop_autostart.autostart_status),
                 "keeps_running": _switch_step(desktop_autostart.background_status, settings=True)}
        win_hosting.set_hosting(root, True)
        peer_door.set_tls_hosting(root, True)
        steps.update(hosting={"state": "on"}, door=_door_step(root))
    return {**win_hosting.detect(root), "steps": steps}


@_owner_route
async def api_windows_hosting_enable(request: Request) -> JSONResponse:
    body = await _body(request, {"enabled": bool, "force": bool})
    if "enabled" not in body:
        raise HostingError("invalid_request", 'the request body is {"enabled": true|false}', 400)
    root = request_drive_root(request)
    view = await run_sync_to_completion(_enable, root, body["enabled"], body.get("force", False))
    owner_audit(request, "windows_hosting_enable", {"enabled": body["enabled"], "force": body.get("force", False)})
    return JSONResponse(view, headers=_NO_STORE)


def _interfaces(body: dict) -> list[str]:
    """Validate ``interfaces``: at most 64 network profile id strings, matching ``WindowsHostingSetupRequest``."""
    items = body.get("interfaces", [])
    if len(items) > 64 or not all(isinstance(entry, str) and win_hosting.NETWORK_ID.fullmatch(entry) for entry in items):
        raise HostingError("invalid_request",
                           '"interfaces" must be a list of at most 64 network profile id strings', 400)
    return items


@_owner_route
async def api_windows_hosting_setup(request: Request) -> JSONResponse:
    body = await _body(request, {"key": str, "interfaces": list})
    interfaces = _interfaces(body)
    answer = await run_sync_to_completion(win_hosting_setup.start_setup, request_drive_root(request),
                                          key=body.get("key", ""), interfaces=interfaces)
    owner_audit(request, "windows_hosting_setup", {"operation_id": answer["operation_id"]})
    return JSONResponse(answer, status_code=202)


@_owner_route
async def api_windows_hosting_undo(request: Request) -> JSONResponse:
    await _body(request, {})
    op_id = await run_sync_to_completion(win_hosting_setup.start_undo, request_drive_root(request))
    owner_audit(request, "windows_hosting_undo", {"operation_id": op_id})
    return JSONResponse({"operation_id": op_id}, status_code=202)


@_owner_route
async def api_windows_hosting_authorize_key(request: Request) -> JSONResponse:
    body = await _body(request, {"key": str})
    status, answer = await run_sync_to_completion(win_hosting_setup.authorize_key, request_drive_root(request),
                                                  body.get("key", ""))
    owner_audit(request, "windows_hosting_authorize", {"status": status, "operation_id": answer.get("operation_id", "")})
    return JSONResponse(answer, status_code=status)


@_owner_route
async def api_windows_hosting_commands(request: Request) -> JSONResponse:
    body = await _body(request, {"key": str, "interfaces": list})
    interfaces = _interfaces(body)
    answer = await run_sync_to_completion(win_hosting_setup.copy_text, request_drive_root(request),
                                          key=body.get("key", ""), interfaces=interfaces)
    return JSONResponse(answer, headers=_NO_STORE)


def win_hosting_routes() -> list[Route]:
    return [
        Route(f"{PREFIX}/status", endpoint=api_windows_hosting_status, methods=["GET"]),
        Route(f"{PREFIX}/enable", endpoint=api_windows_hosting_enable, methods=["POST"]),
        Route(f"{PREFIX}/setup", endpoint=api_windows_hosting_setup, methods=["POST"]),
        Route(f"{PREFIX}/undo", endpoint=api_windows_hosting_undo, methods=["POST"]),
        Route(f"{PREFIX}/authorize-key", endpoint=api_windows_hosting_authorize_key, methods=["POST"]),
        Route(f"{PREFIX}/commands", endpoint=api_windows_hosting_commands, methods=["POST"]),
    ]
