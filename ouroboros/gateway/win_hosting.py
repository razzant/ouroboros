"""Windows hosting endpoints under ``/api/windows-hosting/``: readiness, the hosting switch, Setup, Undo, one pasted
key, removing one, the Copy commands and the owner's approval preview of a change (passkeys:
``gateway/win_hosting_passkeys``).

Transport and composition only. Detection, the state file and key rules live in ``ouroboros.win_hosting``, the
elevated steps in ``ouroboros.win_hosting_setup``; the TLS letters door (``peer_door``, ``peer_channel``), which those
core modules may not import, is composed here. Every route is mounted on every platform: off Windows the status
answers ``{"supported": false}`` and every POST 501 ``windows_hosting_unsupported``. They are owner routes; a request
that a peer rule admitted (``scope["ouroboros_caller"]``) is refused before any handler runs. A press that changes the
computer names the preview the owner approved (``approval``; ``win_hosting_consent``): it is refused before it reads
or changes anything unless that preview is approved, and the approval is used once, right before the first effect.
Status, the preview and Copy commands are passive.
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
    win_hosting_consent,
    win_hosting_keys,
    win_hosting_passkeys,
    win_hosting_setup,
)
from ouroboros.gateway._helpers import json_error, request_drive_root, request_json_or, run_sync_to_completion
from ouroboros.gateway.owner_settings import owner_audit, settings_document_mutation, settings_write_refusal
from ouroboros.peer_link_store import PeerLinkError, read_registry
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


def _fields(body: Any, allowed: dict[str, type]) -> dict:
    """``body`` as a JSON object holding only ``allowed`` keys of their types."""
    if not isinstance(body, dict) or not set(body) <= set(allowed) or any(
            not isinstance(body[name], kind) or (kind is int and isinstance(body[name], bool))
            for name, kind in allowed.items() if name in body):
        names = ", ".join(f'"{name}"' for name in allowed) or "no fields"
        raise HostingError("invalid_request", f"the request body is a JSON object with {names}", 400)
    return body


async def _body(request: Request, allowed: dict[str, type]) -> dict:
    """The JSON object body holding only ``allowed`` keys of their types (an empty body is ``{}``)."""
    return _fields(await request_json_or(request, {}), allowed)


# Each change's own fields; its preview names the same ones beside ``operation``, its press beside ``approval``.
_FIELDS = {"enable": {"enabled": bool, "force": bool}, "setup": {"key": str, "interfaces": list}, "undo": {},
           "authorize_key": {"key": str}, "revoke_key": {"sha": str}, "add_passkey": {"pending": str},
           "remove_passkey": {"id": str}}


def _request(operation: str, body: dict) -> dict:
    """The change a body asks for, in the one form its preview and its press compare."""
    if operation == "enable":
        if "enabled" not in body:
            raise HostingError("invalid_request", 'the request body is {"enabled": true|false}', 400)
        return {"enabled": body["enabled"], "force": body.get("force", False)}
    if operation == "setup":
        return {"key": body.get("key", ""), "interfaces": _interfaces(body)}
    if operation in ("revoke_key", "add_passkey"):
        name = next(iter(_FIELDS[operation]))
        if not body.get(name):
            raise HostingError("invalid_request", f'the request body names "{name}"', 400)
        return {name: body[name]}
    if operation == "remove_passkey":
        return {"id": body.get("id", "")}  # empty: every passkey
    return {"key": body.get("key", "")} if operation == "authorize_key" else {}


def linked_computers(root: Any) -> list[dict]:
    """Every live Circles link of this installation by its label; removing a key leaves them to Circles."""
    try:
        links = read_registry(root)["links"]
    except PeerLinkError:
        return [{"label": "the list of linked computers could not be read", "link_id": ""}]
    return [{"label": str(row.get("peer_label") or ""), "link_id": link_id}
            for link_id, row in sorted(links.items()) if isinstance(row, dict) and not row.get("revoked_at")]


def _subject(root: Any, operation: str, request: dict) -> dict:
    if operation == "revoke_key":
        return win_hosting_keys.subject(root, request["sha"], links=linked_computers(root))
    if operation == "add_passkey":
        return win_hosting_passkeys.add_subject(root, request["pending"])
    if operation == "remove_passkey":
        return win_hosting_passkeys.remove_subject(root, request["id"])
    if operation != "enable":
        return win_hosting_setup.subject(root, operation, **request)
    return {"kind": "enable", "installation": str(root), "account": win_hosting.read_account(),
            "enabled": request["enabled"], "force": request["force"], "hosting": win_hosting.hosting_enabled(root)}


async def _press(request: Request, operation: str) -> tuple[dict, Callable[[dict], None]]:
    """A press's change and its one-use ``consent``; refused (403/409) before anything is read unless approved."""
    body = await _body(request, {**_FIELDS[operation], "approval": str})
    approval = body.pop("approval", "")
    change = _request(operation, body)
    win_hosting_consent.require(approval, operation, change)
    return change, win_hosting_consent.consumer(approval, operation, change)


def _status_view(root: Any) -> dict:
    view = win_hosting_setup.running_view() or win_hosting.detect(root)
    return {**view, "door": peer_channel.tls_door_status(root), "operation": win_hosting_setup.operation_view(),
            "managed_keys": win_hosting_keys.managed_keys(
                root, admin=bool((view.get("account") or {}).get("is_admin_target")))}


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


def _hosting_step(root: Any, on: bool) -> dict:
    """Persist the switch; a state file that could not be read stays as it is (its receipt with it) and this step
    fails: nothing is saved, so a switch that file holds counts again once it reads (unread, it reads as off)."""
    try:
        win_hosting.set_hosting(root, on)
    except OSError as exc:
        return {"state": "failed", "error": str(exc)}
    return {"state": "on" if on else "off"}


def _enable(root: Any, change: dict, consent: Callable[[dict], None]) -> dict:
    """Each step in order with its own result; nothing done is rolled back when a later step fails."""
    consent(_subject(root, "enable", change))
    if not change["enabled"]:
        steps = {"hosting": _hosting_step(root, False)}
        peer_door.set_tls_hosting(root, False)
    else:
        steps = {"cli": _cli_step(change["force"]),
                 "starts_at_sign_in": _switch_step(desktop_autostart.autostart_status),
                 "keeps_running": _switch_step(desktop_autostart.background_status, settings=True),
                 "hosting": _hosting_step(root, True)}
        if steps["hosting"]["state"] == "on":
            peer_door.set_tls_hosting(root, True)
            steps["door"] = _door_step(root)
    return {**win_hosting.detect(root), "steps": steps}


@_owner_route
async def api_windows_hosting_enable(request: Request) -> JSONResponse:
    change, consent = await _press(request, "enable")
    view = await run_sync_to_completion(_enable, request_drive_root(request), change, consent)
    owner_audit(request, "windows_hosting_enable", change)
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
    change, consent = await _press(request, "setup")
    answer = await run_sync_to_completion(win_hosting_setup.start_setup, request_drive_root(request), **change,
                                          consent=consent)
    owner_audit(request, "windows_hosting_setup", {"operation_id": answer["operation_id"]})
    return JSONResponse(answer, status_code=202)


@_owner_route
async def api_windows_hosting_undo(request: Request) -> JSONResponse:
    _, consent = await _press(request, "undo")
    op_id = await run_sync_to_completion(win_hosting_setup.start_undo, request_drive_root(request), consent=consent)
    owner_audit(request, "windows_hosting_undo", {"operation_id": op_id})
    return JSONResponse({"operation_id": op_id}, status_code=202)


@_owner_route
async def api_windows_hosting_authorize_key(request: Request) -> JSONResponse:
    change, consent = await _press(request, "authorize_key")
    status, answer = await run_sync_to_completion(win_hosting_setup.authorize_key, request_drive_root(request),
                                                  change["key"], consent=consent)
    owner_audit(request, "windows_hosting_authorize", {"status": status, "operation_id": answer.get("operation_id", "")})
    return JSONResponse(answer, status_code=status)


@_owner_route
async def api_windows_hosting_revoke_key(request: Request) -> JSONResponse:
    """Remove one key Ouroboros added to this account's own key file; nothing else changes."""
    change, consent = await _press(request, "revoke_key")
    root = request_drive_root(request)
    answer = await run_sync_to_completion(lambda: win_hosting_keys.revoke_key(
        root, change["sha"], links=linked_computers(root), consent=consent))
    owner_audit(request, "windows_hosting_revoke_key", {"fingerprint": answer["removed"]})
    return JSONResponse(answer, headers=_NO_STORE)


@_owner_route
async def api_windows_hosting_preview(request: Request) -> JSONResponse:
    """Open the owner's approval preview of one change; nothing on the computer changes."""
    raw = await request_json_or(request, {})
    operation = raw.get("operation") if isinstance(raw, dict) else None
    if operation not in _FIELDS:
        raise HostingError("invalid_request", '"operation" is one of ' + ", ".join(f'"{name}"' for name in _FIELDS), 400)
    change = _request(operation, _fields({k: v for k, v in raw.items() if k != "operation"}, _FIELDS[operation]))
    subject = await run_sync_to_completion(_subject, request_drive_root(request), operation, change)
    return JSONResponse(win_hosting_consent.open_preview(operation, change, subject), headers=_NO_STORE)


@_owner_route
async def api_windows_hosting_preview_read(request: Request) -> JSONResponse:
    return JSONResponse(win_hosting_consent.read_preview(request.path_params["preview_id"]), headers=_NO_STORE)


@_owner_route
async def api_windows_hosting_commands(request: Request) -> JSONResponse:
    body = await _body(request, {"key": str, "interfaces": list})
    interfaces = _interfaces(body)
    answer = await run_sync_to_completion(win_hosting_setup.copy_text, request_drive_root(request),
                                          key=body.get("key", ""), interfaces=interfaces)
    return JSONResponse(answer, headers=_NO_STORE)


def win_hosting_routes() -> list[Route]:
    from ouroboros.gateway.win_hosting_passkeys import passkey_routes

    return [
        Route(f"{PREFIX}/status", endpoint=api_windows_hosting_status, methods=["GET"]),
        Route(f"{PREFIX}/enable", endpoint=api_windows_hosting_enable, methods=["POST"]),
        Route(f"{PREFIX}/setup", endpoint=api_windows_hosting_setup, methods=["POST"]),
        Route(f"{PREFIX}/undo", endpoint=api_windows_hosting_undo, methods=["POST"]),
        Route(f"{PREFIX}/authorize-key", endpoint=api_windows_hosting_authorize_key, methods=["POST"]),
        Route(f"{PREFIX}/revoke-key", endpoint=api_windows_hosting_revoke_key, methods=["POST"]),
        Route(f"{PREFIX}/commands", endpoint=api_windows_hosting_commands, methods=["POST"]),
        Route(f"{PREFIX}/preview", endpoint=api_windows_hosting_preview, methods=["POST"]),
        Route(f"{PREFIX}/preview/{{preview_id}}", endpoint=api_windows_hosting_preview_read, methods=["GET"]),
        *passkey_routes(),
    ]
