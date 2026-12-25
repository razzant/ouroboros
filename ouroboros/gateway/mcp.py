"""HTTP surface for the shared MCP manager used by Settings and ToolRegistry."""

from __future__ import annotations

import asyncio
import logging
from functools import partial
from typing import Any, Dict

from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, Response
from starlette.routing import Route

from ouroboros import config, mcp_catalog
from ouroboros.gateway._helpers import json_error, request_base, request_json_or
from ouroboros.mcp_client import (
    canonical_server_id,
    get_manager,
    raw_server_id,
)
from ouroboros.mcp_discovery import SettingsChanged
from ouroboros.mcp_headers import MCPHeaderPlaceholderUnmatched
from ouroboros.net_transport import ExtraCaBundleError
from ouroboros.oauth_engine import CertificateRefused
from ouroboros.settings_integrity import SettingsDocumentUnknown

log = logging.getLogger(__name__)
load_settings = partial(config.load_settings, strict=True)
_SETTINGS_UNREADABLE = (SettingsDocumentUnknown, config.SettingsIntegrityError)


def _settings_with_token() -> tuple[dict, str]:
    """The effective values and the editor's existing list token from a single saved snapshot."""
    from ouroboros.gateway.owner_settings import SettingsDocumentUnreadable, setting_tokens, settings_read_view

    try:
        settings, document = settings_read_view(strict=True)
    except SettingsDocumentUnreadable as exc:
        raise SettingsDocumentUnknown("MCP settings could not be read") from exc
    return settings, setting_tokens(document, ("MCP_SERVERS",), effective=settings)["MCP_SERVERS"]


def _checked_settings(body: dict) -> dict:
    if "if_unchanged" not in body:
        return load_settings()
    settings, token = _settings_with_token()
    if body["if_unchanged"] != {"MCP_SERVERS": token}:
        raise SettingsChanged()
    return settings


def _settings_changed(exc: SettingsChanged) -> JSONResponse:
    return json_error(str(exc), 409, ok=False, code="MCP_SETTINGS_CHANGED")


def _ensure_configured():
    """Adopt a passive settings observation without starting discovery."""
    manager = get_manager()
    manager.discovery.adopt_saved(load_settings)
    return manager


def _status_with_weights() -> Dict[str, Any]:
    """Keep the status, catalog weights and editor token on the same adopted revision."""
    from ouroboros.tool_connections import catalog_weights

    manager, token = get_manager(), ""

    def read():
        nonlocal token
        settings, token = _settings_with_token()
        return settings

    for _ in range(2):
        try:
            revision = manager.discovery.adopt_saved(read, bind_revision=True)
        except SettingsChanged:
            continue
        payload = manager.status_payload()
        weights = catalog_weights()
        with manager._lock:
            if manager._configuration_revision != revision:
                continue
        for server in payload["servers"]:
            server.update(weights["servers"].get(server["id"], {}))
        return {**payload, "weights": weights["totals"], "server_list_token": token}
    raise SettingsChanged()


async def api_mcp_status(request: Request) -> JSONResponse:
    """GET /api/mcp/status — masked status snapshot for the UI."""
    try:
        return JSONResponse(await asyncio.to_thread(_status_with_weights))
    except SettingsChanged:
        return json_error("MCP settings changed while reading status.", 503)
    except _SETTINGS_UNREADABLE:
        return json_error("Could not read the saved MCP settings.", 503)
    except Exception as exc:
        log.exception("api_mcp_status failed")
        return json_error(f"{type(exc).__name__}: MCP status failed")


async def api_mcp_refresh(request: Request) -> JSONResponse:
    """POST /api/mcp/refresh — refresh one or all servers."""
    try:
        body: Dict[str, Any] = await request_json_or(request, {})
        if not isinstance(body, dict):
            return json_error("request body must be a JSON object", 400)
        server_id = canonical_server_id(body.get("server_id") or "")
        if server_id:
            manager = get_manager()
            _, cfg = await asyncio.to_thread(manager.discovery.adopt_saved, lambda: _checked_settings(body), target=server_id)
            outcome = await asyncio.to_thread(manager.refresh_server, server_id,
                                              expected_identity=mcp_catalog.identity(cfg) if cfg is not None else "")
            return JSONResponse({"server_id": server_id, **outcome})
        if "if_unchanged" in body:
            return json_error("Supply a saved MCP server id for a conditional refresh.", 400, ok=False)
        manager = await asyncio.to_thread(_ensure_configured)
        outcome = await asyncio.to_thread(manager.refresh_all)
        return JSONResponse(outcome)
    except SettingsChanged as exc:
        return _settings_changed(exc)
    except _SETTINGS_UNREADABLE:
        return json_error("Could not read the saved MCP settings.", 503)
    except Exception as exc:
        log.exception("api_mcp_refresh failed")
        return json_error(f"{type(exc).__name__}: MCP refresh failed")


async def _listing_after_sign_in(manager, server_id: str, expected_identity: str, expected_consent: str) -> dict:
    """Report only this catalog operation. The exchange already succeeded and is never retried here."""
    try:
        listing = await asyncio.to_thread(manager.refresh_server, server_id, expected_identity=expected_identity,
                                          expected_consent=expected_consent)
        return {key: listing[key] for key in (
            "ok", "complete", "partial", "retained_previous", "listed_at", "tool_count", "published",
            "publication_error", "not_started", "code", "reason", "signed_in", "error",
        ) if key in listing}
    except Exception:
        log.warning("MCP catalog refresh could not finish after sign-in for %s", server_id)
        return mcp_catalog.refresh_unavailable("Could not confirm the tool catalog after sign-in.",
                                               code="MCP_REFRESH_ERROR")


async def api_mcp_sign_in(request: Request) -> JSONResponse:
    """POST /api/mcp/sign-in — one step of a remote server's sign-in (``mcp_oauth``); ``complete`` lists it."""
    from ouroboros import mcp_oauth

    body = await request_json_or(request, None)
    if not isinstance(body, dict) or body.get("action") not in ("begin", "complete", "sign_out"):
        return json_error("supply action begin, complete or sign_out", 400)
    try:
        action = body["action"]
        if action == "complete":
            returned = mcp_oauth.parse_return(body["returned_url"]) if body.get("returned_url") else body
            state = str(returned.get("state") or "")
            server_id = mcp_oauth.server_of(state)
            if "server_id" in body and (not isinstance(body["server_id"], str)
                                        or canonical_server_id(body["server_id"]) != server_id):
                return json_error("not a sign-in return for this MCP server", 400)
        else:
            server_id = canonical_server_id(body.get("server_id") or "")
    except ValueError as exc:
        return json_error(str(exc), 400)
    manager = get_manager()
    try:
        _, cfg = await asyncio.to_thread(manager.discovery.adopt_saved, lambda: _checked_settings(body), target=server_id)
    except SettingsChanged as exc:
        return _settings_changed(exc)
    except _SETTINGS_UNREADABLE:
        return json_error("Could not read the saved MCP settings.", 503)
    if cfg is None or not mcp_oauth.applies(cfg):
        return json_error(f"no remote MCP server {server_id!r} that signs in", 404)

    def run(step):  # its own loop on a worker thread: the sign-in's file lock never blocks this one
        return asyncio.to_thread(asyncio.run, step)

    try:
        if action == "begin":
            result = await run(mcp_oauth.begin(cfg, return_base=request_base(request),
                                               client_id=str(body.get("client_id") or ""),
                                               client_secret=str(body.get("client_secret") or "")))
        elif action == "complete":
            expected_identity = mcp_catalog.identity(cfg)
            result, consent = await run(mcp_oauth.complete(
                cfg, state=state, code=str(returned.get("code") or ""), iss=returned.get("iss"),
                error=str(returned.get("error") or ""), error_description=str(returned.get("error_description") or "")))
            result["listing"] = await _listing_after_sign_in(manager, cfg.id, expected_identity, consent)
        else:
            result = await run(mcp_oauth.sign_out(cfg))
        return JSONResponse({"ok": True, **result})
    except mcp_oauth.MCPAuthRequired as exc:
        return JSONResponse({"ok": False, "server": cfg.id, "code": exc.code, "reason": exc.reason,
                             **({"redirect_uri": exc.redirect_uri} if exc.redirect_uri else {}),
                             "error": exc.detail or exc.reason})
    except mcp_oauth.StaleRequest as exc:
        return json_error(str(exc), 409, ok=False, code=exc.code)
    except _SETTINGS_UNREADABLE:
        return json_error("Could not read the saved MCP settings.", 503)
    except (ExtraCaBundleError, CertificateRefused) as exc:  # stopped here before anything changed at the provider
        words, detail = mcp_oauth.not_sent(exc)  # fixed words; the path, host and OpenSSL's text stay in ``detail``
        return JSONResponse({"ok": False, "server": cfg.id, "code": "MCP_UNAVAILABLE", "reason": mcp_oauth.NOT_SENT,
                             "error": words, "detail": detail})
    except Exception as exc:
        log.exception("api_mcp_sign_in failed")
        return json_error(f"{type(exc).__name__}: MCP sign-in failed")


async def api_mcp_test(request: Request) -> JSONResponse:
    """Probe a saved row or an edited candidate with the same URL rehydration as Settings."""
    from ouroboros.gateway.secret_rows import MCPSecretIdentityAmbiguous, rehydrate_mcp_servers as _rehydrate_mcp_servers_payload

    try:
        body: Dict[str, Any] = await request_json_or(request, {})
        if not isinstance(body, dict):
            return json_error("request body must be a JSON object", 400)
        manager = get_manager()
        server_id = canonical_server_id(body.get("server_id") or "")
        if not server_id and "if_unchanged" in body:
            return json_error("Supply a saved MCP server id for a conditional Test.", 400, ok=False)
        reader = (lambda: _checked_settings(body)) if server_id else load_settings
        settings, _ = await asyncio.to_thread(manager.discovery.adopt_saved, reader, target=server_id)
        if server_id:
            servers = settings.get("MCP_SERVERS") or []
            # The loader's identity (id, slug or name), so a saved server without an
            # explicit id is found; several claimants never lend one of their secrets.
            matches = [dict(entry) for entry in servers if raw_server_id(entry) == server_id]
            if len(matches) > 1:
                return JSONResponse(
                    {"ok": False, "code": "MCP_ID_AMBIGUOUS",
                     "error": f"{len(matches)} saved servers resolve to server id {server_id!r}"},
                    status_code=409,
                )
            if not matches:
                return JSONResponse(
                    {"ok": False, "error": f"server id {server_id!r} not found"},
                    status_code=404,
                )
            target: Dict[str, Any] = matches[0]
            candidate = body.get("server")
            if isinstance(candidate, dict):
                # Use the edited candidate, but rehydrate masked token
                # values from the saved config. The caller can also omit
                # auth_token entirely to intentionally test without auth.
                probe = _rehydrate_mcp_servers_payload([candidate], [target])[0]
                target = probe
            outcome = await asyncio.to_thread(manager.test_server, target, settings=settings, saved="server" not in body)
            return JSONResponse(outcome)
        candidate = body.get("server")
        if not isinstance(candidate, dict):
            return JSONResponse(
                {"ok": False, "error": "request body must include `server` (object) or `server_id` (string)"},
                status_code=400,
            )
        # Without a selected saved server, URL masks cannot identify credentials.
        candidate = _rehydrate_mcp_servers_payload([candidate], [])[0]
        outcome = await asyncio.to_thread(manager.test_server, candidate, settings=settings)
        return JSONResponse(outcome)
    except (MCPHeaderPlaceholderUnmatched, MCPSecretIdentityAmbiguous) as exc:
        return JSONResponse({"ok": False, "code": exc.code, "error": str(exc)}, status_code=409)
    except SettingsChanged as exc:
        return _settings_changed(exc)
    except _SETTINGS_UNREADABLE:
        return json_error("Could not read the saved MCP settings.", 503)
    except Exception as exc:
        log.exception("api_mcp_test failed")
        return json_error(f"{type(exc).__name__}: MCP test failed")


async def api_mcp_import_preview(request: Request) -> JSONResponse:
    """Translate pasted client JSON into draft patches; no settings or transport I/O.

    ``servers`` is the draft's matching metadata (``MCPImportDraftServer``):
    identities, transports and header names, never header values or addresses.
    """
    from ouroboros.gateway.mcp_import_contracts import MCPImportPreviewRequest
    from ouroboros.gateway.schema import validate_ingress
    from ouroboros.mcp_import import preview_import

    headers = {"Cache-Control": "no-store"}
    body = await request_json_or(request, None)
    # Executable gateway ABI: the derived request schema is the ingress gate.
    schema_errors = validate_ingress(body, MCPImportPreviewRequest)
    if schema_errors:
        return JSONResponse({"ok": False, "error": f"Supply text and a servers list: {schema_errors[0]}.",
                             "entries": []}, status_code=400, headers=headers)
    return JSONResponse(preview_import(body["text"], body["servers"]), headers=headers)


async def api_mcp_client_document(_request: Request) -> Response:
    """GET /auth/mcp-client.json — this server's client ID metadata document for MCP sign-ins, public like the
    rest of ``/auth/`` (an authorization server fetches it); 404 while ``OUROBOROS_MCP_PUBLIC_BASE`` names no usable
    origin. Its contents come from that setting alone, never from the request."""
    from ouroboros import mcp_oauth

    base = mcp_oauth.public_base()
    if not base:
        return PlainTextResponse("Not Found", status_code=404)
    return JSONResponse(mcp_oauth.client_document(base))


def mcp_routes() -> list[Route]:
    """The MCP family: saved status and refresh, a remote server's sign-in and its client document, the draft Test
    and the import preview."""
    return [
        Route("/api/mcp/status", endpoint=api_mcp_status, methods=["GET"]),
        Route("/api/mcp/refresh", endpoint=api_mcp_refresh, methods=["POST"]),
        Route("/api/mcp/sign-in", endpoint=api_mcp_sign_in, methods=["POST"]),
        Route("/auth/mcp-client.json", endpoint=api_mcp_client_document, methods=["GET"]),
        Route("/api/mcp/test", endpoint=api_mcp_test, methods=["POST"]),
        Route("/api/mcp/import/preview", endpoint=api_mcp_import_preview, methods=["POST"]),
    ]
