"""Gateway HTTP endpoints for route observation and standing provider-preference recovery.

- ``GET /api/route-observation``: same bounded, redacted backend as ``inspect_route``,
  giving the UI, headless CLI/API clients, and owners on tool-less local routes read-only
  visibility into active serving controls, OpenRouter endpoint claims, empirical usage
  ledger stats, and conditional cold/warm counterfactuals.
- ``DELETE /api/route-preferences``: authenticated recovery control that clears Ouroboros's
  saved standing preference for one route (``?route=<exact>`` or JSON ``{"route": "..."}``)
  or all routes (``?route=*`` or JSON ``{"route": "*"}``), returning 400 on a missing or
  malformed selector without altering owner ``Settings``. "All" also starts a store nobody can
  read anew; one route of it is refused (409).
"""

from __future__ import annotations

import asyncio
import logging
import pathlib
from typing import Any, Dict, List

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

log = logging.getLogger(__name__)
_VALID_PERIODS = frozenset({"24h", "7d", "30d"})


def _parse_bool(raw: Any) -> bool:
    return str(raw or "").strip().lower() in {"1", "true", "yes", "on"}


def make_route_observation_endpoint(data_dir: pathlib.Path):
    def _observe(route: str, subagent_id: str, role: str, period: str, refresh_catalog: bool) -> JSONResponse:
        if period not in _VALID_PERIODS:
            return JSONResponse(
                {"error": f"period must be one of: {', '.join(sorted(_VALID_PERIODS))}", "error_code": "unknown_period"},
                status_code=400,
            )
        try:
            from ouroboros.route_inspection import inspect_route
            from ouroboros.subagent_runtime import SubagentSelectionError

            payload = inspect_route(
                route=route,
                subagent_id=subagent_id,
                role=role,
                period=period,
                refresh_catalog=refresh_catalog,
                drive_root=data_dir,
            )
            return JSONResponse(payload)
        except (ValueError, SubagentSelectionError) as exc:
            return JSONResponse({"error": str(exc), "error_code": "invalid_route_observation_request"}, status_code=400)
        except Exception as exc:
            log.exception("Route observation failed")
            return JSONResponse({"error": str(exc), "error_code": "route_observation_unavailable"}, status_code=500)

    async def api_route_observation(request: Request) -> JSONResponse:
        params = getattr(request, "query_params", None) or {}
        return await asyncio.to_thread(
            _observe,
            str(params.get("route") or "").strip(),
            str(params.get("subagent_id") or "").strip(),
            str(params.get("role") or "").strip(),
            str(params.get("period") or "24h").strip().lower(),
            _parse_bool(params.get("refresh_catalog")),
        )

    return api_route_observation


def make_route_preferences_delete_endpoint(data_dir: pathlib.Path):
    def _clear(route: str) -> JSONResponse:
        from ouroboros.openrouter_routing import RouteOptionsError
        from ouroboros.serving_preferences import UNREADABLE, clear_serving_preference, list_serving_preferences_view

        try:
            outcome = clear_serving_preference(route, drive_root=data_dir)
        except RouteOptionsError as exc:
            status = 409 if exc.code in ("settings_pinned", UNREADABLE) else 400
            return JSONResponse({"error": exc.message, "error_code": exc.code}, status_code=status)
        except Exception as exc:
            log.exception("Failed to clear standing route preference")
            return JSONResponse({"error": str(exc), "error_code": "route_preferences_clear_failed"}, status_code=500)

        remaining: List[Dict[str, Any]] = list_serving_preferences_view(drive_root=data_dir)
        try:
            from ouroboros.gateway.ws import broadcast_ws_sync

            broadcast_ws_sync({"type": "ui_preferences_changed", "keys": ["route_preferences"]})
        except Exception:
            pass
        return JSONResponse({
            "ok": True,
            "cleared": bool(outcome.get("cleared")),
            "route": str(outcome.get("route") or route or "*"),
            "route_preferences": remaining,
            "note": "Cleared Ouroboros's saved provider preference; your Settings remain unchanged.",
        })

    async def api_route_preferences_delete(request: Request) -> JSONResponse:
        params = getattr(request, "query_params", None) or {}
        route = str(params.get("route") or "").strip()
        if not route:
            raw_body = b""
            body_fn = getattr(request, "body", None)
            if callable(body_fn):
                raw_body = await body_fn()
            if raw_body and raw_body.strip():
                try:
                    import json as _json

                    parsed = _json.loads(raw_body.decode("utf-8"))
                except Exception:
                    return JSONResponse(
                        {"error": "Request body must be valid JSON object with 'route' (or pass ?route=<route>|*).",
                         "error_code": "invalid_route_selector"},
                        status_code=400,
                    )
                if not isinstance(parsed, dict) or not isinstance(parsed.get("route"), str) or not parsed["route"].strip():
                    return JSONResponse(
                        {"error": "JSON body must contain a non-empty string 'route' (use '*' to clear all).",
                         "error_code": "invalid_route_selector"},
                        status_code=400,
                    )
                route = parsed["route"].strip()
            else:
                return JSONResponse(
                    {"error": "Specify ?route=<route> (or ?route=* to clear all standing preferences).",
                     "error_code": "missing_route_selector"},
                    status_code=400,
                )
        if route == "*":
            route = ""
        return await asyncio.to_thread(_clear, route)

    return api_route_preferences_delete


def route_preferences_routes(data_dir: pathlib.Path) -> List[Route]:
    return [
        Route("/api/route-observation", endpoint=make_route_observation_endpoint(data_dir), methods=["GET"]),
        Route("/api/route-preferences", endpoint=make_route_preferences_delete_endpoint(data_dir), methods=["DELETE"]),
    ]
