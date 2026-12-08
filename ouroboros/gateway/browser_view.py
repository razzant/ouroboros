"""Owner-only, per-viewer browser preview and input. Only the exact socket can act on its lease."""

from __future__ import annotations

import asyncio
import json
import secrets
import time

import anyio
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from ouroboros.browser_view_transport import MESSAGE_LIMIT
from ouroboros.browser_view_transport import request as worker_request

MAX_CONNECTIONS = 32
_TICKET_LIFETIME = 15
_SOCKET_IDLE = 8
_SOCKET_SEND = 3
_MAX_COMMAND_RATE = .04
_FRAME_INTERVAL = .3
_TICKET_PATH = "/api/owner/browser-view"
_SOCKET_PATH = "/ws/browser-view"


def browser_view_path(path):
    return path in {_TICKET_PATH, _SOCKET_PATH}


def browser_view_routes():
    tickets = {}
    connections = set()
    worker_reads = anyio.CapacityLimiter(8)

    def actor(scope):
        if scope.get("browser_view_owner"):
            return (scope["widget_asset_owner"], scope["widget_asset_epoch"], scope["browser_view_admission"])
        return None

    async def ticket(request: Request):
        owner = actor(request.scope)
        if not owner or not request.headers.get("origin"):
            return JSONResponse({"error": "Owner access required"}, status_code=403)
        now = time.monotonic()
        for token, (expires, _) in tuple(tickets.items()):
            if expires <= now:
                tickets.pop(token)
        if len(tickets) + len(connections) >= MAX_CONNECTIONS:
            return JSONResponse({"error": "Browser views are busy"}, status_code=429)
        token = secrets.token_urlsafe(24)
        tickets[token] = (now + _TICKET_LIFETIME, owner)
        return JSONResponse({"ticket": token}, headers={"Cache-Control": "no-store"})

    async def receive(websocket):
        frame = await asyncio.wait_for(websocket.receive_text(), _SOCKET_IDLE)
        if not isinstance(frame, str) or len(frame.encode()) > MESSAGE_LIMIT // 2:
            raise ValueError
        body = json.loads(frame)
        if not isinstance(body, dict):
            raise ValueError
        return body

    async def socket(websocket: WebSocket):
        owner = actor(websocket.scope)
        if not owner or not websocket.headers.get("origin") or len(connections) >= MAX_CONNECTIONS:
            await websocket.close(code=4403)
            return
        viewer = secrets.token_hex(16)
        connections.add(viewer)
        task = None
        try:
            await asyncio.wait_for(websocket.accept(), _SOCKET_SEND)
            hello = await receive(websocket)
            token, room = hello.get("ticket"), hello.get("room")
            receipt = tickets.pop(token, None) if isinstance(token, str) else None
            if (not receipt or receipt[0] <= time.monotonic() or receipt[1] != owner
                    or type(room) is not int or not await valid(websocket)):
                await close(websocket, 4403)
                return
            from ouroboros.task_results import validate_task_id

            task = validate_task_id(hello.get("task"))
            await send_json(websocket, {"state": "ready"})
            last, last_frame = 0.0, 0.0
            while True:
                message = await receive(websocket)
                if not await valid(websocket):
                    await close(websocket, 4403)
                    return
                now = time.monotonic()
                if message.get("op") == "frame":
                    if now - last_frame < _FRAME_INTERVAL:
                        await send_json(websocket, {"state": "busy"})
                        continue
                    last_frame = now
                if now - last < _MAX_COMMAND_RATE:
                    await asyncio.sleep(_MAX_COMMAND_RATE - (now - last))
                last = time.monotonic()
                reply, frame = await anyio.to_thread.run_sync(worker_request, task, room, viewer, message,
                                                                   limiter=worker_reads)
                if not await valid(websocket):
                    await close(websocket, 4403)
                    return
                await send_json(websocket, {**reply, "frame": bool(frame)})
                if frame:
                    await asyncio.wait_for(websocket.send_bytes(frame), _SOCKET_SEND)
        except WebSocketDisconnect:
            pass
        except (TimeoutError, ValueError, UnicodeError, KeyError):
            await close(websocket, 4400)
        finally:
            connections.discard(viewer)
            if task is not None:
                await anyio.to_thread.run_sync(worker_request, task, room, viewer, {"op": "disconnect"},
                                               limiter=worker_reads)

    return [Route(_TICKET_PATH, ticket, methods=["POST"]), WebSocketRoute(_SOCKET_PATH, socket)]


async def valid(websocket):
    return await asyncio.wait_for(websocket.scope["browser_view_valid"](), _SOCKET_SEND)


async def send_json(websocket, payload):
    await asyncio.wait_for(websocket.send_json(payload), _SOCKET_SEND)


async def close(websocket, code):
    try:
        await asyncio.wait_for(websocket.close(code=code), _SOCKET_SEND)
    except (TimeoutError, WebSocketDisconnect, OSError):
        pass
