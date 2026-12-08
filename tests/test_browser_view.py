"""Browser view arbitration, observation and the owner gateway boundary."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ouroboros.gateway import browser_view as gateway
from ouroboros.tools import browser_session, browser_view


def test_observation_is_passive_and_owner_lease_serializes_agent_and_input(monkeypatch):
    monkeypatch.setattr(browser_view, "navigation_allowed", AsyncMock(return_value=True))
    allow = [0]
    monkeypatch.setattr(browser_view, "authority", lambda _ctx: allow[0])
    generation = SimpleNamespace(view_navigation=0, document_epoch=1)
    ctx = SimpleNamespace(browser_state=generation)
    owner = browser_session.owner_of(generation)

    async def screenshot(**_kwargs):
        assert owner.commands == 0
        return b"jpeg"

    keyboard = SimpleNamespace(insert_text=AsyncMock())
    generation.page = SimpleNamespace(is_closed=lambda: False, screenshot=screenshot, keyboard=keyboard)

    def send(viewer, **message):
        return owner.run(browser_view.operate(ctx, generation, owner, viewer, message), active=False)

    try:
        shown, jpeg = send("first", op="frame")
        assert jpeg == b"jpeg"
        address = {key: shown[key] for key in ("generation", "document", "navigation")}
        with browser_view.agent_call(ctx) as admitted:
            assert admitted
            assert send("first", op="take", **address)[0]["state"] == "busy"
        taken, _ = send("first", op="take", **address)
        assert taken["state"] == "taken"
        command = {**address, "op": "input", "lease": taken["lease"], "seq": 1,
                   "event": {"kind": "text", "text": "first"}}
        with browser_view.agent_call(ctx) as admitted:
            assert not admitted
        assert send("other", op="frame")[0]["lease"] == ""
        assert send("other", **command)[0]["state"] == "stale"
        assert send("first", **command)[0]["state"] == "accepted"
        assert send("first", **command)[0]["state"] == "stale"
        generation.view_navigation += 1
        assert send("first", **{**command, "seq": 2})[0]["state"] == "stale"
        assert send("first", op="return", lease=taken["lease"], **address)[0]["state"] == "released"
        with browser_view.agent_call(ctx) as admitted:
            assert admitted
        shown, _ = send("first", op="frame")
        fresh = {key: shown[key] for key in address}
        retaken, _ = send("first", op="take", **fresh)
        assert retaken["lease"] != taken["lease"]
        assert send("first", **{**command, **fresh, "seq": 2})[0]["state"] == "stale"
        allow[0] = 1  # a Pause and Resume can both occur before the next request
        assert send("first", **{**command, **fresh, "lease": retaken["lease"], "seq": 2})[0]["state"] == "stale"
        allow[0] = None
        assert send("first", op="frame") == ({"state": "unavailable"}, b"")
        keyboard.insert_text.assert_awaited_once_with("first")

        async def changed(**_kwargs):
            generation.document_epoch += 1
            return b"stale picture"

        allow[0] = 2
        generation.page.screenshot = changed
        assert send("first", op="frame") == ({"state": "stale"}, b"")
        ctx.browser_state = SimpleNamespace(page=None)
        assert send("first", op="frame") == ({"state": "unavailable"}, b"")
    finally:
        assert owner.close()


def test_gateway_has_no_ticket_for_foreign_or_uncredentialled_network_client(monkeypatch):
    from ouroboros import server_auth

    monkeypatch.setattr(server_auth, "get_configured_network_password", lambda: "")
    app = server_auth.NetworkAuthGate(Starlette(routes=gateway.browser_view_routes()))
    same_origin = {"origin": "http://testserver"}
    with TestClient(app, client=("192.0.2.1", 5000)) as client:
        assert client.post("/api/owner/browser-view", headers=same_origin).status_code == 403
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/browser-view", headers=same_origin):
                pass
    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        assert client.post("/api/owner/browser-view").status_code == 403
        assert client.post("/api/owner/browser-view", headers={"origin": "https://foreign.invalid"}).status_code == 403
        issued = client.post("/api/owner/browser-view", headers=same_origin)
        assert issued.status_code == 200 and issued.headers["cache-control"] == "no-store"
        payload = {"ticket": issued.json()["ticket"], "task": "test-task", "room": 1}
        with client.websocket_connect("/ws/browser-view", headers=same_origin) as peer:
            peer.send_json(payload)
            assert peer.receive_json() == {"state": "ready"}
        with pytest.raises(WebSocketDisconnect) as denied:
            with client.websocket_connect("/ws/browser-view", headers=same_origin) as peer:
                peer.send_json(payload)
                peer.receive_json()
        assert denied.value.code == 4403
