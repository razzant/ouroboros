"""Browser view arbitration, observation and the owner gateway boundary."""
from types import SimpleNamespace
from unittest.mock import AsyncMock
import asyncio
import json
import multiprocessing
import threading

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ouroboros.gateway import browser_view as gateway
from ouroboros import browser_view_transport as transport
from ouroboros.tools import browser_session, browser_view


def test_local_input_timeout_does_not_claim_the_operation_was_refused(monkeypatch):
    observed = []

    async def delayed_ack(_ctx, _generation, _owner, _viewer, message):
        observed.append(message["op"])
        await asyncio.sleep(10)

    generation = SimpleNamespace(page=object())
    ctx = SimpleNamespace(browser_state=generation, current_chat_id=1)
    monkeypatch.setattr(browser_view, "_contexts", {"task": ctx})
    monkeypatch.setattr(browser_view, "_OPERATION_WAIT", .05)
    monkeypatch.setattr(browser_view, "operate", delayed_ack)
    try:
        assert browser_view.request("task", 1, "viewer", {"op": "input"}) == ({"state": "input_unknown"}, b"")
        assert browser_view.request("task", 1, "viewer", {"op": "frame"}) == ({"state": "busy"}, b"")
        assert observed == ["input", "frame"]
    finally:
        assert browser_session.owner_of(generation).close()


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


@pytest.mark.parametrize("operation", ["frame", "input"])
def test_worker_view_drains_a_late_reply_without_repeating_the_operation(monkeypatch, operation):
    client, worker = multiprocessing.Pipe()
    view = transport.WorkerView(client)
    header_sent = threading.Event()
    release = threading.Event()
    received = []

    def serve():
        with worker:
            received.append(json.loads(worker.recv_bytes())[-1])
            worker.send_bytes(b'{"state":"live","frame":true}')
            header_sent.set()
            if release.wait(5):
                worker.send_bytes(b"old picture")
                received.append(json.loads(worker.recv_bytes())[-1])
                worker.send_bytes(b'{"state":"released"}')

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(transport, "_REPLY_WAIT", .3)
        expected = "input_unknown" if operation == "input" else "busy"
        assert view.request("task", 1, "viewer", {"op": operation}) == ({"state": expected}, b"")
        assert header_sent.is_set()
        assert view.request("task", 1, "viewer", {"op": "input"}) == ({"state": "busy"}, b"")
        release.set()
        monkeypatch.setattr(transport, "_REPLY_WAIT", 3)
        assert view.request("task", 1, "viewer", {"op": "return"}) == ({"state": "released"}, b"")
        assert received == [{"op": operation}, {"op": "return"}]
    finally:
        release.set()
        view.close()
        thread.join(5)


def test_browser_view_checks_frame_and_redirect_facts_after_capture_and_before_input(monkeypatch):
    allowed = True
    change_on_read = False
    checked = []
    subframe = SimpleNamespace(url="http://127.0.0.1/frame")
    keyboard = SimpleNamespace(insert_text=AsyncMock())
    generation = SimpleNamespace(view_navigation=0, document_epoch=1, navigations=[])
    ctx = SimpleNamespace(browser_state=generation)
    owner = browser_session.owner_of(generation)

    async def screenshot(**_kwargs):
        nonlocal allowed
        allowed = False
        return b"discard this"

    async def check(_ctx, _owner, targets):
        checked.append(targets)
        if change_on_read:
            subframe.url = "http://127.0.0.1/changed"
            generation.navigations.append(subframe.url)
        return allowed

    monkeypatch.setattr(browser_view, "authority", lambda _ctx: 0)
    monkeypatch.setattr(browser_view, "navigation_allowed", check)
    generation.page = SimpleNamespace(is_closed=lambda: False, url="http://127.0.0.1/",
                                      frames=[subframe], screenshot=screenshot, keyboard=keyboard)

    def send(**message):
        return owner.run(browser_view.operate(ctx, generation, owner, "viewer", message), active=False)

    try:
        assert send(op="frame") == ({"state": "unavailable"}, b"")
        assert checked == [("http://127.0.0.1/", subframe.url)] * 2
        allowed = True
        address = browser_view.identity(ctx, generation)
        lease = send(op="take", **address)[0]["lease"]
        change_on_read = True
        assert send(op="input", **address, lease=lease, seq=1,
                    event={"kind": "text", "text": "synthetic"}) == ({"state": "stale"}, b"")
        keyboard.insert_text.assert_not_awaited()
    finally:
        assert owner.close()


def test_browser_view_revokes_an_open_network_socket_when_password_changes(monkeypatch):
    from ouroboros import server_auth

    monkeypatch.delenv(server_auth.NETWORK_PASSWORD_KEY, raising=False)
    password = "synthetic-test-password"
    monkeypatch.setattr(server_auth, "get_configured_network_password", lambda: password)
    requests = []

    def worker(_task, _room, _viewer, message):
        requests.append(message["op"])
        return {"state": "unavailable"}, b""

    monkeypatch.setattr(gateway, "worker_request", worker)
    app = server_auth.NetworkAuthGate(Starlette(routes=gateway.browser_view_routes()))
    headers = {"origin": "http://testserver", "x-ouroboros-password": password}
    with TestClient(app, client=("192.0.2.1", 5000)) as client:
        ticket = client.post("/api/owner/browser-view", headers=headers).json()["ticket"]
        with client.websocket_connect("/ws/browser-view", headers=headers) as peer:
            peer.send_json({"ticket": ticket, "task": "test-task", "room": 1})
            assert peer.receive_json() == {"state": "ready"}
            password = "changed-synthetic-password"
            peer.send_json({"op": "frame"})
            with pytest.raises(WebSocketDisconnect) as denied:
                peer.receive_json()
            assert denied.value.code == 4403
    assert requests == ["disconnect"]
