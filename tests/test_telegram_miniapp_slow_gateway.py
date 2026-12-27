"""#6563: a slow local observer must still move the private menu after restart."""

import asyncio
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from tests._telegram_menu_remote import NEW_URL, OLD_URL, Bots, web_app


def test_restart_verifies_slow_gateway_before_menu_write_retry_and_health(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "skills" / "telegram" / "scripts"))
    import companion

    settings = tmp_path / "settings.json"
    settings.write_text('{"TELEGRAM_CHAT_ID":"12345"}', encoding="utf-8")
    observer = companion.TelegramSettingsObserver(tmp_path, 8765)
    status = companion.RuntimeStatus(tmp_path, cloudflared_version=companion.CLOUDFLARED_VERSION)
    sidecar = companion.TelegramProxySidecar(
        "fixture", 12345, 8765, seams=companion.SidecarSeams(exposure_guard=lambda: observer.safe_for_exposure(12345))
    )
    gateway = httpx.ASGITransport(app=sidecar)
    original = {"type": "commands"}
    telegram = Bots({"fixture": 99}, {(99, 12345): original})
    host, address = httpx.URL(NEW_URL).host, "104.16.230.132"
    events = []
    probe_starts = []
    ready_at = None
    transition = status.transition

    def observe_transition(*args, **kwargs):
        nonlocal ready_at
        transition(*args, **kwargs)
        if ready_at is not None:
            assert status.state == "ready", status.reason_code
        elif status.state == "ready":
            loop = asyncio.get_running_loop()
            ready_at = loop.time()
            # Allow the 45s check, both slow requests and another monitor tick before switching off.
            loop.call_later(
                65, settings.write_text, '{"TELEGRAM_CHAT_ID":"12345","TELEGRAM_MINIAPP_ENABLED":"off"}', "utf-8"
            )

    monkeypatch.setattr(status, "transition", observe_transition)

    async def respond(request: httpx.Request) -> httpx.Response:
        if request.url.host == "telegram.test":
            if json.loads(request.content).get("menu_button") == web_app(NEW_URL):
                if "failed set" not in events:
                    events.append("failed set")
                    raise httpx.ConnectError("Telegram unreachable", request=request)
                events.append("set")
            if request.url.path.endswith("/getChatMenuButton") and telegram.buttons[99, 12345] == web_app(NEW_URL):
                events.append("readback")
            return telegram.handler(request)
        if request.url.host == "127.0.0.1":
            assert request.url.path == "/api/health"
            return httpx.Response(200, json={"status": "ok"})
        assert request.url.scheme == "https"
        if request.url.host == host:
            assert status.state != "degraded", (status.reason_code, telegram.buttons, events)
            probe_starts.append(asyncio.get_running_loop().time())
            assert request.extensions["timeout"]["connect"] == 4
            try:
                await asyncio.sleep(6)  # Pending DNS, cancelled by the outer deadline.
            except asyncio.CancelledError:
                events.append("cancelled DNS")
                raise
            pytest.fail("the quick probe outlived the slow lookup")
        if request.url.host == "1.1.1.1":
            assert request.url.params["name"] == host and request.url.params["type"] == "A"
            events.append("DoH")
            question = {"name": host, "type": 1}
            return httpx.Response(200, headers={"Content-Type": "application/dns-json"}, json={
                "Status": 0, "TC": False, "Question": [question], "Answer": [{**question, "data": address}],
            })
        assert request.url.host == address
        assert request.headers["host"] == request.extensions["sni_hostname"] == host
        assert request.extensions["timeout"]["connect"] >= 6  # MockTransport ignores HTTPX timeouts.
        await asyncio.sleep(6)
        response = await gateway.handle_async_request(request)
        assert response.headers["X-Ouroboros-Telegram-Gateway"] == "1"
        events.append("marker")
        return response

    monkeypatch.setattr(httpx, "AsyncClient", partial(httpx.AsyncClient, transport=httpx.MockTransport(respond)))
    monkeypatch.setattr(companion, "ensure_cloudflared", AsyncMock(side_effect=AssertionError("unexpected rotation")))

    async def scenario():
        manager = partial(companion.TelegramMenuManager, "fixture", 12345, tmp_path, api_root="https://telegram.test")
        old = manager()
        await old.verify_private_owner()
        assert await old.install(OLD_URL)
        menu = manager()  # Restart with only the on-disk ledger and Telegram's existing button.
        await menu.verify_private_owner()
        tunnel = SimpleNamespace(returncode=None, start=AsyncMock(), wait_url=AsyncMock(return_value=NEW_URL),
                                 wait=asyncio.Event().wait, stop=AsyncMock())
        monkeypatch.setattr(companion, "QuickTunnel", lambda *_: tunnel)
        loop = asyncio.get_running_loop()
        now = loop.time()
        monkeypatch.setattr(loop, "time", lambda: now)

        async def tick():
            # Keep the server task alive and advance real asyncio deadlines without wall-clock sleeps.
            nonlocal now
            while True:
                now += 0.05
                await asyncio.sleep(0)

        server = asyncio.create_task(tick())
        context = companion._GenerationContext(
            menu, observer, 12345, "Ouroboros", 8765, status, asyncio.Event(), server, sidecar=sidecar
        )
        try:
            run = companion._run_tunnel_generations(tmp_path / "cloudflared", tmp_path, 45678, context)
            assert await asyncio.wait_for(run, timeout=120) is companion._GenerationResult.DISABLED
        finally:
            server.cancel()
            await asyncio.gather(server, return_exceptions=True)
            await sidecar.aclose()

        probe = ["cancelled DNS", "DoH", "marker"]
        assert events == probe + ["failed set"] + probe + ["set", "readback"] + probe
        assert ready_at is not None
        assert 45 <= probe_starts[-1] - ready_at < 48  # 2s monitor tick plus scheduling
        assert status.state == "ready"
        assert telegram.buttons[99, 12345] == web_app(NEW_URL)
        ledger = json.loads(menu.snapshot_path.read_bytes())
        assert (ledger["bot"], ledger["chat_id"], ledger["phase"]) == ("99", 12345, "installed")
        assert ledger["owned"] == web_app(NEW_URL) and ledger["original"] == original
        assert await menu.restore()
        assert telegram.buttons[99, 12345] == original

    asyncio.run(scenario())
