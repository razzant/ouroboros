"""A delegated browser completes a real task against its granted private service."""
from __future__ import annotations

import base64
import io
import ipaddress
import json
import os
import queue
import socket
import threading
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from ouroboros.browser_policy import runtime_service_kind
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.contracts.task_contract import normalize_allowed_origins
from ouroboros.server_process import read_service_bindings
from ouroboros.tools import browser, vision
from ouroboros.tools.control import _schedule_task
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.vision_routing import VisionRoutingContext, prepare_messages_for_send
from tests._browser_fakes import run_on
from tests._safety_fixtures import offline_safety_model_reply  # noqa: F401 - pytest fixture
from tests._shared import configure_test_subagent
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401


@pytest.fixture(params=["chromium", "webkit"])
def private_browser(request, direct_server_with_data, tmp_path, monkeypatch, safety_model_reply):  # noqa: F811
    engine = request.param
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "full")
    assigned = os.environ.get("OUROBOROS_TEST_PRIVATE_BROWSER_HOST")
    host = assigned or socket.gethostname()
    try:
        addresses = socket.getaddrinfo(host, None, family=socket.AF_INET)
    except socket.gaierror:
        addresses = []
    ips = [info[4][0] for info in addresses
           if ipaddress.ip_address(info[4][0]).is_private and not ipaddress.ip_address(info[4][0]).is_loopback]
    if not ips:
        if assigned or os.environ.get("OUROBOROS_EXPECT_PRIVATE_BROWSER") == "1":
            pytest.fail("this host has no browser-visible private interface")
        pytest.skip("a real private interface is required")
    address = os.environ.get("OUROBOROS_TEST_PRIVATE_BROWSER_ADDRESS") or ips[0]
    assert address in ips, "the selected DNS name must resolve to the actual private service address"
    hits = []

    icon_requested = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def _answer(self, body, mime):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            hits.append(("GET", self.path))
            if self.path in ("/redirect", "/foreign-redirect"):
                self.send_response(302)
                self.send_header("Location", "/" if self.path == "/redirect" else foreign_origin + "/target")
                self.end_headers()
                return
            if self.path == "/icon.svg":
                icon_requested.set()
            body, mime = {
                "/target": (b"Private redirect body", "text/plain"),
                "/style.css": (b"body{background:#e4f4ed;font:24px sans-serif;padding:32px}", "text/css"),
                "/app.js": (b"document.querySelector('#ready').textContent='Private service ready';", "application/javascript"),
                "/icon.svg": (b'<svg xmlns="http://www.w3.org/2000/svg" width="60" height="60"><rect width="60" height="60" fill="green"/></svg>', "image/svg+xml"),
            }.get(self.path, (b'''<!doctype html><link rel="stylesheet" href="/style.css"><h1 id="ready">Loading</h1>
                <img src="/icon.svg"><button id="act" onclick="fetch('/api/owner/context-mode',{method:'POST'}).then(r=>r.text()).then(t=>document.querySelector('#result').textContent=t)">Verify action</button>
                <p id="result"></p><script src="/app.js"></script>''', "text/html"))
            self._answer(body, mime)

        def do_POST(self):  # noqa: N802
            hits.append(("POST", self.path))
            self._answer(b"Assigned service action succeeded", "text/plain")

        def log_message(self, *_args):
            pass

    service = ThreadingHTTPServer((address, 0), Handler)
    thread = threading.Thread(target=service.serve_forever, daemon=True)
    thread.start()
    ctx = None
    foreign = foreign_thread = root_ctx = None
    try:
        origin = f"http://{address}:{service.server_port}"
        named_origin = f"http://{host}:{service.server_port}"
        canonical = direct_server_with_data["data_dir"]
        foreign_hits = []
        class Foreign(Handler):
            def do_GET(self):  # noqa: N802
                foreign_hits.append(("GET", self.path))
                super().do_GET()
        foreign = ThreadingHTTPServer((address, 0), Foreign)
        foreign_thread = threading.Thread(target=foreign.serve_forever, daemon=True)
        foreign_thread.start()
        foreign_origin = f"http://{address}:{foreign.server_port}"
        child = tmp_path / "child-data"
        ctx = ToolContext(repo_dir=tmp_path, drive_root=child, budget_drive_root=canonical,
                          task_constraint=TaskConstraint(mode="acting_subagent", surface="external_workspace", write_root=str(tmp_path)))
        ctx.task_metadata = {"budget_drive_root": str(canonical)}
        parent = ToolContext(repo_dir=tmp_path, drive_root=canonical, is_direct_chat=True)
        parent.task_id, parent.task_depth, parent.current_chat_id = "browser-parent", 0, 1
        parent.event_queue = queue.Queue()
        selected = configure_test_subagent(monkeypatch)
        scheduled = _schedule_task(parent, subagent_id=selected, objective="Verify the assigned private UI",
                                   expected_output="Screenshot and findings", allowed_origins=[origin, named_origin])
        assert "error" not in scheduled.lower(), scheduled
        ctx.task_contract = parent.event_queue.get_nowait()["task_contract"]
        expected = normalize_allowed_origins([origin, named_origin])
        assert ctx.task_contract["resource_policy"]["allowed_origins"] == expected
        ctx.messages = []
        tools = ToolRegistry(tmp_path, child)
        tools.set_context(ctx)
        root_ctx = ToolContext(repo_dir=tmp_path, drive_root=child, budget_drive_root=canonical)
        yield SimpleNamespace(ctx=ctx, tools=tools, canonical=canonical, engine=engine,
                              actual_main=direct_server_with_data["url"], origin=origin,
                              named_origin=named_origin, hits=hits, foreign_origin=foreign_origin,
                              foreign_hits=foreign_hits, root_ctx=root_ctx, icon_requested=icon_requested,
                              checks=safety_model_reply)
    finally:
        if ctx is not None:
            browser.cleanup_browser(ctx)
        if root_ctx is not None:
            browser.cleanup_browser(root_ctx)
        if foreign is not None:
            foreign.shutdown()
            foreign.server_close()
            foreign_thread.join(timeout=5)
            assert not foreign_thread.is_alive()
        service.shutdown()
        service.server_close()
        thread.join(timeout=5)
        assert not thread.is_alive()


@pytest.mark.browser
def test_granted_private_page_resources_actions_and_actual_control_identity(private_browser):
    case = private_browser
    ctx, tools, canonical, engine = case.ctx, case.tools, case.canonical, case.engine
    actual_main, origin, named_origin = case.actual_main, case.origin, case.named_origin
    hits, foreign_hits = case.hits, case.foreign_hits
    foreign_origin, root_ctx = case.foreign_origin, case.root_ctx
    bindings = read_service_bindings(canonical)
    assert {"main", "host_service"} <= set(bindings)
    assert runtime_service_kind(actual_main, ctx) == "main"
    assert "BROWSER_LOCAL_READONLY_BLOCKED" in tools.execute("browse_page", {"url": actual_main})
    host_service_url = f"http://127.0.0.1:{bindings['host_service']['port']}/identity"
    assert runtime_service_kind(host_service_url, ctx) == "host_service"
    assert "BROWSER_LOCAL_READONLY_BLOCKED" in tools.execute("browse_page", {"url": host_service_url})
    result = tools.execute_result("browse_page", {"url": origin + "/redirect", "engine": engine})
    assert result.status == "ok" and "Private service ready" in result.text, result
    assert case.icon_requested.wait(5), hits
    assert {("GET", "/style.css"), ("GET", "/app.js"), ("GET", "/icon.svg")} <= set(hits)
    assert "Clicked" in tools.execute("browser_action", {"action": "click", "selector": "#act"})
    waited = tools.execute_result("browser_action", {"action": "wait", "selector": "#result", "state": "visible"})
    assert waited.status == "ok" and waited.text, waited
    assert json.loads(waited.text)["status"] == "reached", waited
    assert "Assigned service action succeeded" in run_on(ctx.browser_state, ctx.browser_state.page.inner_text("#result"))
    assert ("POST", "/api/owner/context-mode") in hits
    denied_fetch = tools.execute_result("browser_action", {"action": "evaluate",
        "value": f"() => fetch({json.dumps(foreign_origin)}).then(() => 'unexpected').catch(() => 'denied')"})
    assert denied_fetch.status == "ok" and denied_fetch.producer_text == "denied", denied_fetch
    assert any("origin_not_granted" in note and foreign_origin in note for note in denied_fetch.host_annotations), denied_fetch
    case.checks.assert_called_once()
    assert not foreign_hits
    blocked = tools.execute_result("browse_page", {"url": foreign_origin, "engine": engine})
    assert blocked.code == "RESOURCE_POLICY_BLOCKED" and "origin_not_granted" in blocked.text, blocked
    assert not foreign_hits
    # One actor's session closes before the next actor opens its own.
    browser.cleanup_browser(ctx)
    tools.set_context(root_ctx)
    assert "Private service ready" in tools.execute("browse_page", {"url": foreign_origin, "engine": engine})
    assert ("GET", "/") in foreign_hits
    before_settings = sha256((canonical / "settings.json").read_bytes()).hexdigest()
    forbidden_url = actual_main + "/api/owner/context-mode"
    opened = tools.execute_result("browse_page", {"url": actual_main, "engine": engine})
    assert opened.status == "ok", opened
    rejected = tools.execute_result("browser_action", {"action": "evaluate", "value":
        f"() => fetch({json.dumps(forbidden_url)},{{method:'POST',body:JSON.stringify({{mode:'max'}})}}).catch(() => 'denied')"})
    assert rejected.status == "ok" and rejected.producer_text == "denied", rejected
    assert any("BROWSER_OWNER_CONTROL_BLOCKED" in note for note in rejected.host_annotations), rejected
    assert case.checks.call_count == 2
    assert sha256((canonical / "settings.json").read_bytes()).hexdigest() == before_settings
    browser.cleanup_browser(root_ctx)
    tools.set_context(ctx)
    assert "Private service ready" in tools.execute("browse_page", {"url": named_origin, "engine": engine})
    ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent", allow_enable=False)
    assert "Private service ready" in tools.execute("browse_page", {"url": origin, "engine": engine})
    refused = tools.execute_result("browser_action", {"action": "evaluate", "value": "1+1"})
    assert refused.code == "ACCESS_BLOCKED" and "cannot run arbitrary" in refused.text, refused
    captured = tools.execute_result("browser_action", {"action": "screenshot"})
    assert captured.status == "ok" and "Screenshot captured" in captured.text, captured
    raw = base64.b64decode(ctx.browser_state.last_screenshot_b64)
    shot = canonical / "state/skills/browser-proof/jobs/proof/output/screen.png"
    shot.parent.mkdir(parents=True, exist_ok=True)
    shot.write_bytes(raw)
    attached, message = vision.attach_local_image_to_context(ctx, str(shot))
    assert attached, message
    sent = prepare_messages_for_send(ctx.messages, routing=VisionRoutingContext("google/gemini-3.5-flash", object(), {}))
    block = next(b for m in sent if isinstance(m.get("content"), list) for b in m["content"] if b.get("type") == "image_url")
    prepared = base64.b64decode(block["image_url"]["url"].split(",", 1)[1])
    assert block["image_url"]["url"].startswith("data:image/png;base64,")
    assert shot.read_bytes() == raw == prepared == Path(block["_source_path"]).read_bytes()
    with Image.open(io.BytesIO(prepared)) as received:
        assert received.size == (1920, 1080) and received.format == "PNG"
        icon = run_on(ctx.browser_state, ctx.browser_state.page.locator("img").bounding_box())
        assert icon
        center = (round(icon["x"] + icon["width"] / 2), round(icon["y"] + icon["height"] / 2))
        assert all(abs(actual - expected) < 15 for actual, expected in zip(received.getpixel(center), (0, 128, 0)))
    if out := os.environ.get("OUROBOROS_BROWSER_EVIDENCE_OUT"):
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / f"private-service-{engine}.png").write_bytes(raw)
        (Path(out) / f"private-service-{engine}-vision.png").write_bytes(prepared)


class _ForbiddenRedirectSent(AssertionError):
    """The one known gap, observed by the target service after the redirect."""


@pytest.mark.browser
@pytest.mark.xfail(strict=True, raises=_ForbiddenRedirectSent, reason=(
    "Owner-accepted residual (external audit 2026-09-06, item 2/6, answer A): Chromium and "
    "WebKit follow HTTP redirects natively and Playwright route callbacks see only the first "
    "URL of a chain, so the forbidden hop's GET is dispatched before the post-navigation chain "
    "check withholds the content. Pre-request prevention is not promised; this server counter "
    "stays a strict negative control so a change in the native behaviour is a visible fact, "
    "never a silently weakened oracle."))
def test_redirect_to_ungranted_private_service_is_denied_before_dispatch(private_browser):
    """Server-observed dispatch is independent of the later content refusal.

    The content refusal itself is proven elsewhere (the chain check); this
    control asks the stronger question the native transport cannot answer.
    """
    case = private_browser
    result = case.tools.execute_result("browse_page", {
        "url": case.origin + "/foreign-redirect", "engine": case.engine})
    assert ("GET", "/foreign-redirect") in case.hits, result
    assert result.code == "RESOURCE_POLICY_BLOCKED" and "origin_not_granted" in result.text, result
    assert case.foreign_origin in result.text and "Private redirect body" not in result.text, result
    if case.foreign_hits:
        assert case.foreign_hits == [("GET", "/target")], case.foreign_hits
        raise _ForbiddenRedirectSent("the forbidden redirect request was sent before post-navigation refusal")
