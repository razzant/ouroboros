"""Declarative page waits preserve native browser operations and observations."""
from __future__ import annotations

import base64
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from ouroboros import owner_pause
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.task_results import write_task_result
from ouroboros.tools import browser, vision
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.vision_routing import VisionRoutingContext, prepare_messages_for_send
from tests._browser_fakes import run_on
from tests._safety_fixtures import disable_safety


async def _url(page):
    return page.url


def test_two_screenshots_of_one_second_keep_two_addresses(tmp_path, monkeypatch):
    """The address left when a picture leaves the conversation opens that picture, not the second's last one."""
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda: "2026-12-26T10:00:00+00:00")
    ctx, shots = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, messages=[]), []
    for color in ("red", "blue"):
        raw = io.BytesIO()
        Image.new("RGB", (4, 4), color).save(raw, format="PNG")
        shots.append(raw.getvalue())
        assert browser._inject_native_screenshot(ctx, base64.b64encode(shots[-1]).decode())
    kept = [block["_source_path"] for message in ctx.messages for block in message["content"]
            if block["type"] == "image_url"]
    assert [Path(path).read_bytes() for path in kept] == shots


def test_wait_schema_preserves_evaluate_and_exposes_selector_states():
    entries = {entry.name: entry for entry in browser.get_tools()}
    for name in ("browse_page", "browser_action"):
        props = entries[name].schema["parameters"]["properties"]
        assert props["state"]["enum"] == ["attached", "visible", "hidden", "detached"]
    assert {"wait", "evaluate", "click", "screenshot"} <= set(
        entries["browser_action"].schema["parameters"]["properties"]["action"]["enum"])


@pytest.mark.browser
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_real_current_page_waits_and_timeout_observations(tmp_path, monkeypatch, engine):
    pytest.importorskip("playwright.sync_api")
    disable_safety(monkeypatch)
    # Readonly startup must use an installed browser; this test never installs.
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "data", workspace_root=str(tmp_path),
                      task_constraint=TaskConstraint(mode="local_readonly_subagent", allow_enable=False))
    # A real member lets tool_handoff consume the sticky-executor ticket;
    # an anonymous context runs each handler on a fresh operation thread.
    ctx.task_id = ctx.root_task_id = "page-wait"
    write_task_result(ctx.drive_root, ctx.task_id, "running", root_task_id=ctx.root_task_id)
    tools = ToolRegistry(tmp_path, ctx.drive_root)
    tools.set_context(ctx)
    page = tmp_path / "index.html"
    page.write_text('''<!doctype html><html><head><title>Browser wait proof</title></head>
      <body style="font:24px sans-serif;background:#edf4ff;padding:30px">
      <h1>Browser wait proof</h1><button id="show" onclick="setTimeout(() => {
      document.querySelector('#ready').hidden=false; },100)">Show result</button>
      <p id="ready" hidden>Rendered result is ready</p>
      <button id="remove" onclick="document.querySelector('#ready').remove()">Remove result</button>
      </body></html>''', encoding="utf-8")
    executor = ThreadPoolExecutor(max_workers=1)

    def call(name, args):
        # The production registry handoff to one sticky worker.
        return owner_pause.submit_tool(ctx, name, executor.submit, tools.execute_result,
                                       name, args).result()

    try:
        text = call("browse_page", {"url": page.as_uri(), "engine": engine,
                                    "wait_for": "#ready", "state": "attached"}).text
        if "not already installed" in text:
            if engine in os.environ.get("OUROBOROS_EXPECT_BROWSER_ENGINES", "").split(","):
                pytest.fail(text)
            pytest.skip(text)
        assert "Browser wait proof" in text
        original = ctx.browser_state.page
        timed = json.loads(call("browser_action", {
            "action": "wait", "selector": "#ready", "state": "visible", "timeout": 50}).text)
        assert timed == {"status": "timeout", "selector": "#ready", "requested_state": "visible",
                         "url": page.as_uri(), "matched_elements": 1, "first_visible": False}
        assert json.loads(call("browser_action", {
            "action": "wait", "selector": "#ready", "state": "hidden"}).text)["status"] == "reached"
        assert "Clicked" in call("browser_action", {"action": "click", "selector": "#show"}).text
        reached = json.loads(call("browser_action", {
            "action": "wait", "selector": "#ready", "state": "visible", "timeout": 3000}).text)
        assert reached["status"] == "reached" and reached["first_visible"] is True
        assert ctx.browser_state.page is original
        assert run_on(ctx.browser_state, _url(original)) == page.as_uri()  # read on the page's own loop
        assert "Screenshot captured" in call("browser_action", {"action": "screenshot"}).text
        png = base64.b64decode(ctx.browser_state.last_screenshot_b64)
        assert png.startswith(b"\x89PNG\r\n\x1a\n")
        shot = ctx.drive_root / "state/skills/browser-proof/jobs/wait/output/screen.png"
        shot.parent.mkdir(parents=True)
        shot.write_bytes(png)
        ctx.messages = []
        assert vision.attach_local_image_to_context(ctx, str(shot))[0]
        sent = prepare_messages_for_send(ctx.messages, routing=VisionRoutingContext(
            "google/gemini-3.5-flash", object(), {}))
        block = next(b for message in sent if isinstance(message.get("content"), list)
                     for b in message["content"] if b.get("type") == "image_url")
        prepared = base64.b64decode(block["image_url"]["url"].split(",", 1)[1])
        assert block["image_url"]["url"].startswith("data:image/png;base64,")
        assert prepared == png  # A small native image keeps its bytes and detail without a route-specific bound.
        assert shot.read_bytes() == png
        assert Path(block["_source_path"]).read_bytes() == prepared
        with Image.open(io.BytesIO(png)) as source, Image.open(io.BytesIO(prepared)) as received:
            assert source.size == (1920, 1080) and source.format == "PNG"
            assert received.size == (1920, 1080) and received.format == "PNG"
            assert all(abs(a - b) < 5 for a, b in zip(received.getpixel((1500, 800)), (237, 244, 255)))
        if out := os.environ.get("OUROBOROS_BROWSER_EVIDENCE_OUT"):
            Path(out).mkdir(parents=True, exist_ok=True)
            (Path(out) / f"page-wait-{engine}.png").write_bytes(png)
            (Path(out) / f"page-wait-{engine}-vision.png").write_bytes(prepared)
        assert "cannot run arbitrary" in call("browser_action", {"action": "evaluate", "value": "1+1"}).text
        assert "Clicked" in call("browser_action", {"action": "click", "selector": "#remove"}).text
        for state in ("hidden", "detached"):
            absent = json.loads(call("browser_action", {"action": "wait", "selector": "#ready", "state": state}).text)
            assert absent["status"] == "reached" and absent["matched_elements"] == 0
        # Acting evaluate remains a working operation; waits do not replace it.
        ctx.task_constraint = TaskConstraint(mode="acting_subagent", surface="external_workspace", write_root=str(tmp_path))
        evaluated = call("browser_action", {"action": "evaluate", "value": "() => Promise.resolve(7)"})
        assert evaluated.status == "ok" and evaluated.producer_text == "7"
        assert len(evaluated.host_annotations) == 1
        conditions = evaluated.host_annotations[0]
        assert conditions.startswith(f"Browser conditions: {engine} ") and "(Playwright" in conditions
        assert evaluated.text == f"7\n\n{conditions}"
    finally:
        try:
            executor.submit(browser.cleanup_browser, ctx).result()
        finally:
            executor.shutdown()
