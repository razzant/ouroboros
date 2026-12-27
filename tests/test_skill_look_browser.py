"""A skill's own stylesheet (``ctx.style``) on a real server, in Chromium and WebKit: what is already drawn follows it
within one theme, a reload never shows the shipped colours first, and ``?hold=all`` opens the page without it.

The reload is watched frame by frame while the live contributions are held back, so the time before the module can
start is long enough to see whatever the page paints in it.
"""
from __future__ import annotations

import json

import pytest

from tests._card_model_stand import _launch
from tests._real_chat_browser import _open_chat
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

pytestmark = [pytest.mark.ui_browser]

SKILL = "quiet_look"
MANIFEST = """---
name: Quiet look
version: 1.0.0
description: Three colours of the interface.
type: extension
runtime: python3
entry: plugin.py
plugin_api: "2.0"
permissions: [page_module]
contributes:
  - id: look
    placement: composer.plus
    label: Quiet look
    action: {verb: notice, text: "Quiet look is on."}
    render: {kind: host, entry: ui/look.js}
---
Three colours.
"""
ROOM, TEXT, NODE = "#102030", "#40b8ee", "#1d4a5c"
CSS = f':root:not([data-theme="light"]) {{ --bg-primary: {ROOM}; --chart-text: {TEXT}; --diagram-primary: {NODE}; }}'
CHART = {"type": "bar", "data": {"labels": ["Mon", "Tue"], "datasets": [{"label": "Reviews", "data": [4, 7]}]}}

POST = """async ([path, body]) => {
    const answer = await fetch(`/api/skills/%s/${path}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    return { status: answer.status, body: await answer.json() };
}""" % SKILL
DRAWN = """() => {
    const canvas = document.querySelector('.chat-bubble.assistant canvas');
    const svg = document.querySelector('.chat-bubble.assistant svg[id^="mermaid"], .chat-bubble.assistant .md-mermaid svg');
    return { room: getComputedStyle(document.documentElement).getPropertyValue('--bg-primary').trim(),
        text: canvas && Chart.getChart(canvas)?.options.color, node: svg?.outerHTML.includes('%s') ?? null };
}""" % NODE
# Every painted frame's room colour from the first one on; the live contributions answer 800 ms late.
WATCH = """() => {
    const send = window.fetch;
    window.fetch = async (...args) => {
        if (String(args[0]?.url || args[0]).includes('/api/ui/contributions')) await new Promise((done) => setTimeout(done, 800));
        return send(...args);
    };
    window.rooms = [];
    const look = () => {
        if (document.body) window.rooms.push(getComputedStyle(document.documentElement).getPropertyValue('--bg-primary').trim());
        requestAnimationFrame(look);
    };
    requestAnimationFrame(look);
}"""


def _seed(data_dir) -> None:
    from ouroboros import dialogue_store
    from ouroboros.skill_loader import SkillReviewState, compute_content_hash, save_review_state

    dialogue_store.append(data_dir, "chat", {
        "ts": "2026-12-27T10:00:00+00:00", "direction": "out", "chat_id": 1, "user_id": 0, "task_id": "",
        "text": f"The week:\n\n```chart\n{json.dumps(CHART)}\n```\n\n```mermaid\ngraph LR; Review-->Merge\n```"})
    target = data_dir / "skills" / "external" / SKILL
    (target / "ui").mkdir(parents=True)
    for name, text in {"SKILL.md": MANIFEST, "plugin.py": "def register(api):\n    pass\n", "ui/look.css": CSS,
                       "ui/look.js": "export const mount = (ctx) => ctx.style('./look.css');\n"}.items():
        (target / name).write_text(text, encoding="utf-8")
    save_review_state(data_dir, SKILL, SkillReviewState(
        status="pass", content_hash=compute_content_hash(target, manifest_entry="plugin.py")))


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_look_reaches_what_is_drawn_and_the_first_paint_and_hold_all_leaves_it_out(direct_server_with_data, engine):  # noqa: F811
    from playwright.sync_api import sync_playwright

    _seed(direct_server_with_data["data_dir"])
    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1100, "height": 900})
        try:
            _open_chat(page, url, width=1100)
            page.wait_for_function(f"() => {{ const now = ({DRAWN})(); return now.text && now.node === false; }}", timeout=30_000)
            shipped = page.evaluate(DRAWN)
            page.evaluate("() => { window.samePage = true; }")
            assert page.evaluate(POST, ["grants", {"items": ["page_module"]}])["status"] == 200
            look = {"room": ROOM, "text": TEXT, "node": True}
            for enabled, drawn in ((True, look), (False, shipped), (True, look)):
                answer = page.evaluate(POST, ["toggle", {"enabled": enabled}])
                assert answer["status"] == 200 and answer["body"].get("enabled") is enabled, answer
                page.wait_for_function(f"(want) => JSON.stringify(({DRAWN})()) === JSON.stringify(want)", arg=drawn, timeout=30_000)
            assert page.evaluate("window.samePage") is True

            page.wait_for_function("() => localStorage.getItem('ouroboros.holds')?.includes('look.css')", timeout=30_000)
            page.add_init_script(f"({WATCH})()")
            for _ in range(2):  # the record is spent by a load and written again by it
                page.reload(wait_until="domcontentloaded")
                page.wait_for_function("() => localStorage.getItem('ouroboros.holds')?.includes('look.css')", timeout=30_000)
                assert set(page.evaluate("window.rooms")) == {ROOM}, "no frame in the shipped colours"
                assert page.locator('link[href*="look.css"]').count() == 1, "the module took the sheet over"

            page.goto(f"{url}/?hold=all", wait_until="domcontentloaded")
            page.get_by_text("Quiet look did not start: this page was opened with everything held.").wait_for(timeout=30_000)
            assert set(page.evaluate("window.rooms")) == {shipped["room"]}
            assert page.locator('link[href*="look.css"]').count() == 0
        finally:
            browser.close()
