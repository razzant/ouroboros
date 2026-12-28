"""A skill's own stylesheets (``ctx.style``) on a real server, in Chromium and WebKit: what is already drawn follows them
within one theme, a reload never shows the shipped colours first, a sheet that does not answer keeps the page waiting a
second at most and comes late to its own place in the cascade, and ``?hold=all`` opens the page without them. While
neither sheet answers, the composer accepts typing and Panic is reachable.

The reload is watched frame by frame while the live contributions are held back, so the time before the module can
start is long enough to see whatever the page paints in it.
"""
from __future__ import annotations

import json

import pytest

from tests._card_model_stand import _launch
from tests._real_chat_browser import _open_chat
from tests.ui_console_errors import PageErrors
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
# In the order the module asks for them: the room is the second sheet's only while that one stands after the first.
SHEETS = {"base.css": f"--bg-primary: #302010; --chart-text: {TEXT}; --diagram-primary: {NODE};",
          "look.css": f"--bg-primary: {ROOM};"}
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
ON_PAGE = f"""() => [...document.querySelectorAll('link[href*="/{SKILL}/"]')].map((link) => link.href.split('/').pop())"""
BOTH_ASKED = f"""() => document.querySelectorAll('link[rel=stylesheet][href*="/{SKILL}/"]:not([data-look])').length === 2"""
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
    files = {"SKILL.md": MANIFEST, "plugin.py": "def register(api):\n    pass\n",
             "ui/look.js": "export const mount = (ctx) => Promise.all([ctx.style('./base.css'), ctx.style('./look.css')]);\n",
             **{f"ui/{name}": f':root:not([data-theme="light"]) {{ {colours} }}' for name, colours in SHEETS.items()}}
    for name, text in files.items():
        (target / name).write_text(text, encoding="utf-8")
    save_review_state(data_dir, SKILL, SkillReviewState(
        status="pass", content_hash=compute_content_hash(target, manifest_entry="plugin.py")))


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_look_reaches_what_is_drawn_and_the_first_paint_and_hold_all_leaves_it_out(direct_server_with_data, engine):  # noqa: F811
    from playwright.sync_api import sync_playwright

    url, data_dir = direct_server_with_data["url"], direct_server_with_data["data_dir"]
    _seed(data_dir)
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1100, "height": 900})
        try:
            errors = PageErrors(page, engine)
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
            page.add_init_script(f"({WATCH})()")

            def applied():
                page.wait_for_function(BOTH_ASKED, timeout=30_000)
                page.wait_for_function(f"(want) => JSON.stringify(({DRAWN})()) === JSON.stringify(want)", arg=look, timeout=30_000)
                assert page.evaluate(ON_PAGE) == list(SHEETS), "exactly the module's two sheets, in order"
                assert page.evaluate("sessionStorage.getItem('ouroboros.looks')") is None

            def reload_in_the_look():
                page.reload(wait_until="domcontentloaded")
                applied()
                assert set(page.evaluate("window.rooms")) == {ROOM}, "no frame in the shipped colours"

            applied()
            reload_in_the_look()
            reload_in_the_look()

            # The served page has an inline import map after the early sheets, and WebKit runs none, so makes no body, while
            # a sheet is pending. Ten seconds: a module that waits for its sheet is given up only after 25.
            held, stalled = [], set()
            page.route("**/ui/*.css", lambda route: held.append(route) if route.request.url.rpartition("/")[2] in stalled
                       else route.continue_())

            def reload_without_an_answer_for(*sheets, first_frames_in):
                stalled.update(sheets)
                page.reload(wait_until="commit")
                page.wait_for_function("() => window.rooms?.length", polling=100, timeout=10_000)
                assert {route.request.url.rpartition("/")[2] for route in held} == stalled, "early requests before paint"
                page.wait_for_function(BOTH_ASKED, polling=100, timeout=30_000)  # by the module, which waits for the answer
                assert set(page.evaluate("window.rooms")) == {first_frames_in}, "painted before the answer"

            def release_sheets():
                stalled.clear()
                for route in held:  # a request that left with the early link takes this too
                    route.continue_()
                held.clear()
                applied()

            reload_without_an_answer_for("base.css", first_frames_in=ROOM)
            release_sheets()
            assert set(page.evaluate("window.rooms")) == {ROOM}, "the late base sheet never overtook the second sheet"
            reload_in_the_look()

            reload_without_an_answer_for(*SHEETS, first_frames_in=shipped["room"])
            words = "While the stylesheets load"
            page.fill("#chat-input", words)
            assert page.input_value("#chat-input") == words
            page.locator('#page-chat [data-chat-command="panic"]').click(trial=True)
            assert page.evaluate(BOTH_ASKED), "neither sheet has answered"
            release_sheets()
            assert page.input_value("#chat-input") == words
            reload_in_the_look()
            assert page.input_value("#chat-input") == words

            page.goto(f"{url}/?hold=all", wait_until="domcontentloaded")
            page.get_by_text("Quiet look did not start: this page was opened with everything held.").wait_for(timeout=30_000)
            assert set(page.evaluate("window.rooms")) == {shipped["room"]}
            assert page.evaluate(ON_PAGE) == []
            assert page.evaluate("sessionStorage.getItem('ouroboros.looks')") is None
            page.reload(wait_until="domcontentloaded")  # after recovery the live module brings both sheets itself
            applied()
            assert page.input_value("#chat-input") == words
            assert not errors.unexpected(), errors.report()
        finally:
            browser.close()
