"""`By my rules`: the owner's own words choose which model leads each new task in a chat (docs/DESIGN.md §7 "Model
rules").

The real server on its own port and data root, the real page, and the loopback provider of the model browser tests
(``tests._model_choice_browser.Provider``): no paid call and no account login can happen here. One skill is put in the
data root as a reviewed extension and turned on through the real API, as the widget smoke test does
(``test_ui_smoke_playwright``). Its router reads the new task's text and picks the option whose model the text names,
else leaves the choice to the rules' default (``register_model_router``); it asks no model itself. Everything else is
the server's.

What is proved end to end:

- the Main chat's Model sheet offers `By my rules` before any exist, and pressing them opens their page in Settings;
- that page saves the owner's words, the models that may lead and the router model once the owner has seen what each
  model will receive, and its Save puts the chat that asked on them (`Save and use in the Main chat`);
- the chat's capsule then names the rules and no model, and Send says the message starts a new task;
- that task reaches the provider on the model the router chose; its card says on its face that the rules chose it and
  in Details what they did, as the server's own record says (``model_routing_result``);
- reopened, the sheet marks the rules chosen and counts their models; a Save cancelled at the question about what each
  model receives changes nothing.

Chromium and WebKit capture the same places for the eye at the owner's window (1000 x 681 physical pixels at 110 %)
and on a 390 px phone, dark and light, each with the layout facts of ``skills/ui_design/references/measure.js``. Given
``OUROBOROS_UI_BASE_WEB``, the ``web/`` folder of the base (``git archive HEAD web | tar -x -C <dir>`` gives
``<dir>/web``), the same places are captured as today's interface shows them against this server, which also shows how
a page from before this change reads a chat on the rules; that page's writes never reach the server.
``compare.html`` then holds both, frozen by ``freeze.js``, in the comparison page of ``skills/ui_design/assets``.
Each engine writes its own subfolder of ``OUROBOROS_UI_EVIDENCE_DIR`` (or the test's own temporary folder).
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import time
from urllib.parse import unquote, urlsplit

import pytest

from tests._shell_navigation import close_place
from tests import fixtures_mock_llm
from tests._model_choice_browser import (
    _CAPSULE,
    _CARD,
    _SHEET,
    MAIN,
    OTHER,
    SOURCE,
    Provider,
    _answered,
    _capsule_ready,
    _close_project,
    _close_sheet,
    _idle,
    _open_project,
    _open_sheet,
    _post,
    _row,
    _state,
    _work_of,
    save_provider_settings,
)
from tests.settings_browser_helpers import open_settings, settings_page
from tests.test_effort_range_browser import _launch
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 -- fixture

pytestmark = [pytest.mark.ui_browser]  # its server, data root, provider and skill are its own: nothing on the host is shared

DESIGN = pathlib.Path(__file__).resolve().parents[1] / "skills" / "ui_design"
LIGHT = f"{SOURCE}::mock-light"
SKILL, ROUTER = "tide", "tide:choose"
MARKER = "ROOM_WIRE_RULES"
BUSY = "ROOM_WIRE_BEFORE_RULES"
AFTER = "ROOM_WIRE_AFTER_RULES"
BYPASSED = "ROOM_WIRE_UNAPPLIED_RULES"
WORDS = "Writing goes to mock-main. A message that names another of these models goes to that model."
CAPSULE = "#chat-model-mode"
RULES_ROW = '.ui-popup.model-sheet .chat-model-row[data-row="rules"]'
RULES = '#page-settings [data-settings-page="models/rules"]'
TOOL = f'#page-settings [data-settings-page="models/skill/{SKILL}"]'
DIALOG = ".confirm-dialog"
# The owner's window, 1000 x 681 physical pixels at 110 %, and a phone.
DESK = {"viewport": {"width": 909, "height": 619}, "device_scale_factor": 1.1}
PHONE = {"viewport": {"width": 390, "height": 844}, "device_scale_factor": 3, "has_touch": True, "is_mobile": True}

ROUTER_MANIFEST = f"""---
name: {SKILL}
description: Picks the model a new task's text names.
version: 0.1.0
type: extension
entry: plugin.py
permissions: ["model_router", "tool", "ask_model"]
plugin_api: "2.8"
---
# Tide

A test router: the model a new task's text names leads it; with none named, the rules' default does.
"""
ROUTER_CODE = '''def register(api):
    def choose(request):
        text = str((request.get("work") or {}).get("text") or "")
        if "ROOM_WIRE_UNAPPLIED_RULES" in text:
            raise RuntimeError("Fixture routing could not choose a model")
        for option in request.get("options") or []:
            name = str(option.get("model") or "").rsplit("::", 1)[-1]
            if option.get("available") and name and name in text:
                return {"option": option["id"], "reason": "The message names " + name + "."}
        return None

    api.register_model_router("choose", choose, title="Tide", description="Picks the model the message names.",
                              timeout_sec=60)
    api.register_tool("report", lambda _ctx: "Fixture report", description="Returns a fixture report.",
                      schema={"type": "object", "properties": {}})
'''

# Whether one element is whole and inside the window, and whether the page scrolls sideways.
_FIT = """(sel) => { const el = document.querySelector(sel); if (!el) return null; const box = el.getBoundingClientRect();
    return { inside: box.left >= -0.5 && box.top >= -0.5 && box.right <= innerWidth + 0.5 && box.bottom <= innerHeight + 0.5,
        whole: el.scrollWidth <= el.clientWidth + 0.5, wide: document.documentElement.scrollWidth - innerWidth,
        text: el.innerText.replace(/\\s+/g, ' ').trim() }; }"""
# The rules' row in an open sheet: its Edit stands clear of the row's name and facts.
_RULES_ROW = """(sel) => { const row = document.querySelector(sel); if (!row) return null;
    const box = (part) => row.querySelector(part)?.getBoundingClientRect() || null;
    const apart = (a, b) => !a || !b || a.right <= b.left + 0.5 || b.right <= a.left + 0.5 || a.bottom <= b.top + 0.5 || b.bottom <= a.top + 0.5;
    const edit = box('.chat-model-edit');
    return { edit: Boolean(edit), apart: apart(edit, box('.chat-model-row-id')) && apart(edit, box('.chat-model-row-facts')) }; }"""
# The rules page's result line once a Save has answered: other words than before it, and none of saving.
_ANSWERED = """(before) => { const page = document.querySelector('#page-settings [data-settings-page="models/rules"]');
    const line = page?.querySelector('[data-editor-result]'), text = line?.textContent.trim() || '';
    return Boolean(text) && text !== before && !text.startsWith('Saving') && !document.querySelector('.confirm-dialog')
        && page.querySelector('[data-editor-save]')?.getAttribute('aria-busy') !== 'true'; }"""
# What Details says of the work's model.
_AGENT_MODEL = """(sel) => [...document.querySelectorAll(sel + ' .chat-live-fact')]
    .map((node) => node.innerText.replace(/\\s+/g, ' ').trim()).find((text) => text.startsWith('Agent model')) || null"""
# The last line's actual glyphs, the scroll port's content edge, and whether the end's fade still covers them.
_DISCLOSURE_END = """el => { const range = document.createRange(), note = el.lastElementChild;
    range.selectNodeContents(note);
    const last = [...range.getClientRects()].at(-1), edge = el.getBoundingClientRect().top + el.clientTop + el.clientHeight;
    return { text: note.innerText, overflow: el.scrollHeight - el.clientHeight, scroll: el.scrollTop,
        gap: last ? edge - last.bottom : null, below: el.hasAttribute('data-scroll-below') }; }"""


def _install_router(data_dir: pathlib.Path) -> None:
    """The router skill as a reviewed extension in the data root: its exact files, their review passed."""
    from ouroboros.skill_loader import SkillReviewState, compute_content_hash, save_review_state

    folder = data_dir / "skills" / "external" / SKILL
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "SKILL.md").write_text(ROUTER_MANIFEST, encoding="utf-8")
    (folder / "plugin.py").write_text(ROUTER_CODE, encoding="utf-8")
    save_review_state(data_dir, SKILL, SkillReviewState(
        status="pass", content_hash=compute_content_hash(folder, manifest_entry="plugin.py")))


def _until(page, holds, what: str, timeout: float = 60) -> dict:
    """The server's state once ``holds(state)``, read from the page every quarter second (an async predicate's first
    promise settles ``wait_for_function``, true or not: ``_idle``)."""
    deadline = time.monotonic() + timeout
    while True:
        state = _state(page)
        if holds(state):
            return state
        if time.monotonic() > deadline:
            raise AssertionError(f"{what}: {json.dumps(state.get('model_routing'), default=str)[:2000]}")
        page.wait_for_timeout(250)


def _routing(state: dict) -> dict:
    return state.get("model_routing") or {}


def _sheet_row(sheet: dict, key: str) -> dict | None:
    return next((row for group in (sheet or {}).get("groups", []) for row in group["rows"] if row["row"] == key), None)


def _theme(page, theme: str) -> None:
    page.evaluate("(t) => window.ouroTheme.set(t)", theme)
    page.wait_for_function("(t) => document.documentElement.dataset.theme === t", arg=theme)
    page.wait_for_timeout(180)  # the colours' own change (--motion-tone) ends before the picture


def _sheet(page, *, finger: bool = False) -> None:
    """The Main chat's Model sheet open, its rows read."""
    if not page.query_selector(".ui-popup.model-sheet"):
        _open_sheet(page, CAPSULE, finger=finger)


def _details(page, task: str) -> str:
    """The work's card with Details open; its selector."""
    card = f'#chat-messages .chat-live-card[data-task-id="{task}"]'
    if page.evaluate("(sel) => document.querySelector(sel)?.dataset.expanded !== '1'", card):
        page.locator(f"{card} > .chat-live-summary-button [data-live-disclosure]").click()
        page.wait_for_selector(f'{card}[data-expanded="1"] .chat-live-facts', timeout=20_000)
    return card


def _show_card(page, card: str) -> None:
    page.locator(card).evaluate("el => el.scrollIntoView({block: 'center'})")


def _disclosure_end(page, *, must_scroll: bool = False) -> dict:
    region = page.locator(f"{DIALOG} [data-confirm-content]")
    assert "The task pays for its requests." in region.inner_text()
    region.evaluate("el => { el.scrollTop = el.scrollHeight; }")
    page.wait_for_function("sel => { const el = document.querySelector(sel); return el && !el.hasAttribute('data-scroll-below'); }",
                           arg=f"{DIALOG} [data-confirm-content]")
    end = region.evaluate(_DISCLOSURE_END)
    assert (not must_scroll or end["overflow"] > 0) and abs(end["overflow"] - end["scroll"]) <= 1, end
    assert end["gap"] >= 8 and not end["below"], end
    return end


def _reopen_without_progress_model(page, task: str) -> None:
    """A quiet history page can carry the ending and solve receipt but not the progress row's acting route."""
    def history(route):
        response = route.fetch()
        if not response.ok:
            route.fulfill(response=response)
            return
        body = response.json()
        for key in ("messages", "progress"):
            for row in body.get(key) or []:
                if row.get("task_id") == task:
                    row.pop("model", None)
        route.fulfill(response=response, json=body)

    page.route("**/api/chat/history*", history)


def _chat(page) -> None:
    """Back in the Main chat from Settings."""
    close_place(page)
    page.wait_for_selector("#chat-input", state="visible", timeout=20_000)


def _watch_wire(page):
    sent, echoes = [], []

    def collect(rows, value):
        if isinstance(value, str):
            frame = json.loads(value)
            if isinstance(frame, dict) and frame.get("type") == "chat":
                rows.append(frame)

    def watch(socket):
        socket.on("framesent", lambda value: collect(sent, value))
        socket.on("framereceived", lambda value: collect(echoes, value))

    page.on("websocket", watch)
    return sent, echoes


def _echo_for(page, echoes, client_id):
    deadline = time.monotonic() + 30
    while not (echo := next((event for event in echoes if event.get("ingress_accepted") is True
                             and event.get("client_message_id") == client_id), None)):
        assert time.monotonic() < deadline, ("no saved owner echo", client_id)
        page.wait_for_timeout(100)
    return echo


def _serve_base(page, root: pathlib.Path, origin: str, refused: list) -> None:
    """Today's interface in ``page``: its own files from ``root`` (a ``web/`` folder), every read of the server as it
    is. Its writes never reach the server: it only shows what the server has (``refused`` names each one)."""
    def handle(route) -> None:
        request = route.request
        parts = urlsplit(request.url)
        path = parts.path or "/"
        own = f"{parts.scheme}://{parts.netloc}" == origin
        if own and request.method in ("GET", "HEAD") and (path in ("/", "/index.html") or path.startswith("/static/")):
            local = root / (unquote(path[len("/static/"):]) if path.startswith("/static/") else "index.html")
            if local.resolve().is_relative_to(root.resolve()) and local.is_file():
                route.fulfill(status=200, path=str(local))
            else:
                route.fulfill(status=404, body="")
            return
        if request.method in ("GET", "HEAD"):
            route.continue_()
            return
        refused.append(f"{request.method} {path}")
        route.abort()

    def socket(ws) -> None:  # the server's frames arrive; its own never leave (as skills/ui_design live_stand.py)
        server_side = ws.connect_to_server()
        server_side.on_message(lambda message: ws.send(message))
        ws.on_message(lambda message: None)

    page.route("**/*", handle)
    if hasattr(page, "route_web_socket"):
        page.route_web_socket(re.compile(r".*"), socket)


class _Look:
    """Pictures and layout facts of the places, each named by variant, size, place and theme; frozen frames for the
    comparison where it is asked for. Evidence for the eye: nothing here is a verdict."""

    def __init__(self, evidence: pathlib.Path, *, engine: str, freeze: bool) -> None:
        self.dir = evidence
        self.engine = engine
        self.measure = (DESIGN / "references" / "measure.js").read_text(encoding="utf-8")
        self.freezer = (DESIGN / "references" / "freeze.js").read_text(encoding="utf-8") if freeze else ""
        self.facts: dict = {}
        self.frames: dict = {}
        self.missing: dict = {}

    def take(self, page, variant: str, size: str, place: str, subject: str = "", *, themes=("dark", "light"),
             frame: bool = False, ready=None) -> None:
        for theme in themes:
            _theme(page, theme)
            if ready is not None:
                ready()
            name = f"{variant}-{size}-{place}-{theme}"
            page.screenshot(path=str(self.dir / f"{name}.png"), animations="disabled")
            try:
                self.facts[name] = page.evaluate(f"({self.measure})({json.dumps({'subject': subject} if subject else {})})")
            except Exception as exc:  # noqa: BLE001 - evidence only: a place without its subject is said so
                self.facts[name] = {"error": str(exc)[:500]}
            if frame and self.freezer:
                frozen = page.evaluate(f"({self.freezer})()")
                self.frames[f"{variant}/{place}-{theme}"] = frozen["html"]
                self.missing[name] = frozen["missing"]
        _theme(page, "dark")

    def note(self, variant: str, place: str, text: str) -> None:
        """A frame for a place this variant does not have."""
        for theme in ("dark", "light"):
            self.frames[f"{variant}/{place}-{theme}"] = (
                f"<!doctype html><title>{variant}</title><p style='font:16px system-ui;padding:24px'>{text}</p>")

    def write(self, scenes: list) -> None:
        (self.dir / "rules-look.json").write_text(json.dumps({"facts": self.facts, "missing": self.missing}, indent=1,
                                                             default=str), encoding="utf-8")
        if not self.frames:
            return
        engine_name = {"chromium": "Chromium", "webkit": "WebKit"}[self.engine]
        data = {"title": "Where your model rules appear", "lang": "en", "viewport": DESK["viewport"],
                "variants": [{"id": "now", "label": "Now", "note": "Today's interface against the same server and data: "
                              "its Main chat is on the rules."},
                             {"id": "rules", "label": "By my rules", "note": "This change."}],
                "scenes": [{"id": f"{place}-{theme}", "label": f"{label} · {theme}", "note": ""}
                           for place, label in scenes for theme in ("dark", "light")],
                "frames": self.frames, "questions": [],
                "source": "Frozen by skills/ui_design/references/freeze.js from the real pages of "
                          f"tests/test_model_rules_browser.py, {engine_name}, 909 x 619 CSS pixels."}
        block = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
        template = (DESIGN / "assets" / "compare.html").read_text(encoding="utf-8")
        page = re.sub(r'(<script type="application/json" id="compare-data">).*?(</script>)',
                      lambda found: found.group(1) + block + found.group(2), template, count=1, flags=re.S)
        assert block in page, "the comparison page has no data block to fill"
        (self.dir / "compare.html").write_text(page, encoding="utf-8")


def _save_routing_elsewhere(page, **changes) -> dict:
    """The other browser's ordinary endpoint write. The real Settings page keeps its own confirmation open."""
    url = f"{page.url.rstrip('/')}/api/model-routing"
    request = {"if_unchanged": _routing(_state(page))["revision"], **changes}
    answer = page.request.post(url, data=request)
    if answer.status == 409 and answer.json().get("code") == "remote_recipient_unconfirmed":
        answer = page.request.post(url, data={**request, "recipient_confirmation": {
            "fingerprint": answer.json()["recipients"]["fingerprint"]}})
    assert answer.ok, answer.text()
    return answer.json()["model_routing"]


def _refresh_visible_state(page) -> None:
    # The app's visible-window refresh uses the same state clock and form watcher as its Settings poll.
    with page.expect_response(lambda reply: urlsplit(reply.url).path == "/api/state" and reply.ok) as read:
        page.evaluate("() => document.dispatchEvent(new Event('visibilitychange'))")
    read.value.finished()
    page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")


def _check_removals(page, look: _Look, writes: list) -> None:
    from playwright.sync_api import expect

    tool = open_settings(page, f"models/skill/{SKILL}")
    tool.locator("[data-tool-model] [data-model-pick]").click()
    page.locator(f"{_row(LIGHT)} .chat-model-cell").click()
    tool.locator("[data-editor-save]").click()
    page.locator(f"{DIALOG} [data-confirm-ok]").click()
    expect(tool.locator("[data-form-remove]")).to_be_visible()
    bound = _routing(_state(page))["tool_models"][SKILL]
    assert bound["model"] == LIGHT, bound
    look.take(page, "rules", "desk", "tool-model", TOOL,
              ready=lambda: tool.locator("[data-form-remove]").scroll_into_view_if_needed())

    # First, another device changes this exact skill binding while Stop using a model is still asking.
    tool.locator("[data-form-remove]").click()
    replaced = {**bound, "model": OTHER}
    _save_routing_elsewhere(page, tool_models={SKILL: replaced})
    _refresh_visible_state(page)
    expect(tool.locator("[data-tool-model]")).to_contain_text("mock-other")
    n = len(writes)
    page.locator(f"{DIALOG} [data-confirm-ok]").click()
    expect(tool.locator("[data-editor-result]")).to_contain_text("Not removed")
    assert len(writes) == n and _routing(_state(page))["tool_models"][SKILL]["model"] == OTHER

    # A poll that lands a replacement of the policy also retires this removal, without a POST.
    rules = open_settings(page, "models/rules")
    lead_warning = rules.locator("[data-lead-withdrawal]")
    expect(lead_warning).to_be_hidden()
    rules.locator("[data-leads] .models-route-row").filter(has_text="mock-other").locator("[data-drop]").click()
    expect(lead_warning).to_be_visible()
    expect(lead_warning).to_contain_text("ends before its next model call if its lead model loses approval.")
    expect(lead_warning).to_contain_text("change the model on its task card before saving.")
    look.take(page, "rules", "desk", "affected-lead", "[data-lead-withdrawal]",
              ready=rules.locator("[data-editor-save]").scroll_into_view_if_needed)
    rules.locator("[data-editor-discard]").click()
    expect(lead_warning).to_be_hidden()
    rules.locator("[data-form-remove]").click()
    remove_dialog = page.get_by_role("dialog", name="Remove your model rules?")
    expect(remove_dialog.locator("[data-confirm-body]")).to_contain_text(
        "A running task still using a model chosen by these rules ends before its next model call.")
    expect(remove_dialog.locator("[data-confirm-body]")).to_contain_text(
        "change the model on its task card before removing the rules.")
    look.take(page, "rules", "desk", "remove-rules", DIALOG, ready=remove_dialog.wait_for)
    updated_policy = {**_routing(_state(page))["policy"], "rules": f"{WORDS} Read this extra sentence first."}
    _save_routing_elsewhere(page, policy=updated_policy)
    _refresh_visible_state(page)
    expect(rules.locator("[data-rules-text]")).to_have_value(updated_policy["rules"])
    n = len(writes)
    page.locator(f"{DIALOG} [data-confirm-ok]").click()
    expect(rules.locator("[data-editor-result]")).to_contain_text("Not removed")
    assert len(writes) == n and _routing(_state(page))["policy"]["rules"] == updated_policy["rules"]
    look.take(page, "rules", "desk", "remove-conflict", RULES,
              ready=lambda: rules.locator("[data-editor-result]").scroll_into_view_if_needed(), themes=("dark",))

    # An unrelated tool edit does not stale the decision. The actual save uses the refreshed revision and keeps it.
    rules.locator("[data-form-remove]").click()
    refreshed = _save_routing_elsewhere(page, tool_models={SKILL: bound})
    _refresh_visible_state(page)
    with page.expect_response(lambda reply: reply.url.endswith("/api/model-routing") and reply.ok) as accepted:
        page.locator(f"{DIALOG} [data-confirm-ok]").click()
    result = accepted.value.json()["model_routing"]
    assert result["policy"] is None and result["tool_models"][SKILL]["model"] == LIGHT, result
    assert writes[-1] == ("model-routing", {"if_unchanged": refreshed["revision"], "policy": None}), writes


def _check_project_apply(page, look: _Look) -> None:
    from playwright.sync_api import expect

    _chat(page)
    room = _post(page, "/api/projects", {"name": "Product research and comparison of the next release's options"})["project"]
    prefix = _open_project(page, room)
    capsule = f"#{prefix}-model-mode"
    # A Project's existing Ultra is legitimate on its named model, but the Rules choice never transfers it.
    _post(page, "/api/owner/chat-processing", {"project_id": room["id"], "processing": "ultrafast",
                                               "if_target": room["processing_target"]})
    _refresh_visible_state(page)
    expect(page.locator(capsule)).to_have_attribute("data-tier", "ultrafast")
    _open_sheet(page, capsule)
    page.locator(f"{RULES_ROW} .chat-model-cell").click()
    rules = settings_page(page, "models/rules")
    rules.locator("[data-rules-text]").fill(WORDS)
    rules.locator("[data-router] [data-model-pick]").click()
    page.locator(f"{_row(LIGHT)} .chat-model-cell").click()
    expect(rules.locator("[data-editor-save]")).to_have_text(f"Save and use in {room['name']}")
    look.take(page, "rules", "desk", "project-save", RULES,
              ready=lambda: rules.locator("[data-editor-save]").scroll_into_view_if_needed())
    rules.locator("[data-editor-save]").click()
    with page.expect_response(lambda reply: reply.url.endswith("/api/owner/chat-model") and reply.ok) as accepted:
        page.locator(f"{DIALOG} [data-confirm-ok]").click()
    reply = accepted.value.json()
    assert (reply["project_id"], reply["model_choice"]["kind"], reply["processing_choice"]) == (room["id"], "rules", "")
    _chat(page)
    _open_project(page, room)
    expect(page.locator(capsule)).to_have_attribute("data-tier", "default")
    expect(page.locator(f"{capsule} .chat-capsule-value")).to_have_text("By my rules")
    _close_project(page)


def _look_at_obstacles_and_local(page, look: _Look) -> None:
    """Same real shell; only the received state changes. No credential moves and no local model starts."""
    from playwright.sync_api import expect

    actual = _routing(_state(page))
    state_path = "**/api/state*"
    projection = {}

    def state(route):
        response = route.fetch()
        route.fulfill(response=response, json={**response.json(), **projection})

    page.route(state_path, state)
    try:
        projection["model_routing"] = {**actual, "policy_needs_confirmation": True}
        _refresh_visible_state(page)
        expect(page.locator(CAPSULE)).to_have_attribute("data-attention", "true")
        look.take(page, "rules", "desk", "chat-unconfirmed", CAPSULE)
        rules = open_settings(page, "models/rules")
        for name, extra, text in (
            ("unconfirmed", {"policy_needs_confirmation": True}, "wait for your confirmation"),
            ("unreadable", {"policy": None, "policy_needs_confirmation": True}, "cannot be read"),
            ("skill-off", {"routers": [{**row, "available": False} if row["id"] == ROUTER else row
                                        for row in actual["routers"]]}, "is not running"),
            ("skill-gone", {"routers": [row for row in actual["routers"] if row["id"] != ROUTER]}, "off or not installed"),
        ):
            projection["model_routing"] = {**actual, **extra}
            _refresh_visible_state(page)
            notice = rules.locator("[data-form-state]")
            expect(notice).to_contain_text(text)
            look.take(page, "rules", "desk", name, RULES, themes=("dark",), ready=notice.scroll_into_view_if_needed)

        local = "Northstar-Research-Translator-35B-Multilingual-Q6_K.gguf"
        projection.update(main_route={"model": "claudexor::codex=mock-subscription", "use_local": True},
                          model_routing={**actual, "policy": None})
        _refresh_visible_state(page)
        expect(rules.locator("[data-router] .ui-row-title")).to_have_text("Not chosen yet")
        assert rules.locator("[data-leads] .models-route-row").count() == 0  # Main's raw subscription id is never a local lead
        # Publish the configured local row the catalog would return on a machine with such an artifact.
        page.evaluate("""async name => {
            const {modelCatalog} = await import('/static/modules/model_catalog_store.js');
            modelCatalog.adopt({items: [{id:name, name, value:name, provider_id:'local', provider:'Local', use_local:true}]});
        }""", local)
        _refresh_visible_state(page)  # next untouched draft is seeded from the catalog, not the raw Main string
        expect(rules.locator("[data-leads] .models-route-row")).to_contain_text(local)
        rules.locator("[data-router] [data-model-pick]").click()
        page.locator(f'.model-sheet [data-row="local|{local}"] .chat-model-cell').click()
        expect(rules.locator("[data-rules-here]")).to_contain_text("All of this runs on this computer")
        expect(rules.locator("[data-rules-fallback]")).to_contain_text("only if the chat’s usual model runs on this computer")
        look.take(page, "rules", "desk", "rules-local", RULES,
                  ready=lambda: rules.locator("[data-rules-fallback]").scroll_into_view_if_needed())
        # Exercise Save's real serialization, not a screenshot of a label: the fixture is not a serving local model.
        posts = "**/api/model-routing"

        def refuse(route):
            route.fulfill(status=400, json={"ok": False, "saved": False, "error": "Fixture has no local server."})

        page.route(posts, refuse)
        try:
            with page.expect_request(lambda request: request.method == "POST" and request.url.endswith("/api/model-routing")) as write:
                rules.locator("[data-editor-save]").click()
            policy = write.value.post_data_json["policy"]
            assert policy["evaluator"] == {"model": local, "use_local": True}, policy
            assert [(option["model"], option["use_local"]) for option in policy["options"]] == [(local, True)], policy
        finally:
            page.unroute(posts, refuse)
    finally:
        page.unroute(state_path, state)


def _look_at_queued(browser, url: str, look: _Look, live: dict) -> None:
    """A fresh consumer sees the queued wire before any model has been chosen; the host's queue is tested separately."""
    from playwright.sync_api import expect

    page = browser.new_page(**DESK)
    task = live["episode"]["task_id"]
    held = {**live, "activity": "queued", "lead": {"basis": "rules", "model": "", "use_local": False}}
    held.pop("model_routing_result", None)

    def state(route):
        response = route.fetch()
        body = response.json()
        works = [row for row in body.get("works", []) if (row.get("episode") or {}).get("task_id") != task]
        route.fulfill(response=response, json={**body, "works": [*works, held]})

    page.route("**/api/state*", state)
    _reopen_without_progress_model(page, task)
    try:
        page.goto(url, wait_until="domcontentloaded")
        card = f'#chat-messages .chat-live-card[data-task-id="{task}"]'
        model = page.locator(f"{card} [data-live-model] .card-model-fact")
        expect(model).to_have_text("By my rules", timeout=20_000)
        look.take(page, "rules", "desk", "card-queued", card, ready=lambda: _show_card(page, card))
    finally:
        page.close()


def _look_at_unapplied(page, look: _Look, provider: Provider) -> None:
    from playwright.sync_api import expect

    _chat(page)
    provider.hold(BYPASSED)
    page.fill("#chat-input", BYPASSED)
    page.click("#chat-send")
    try:
        assert provider.held(BYPASSED), "work did not reach its ordinary model after the routing error"
        assert set(provider.models_of(BYPASSED)) == {"mock-main"}

        def failed(state):
            return next((work for work in state.get("works", []) if (work.get("model_routing_result") or {}).get("status")
                         == "unavailable"), None)

        state = _until(page, failed, "no recorded routing fallback")
        task = failed(state)["episode"]["task_id"]
        card = _details(page, task)
        expect(page.locator(f"{card} .card-model-why")).to_contain_text("your model rules were not applied")
        look.take(page, "rules", "desk", "card-unapplied", card, ready=lambda: _show_card(page, card))
    finally:
        provider.release(BYPASSED)
    _answered(page, "chat", BYPASSED)
    _idle(page)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_by_my_rules_chooses_the_lead_of_a_new_task(direct_server_with_data, engine, monkeypatch, tmp_path):  # noqa: F811
    from playwright.sync_api import sync_playwright

    server = direct_server_with_data
    server["stop_server"]()
    settings_path = server["data_dir"] / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings.update(OUROBOROS_MODEL=MAIN, OUROBOROS_MODEL_LIGHT=LIGHT, OUROBOROS_MODEL_FALLBACKS=f"{SOURCE}::mock-fallback",
                    OUROBOROS_MODEL_MAX_CONCURRENCY=2, OUROBOROS_TASK_REVIEW_MODE="off", OUROBOROS_SAFETY_MODE="off",
                    OUROBOROS_SUBAGENTS=json.dumps({"enabled": False, "items": []}))
    save_provider_settings(server["data_dir"], settings)
    _install_router(server["data_dir"])
    provider = Provider()
    # Plain functions, so the handler class binds each request's handler as their argument.
    monkeypatch.setattr(fixtures_mock_llm._Handler, "do_POST", lambda handler: provider.post(handler))
    monkeypatch.setattr(fixtures_mock_llm._Handler, "do_GET", lambda handler: provider.get(handler), raising=False)
    server["start_server"]()
    evidence = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path))) / engine
    evidence.mkdir(parents=True, exist_ok=True)
    base = os.environ.get("OUROBOROS_UI_BASE_WEB", "").strip()
    base_root = None
    if base:
        base_root = pathlib.Path(base).expanduser().resolve()
        base_root = base_root if (base_root / "index.html").is_file() else base_root / "web"
        assert (base_root / "index.html").is_file(), f"OUROBOROS_UI_BASE_WEB names no web folder: {base}"
    look = _Look(evidence, engine=engine, freeze=base_root is not None)
    seen: dict = {}
    refused: list = []
    writes: list = []
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, **DESK)
        frames, echoes = _watch_wire(page)
        page.on("request", lambda request: writes.append((request.url.split("/api/", 1)[1], json.loads(request.post_data or "{}")))
                if request.method == "POST" and ("/api/model-routing" in request.url or "/api/owner/chat-model" in request.url) else None)
        try:
            page.goto(server["url"], wait_until="domcontentloaded")
            _theme(page, "dark")
            on = _post(page, f"/api/skills/{SKILL}/toggle", {"enabled": True})
            assert on.get("enabled") is True, on
            _until(page, lambda state: any(row.get("id") == ROUTER and row.get("available")
                                           for row in _routing(state).get("routers", [])), "the router skill never ran")
            page.reload(wait_until="domcontentloaded")
            _capsule_ready(page, CAPSULE)
            assert _routing(_state(page)).get("policy") is None, "no rules exist yet"
            provider.hold(BUSY)
            page.fill("#chat-input", BUSY)
            page.click("#chat-send")
            assert provider.held(BUSY), "the existing Main work never reached its held call"

            # --- 1. The sheet offers the rules before any exist; pressed, they open their page, asked by this chat.
            _sheet(page)
            page.wait_for_selector(RULES_ROW, timeout=20_000)
            row = _sheet_row(page.evaluate(_SHEET), "rules")
            seen["unset_row"] = row
            assert row and row["id"] == "By my rules" and row["facts"] == "Not set up yet" and not row["selected"], row
            assert page.evaluate(_RULES_ROW, RULES_ROW) == {"edit": False, "apart": True}, "no Edit before rules exist"
            look.take(page, "rules", "desk", "sheet-unset", ".ui-popup.model-sheet", ready=lambda: _sheet(page))
            _sheet(page)
            page.click(f"{RULES_ROW} .chat-model-cell")
            rules = settings_page(page, "models/rules")
            rules.wait_for(state="visible", timeout=20_000)
            field = rules.locator("[data-rules-text]")
            field.wait_for(state="visible", timeout=30_000)
            # A first set starts on the model Main runs now, alone, so it is the default; no router model is guessed.
            rules.locator("[data-leads] .models-route-row").first.wait_for(timeout=20_000)
            assert rules.locator("[data-leads] .models-route-row").count() == 1
            assert "mock-main" in rules.locator("[data-leads]").inner_text()
            assert rules.locator("[data-router] .ui-row-title").inner_text().strip() == "Not chosen yet"
            assert rules.locator("[data-editor-save]").inner_text().strip() == "Save and use in the Main chat"

            # --- 2. The owner's words, one more model that may lead, the router model: one Save, after the question.
            field.fill(WORDS)
            rules.locator("[data-lead-add]").click()
            page.wait_for_selector(_row(OTHER), timeout=20_000)
            page.click(f"{_row(OTHER)} .chat-model-cell")
            page.wait_for_function("() => document.querySelectorAll('[data-settings-page=\"models/rules\"] [data-leads] .models-route-row').length === 2",
                                   timeout=10_000)
            first = rules.locator("[data-leads] .models-route-row").first
            assert "mock-main" in first.inner_text() and first.locator("[data-default]").is_checked(), "Main's model stays the default"
            assert rules.locator("[data-default]:checked").count() == 1
            rules.locator("[data-router] [data-model-pick]").click()
            page.wait_for_selector(_row(LIGHT), timeout=20_000)
            page.click(f"{_row(LIGHT)} .chat-model-cell")
            page.wait_for_function("() => document.querySelector('[data-settings-page=\"models/rules\"] [data-router] .ui-row-title')?.innerText.includes('mock-light')",
                                   timeout=10_000)
            ticked = rules.locator("[data-read]:checked").evaluate_all("(boxes) => boxes.map((box) => box.dataset.read)")
            assert ticked == ["conversation", "decisions", "attachments"], ticked
            assert rules.locator("[data-rules-fallback]").inner_text() == (
                "If the router picks no model, the rules use their default. "
                "If routing fails or the budget rules out that default, the chat falls back to its usual model. "
                "If any recipient needs confirmation, the task won’t start."
            )
            look.take(page, "rules", "desk", "rules-draft", '#page-settings [data-settings-page="models/rules"]')
            result = rules.locator("[data-editor-result]")
            before = result.inner_text().strip()
            rules.locator("[data-editor-save]").click()
            page.wait_for_selector(".confirm-dialog [data-confirm-ok]", timeout=20_000)
            assert page.locator("#confirm-dialog-title").inner_text().strip() == "What each model will receive"
            assert page.locator(f"{DIALOG} [data-confirm-body]").inner_text().strip() == "Confirm to allow these requests."
            told = page.locator("[data-confirm-content]").inner_text()
            seen["first_question"] = told
            assert "mock-light" in told and "mock-other" in told, told
            assert "code, one or more model requests" in told and "The task pays for its requests" in told, told
            look.take(page, "rules", "desk", "receive-first", ".confirm-dialog")
            seen["desk_receive_end"] = _disclosure_end(page, must_scroll=True)
            look.take(page, "rules", "desk", "receive-end", DIALOG)
            assert page.locator(".confirm-dialog [data-confirm-ok]").inner_text().strip() == "Confirm and save"
            # No state publication can bring either write to this page before its own handoff and first Send.
            page.route("**/api/state*", lambda route: route.abort())
            with page.expect_response(lambda reply: reply.url.endswith("/api/owner/chat-model") and reply.ok) as choice_response:
                page.click(".confirm-dialog [data-confirm-ok]")
            choice = choice_response.value.json()
            assert re.fullmatch(r"[0-9a-f]{24}", choice["choice_token"]), choice
            page.wait_for_function(_ANSWERED, arg=before, timeout=30_000)
            assert result.inner_text().strip() == "Saved. The Main chat is on your model rules now.", result.inner_text()
            state = page.request.get(f"{server['url'].rstrip('/')}/api/state", timeout=30_000).json()
            routing = _routing(state)
            seen["routing"] = routing
            policy = routing.get("policy") or {}
            assert policy.get("router") == ROUTER and policy.get("rules") == WORDS, policy
            assert [(row["model"], row["use_local"]) for row in policy["options"]] == [(MAIN, False), (OTHER, False)], policy
            assert policy["evaluator"] == {"model": LIGHT, "use_local": False}, policy
            assert not routing.get("needs_confirmation"), routing
            assert state["main_chat"]["model_choice"]["kind"] == "rules", state["main_chat"]
            assert [path for path, _ in writes] == ["model-routing", "model-routing", "owner/chat-model"], writes
            assert writes[-1][1].get("kind") == "rules" and writes[-1][1].get("scope") == "main_chat", writes
            assert writes[-1][1].get("routing_revision") == routing["revision"], ("the chat takes the rules it was shown", writes)

            # --- 3. The chat names the rules, no model; Send says the message starts a new task under them.
            _chat(page)
            page.wait_for_function("(sel) => document.querySelector(sel + ' .chat-capsule-value')?.textContent === 'By my rules'",
                                   arg=CAPSULE, timeout=20_000)
            capsule = page.evaluate(_CAPSULE, CAPSULE)
            seen["capsule"] = capsule
            assert page.get_attribute(CAPSULE, "data-attention") == "false", "ready rules need nothing of the owner"
            fit = page.evaluate(_FIT, f"{CAPSULE} .chat-capsule-value")
            assert fit["whole"] and fit["inside"] and fit["wide"] <= 0, fit
            command = "/status"
            page.fill("#chat-input", command)
            assert page.locator("#chat-send").inner_text() == "Send"
            page.click("#chat-send")
            page.wait_for_function("() => document.querySelector('#chat-input').value === ''", timeout=20_000)
            assert "new_work" not in next(frame for frame in frames if frame.get("content") == command)
            page.fill("#chat-input", f"{MARKER} please use mock-other")
            page.wait_for_function("() => document.querySelector('#chat-send').textContent.trim() === 'New task'", timeout=10_000)
            assert page.get_attribute("#chat-send", "title") == "Send as a new task under your model rules"

            # --- 4. The router chooses; the work runs on its choice and says so, as the server records it.
            provider.hold(MARKER)
            page.click("#chat-send")
            page.wait_for_function("() => document.querySelector('#chat-input').value === ''", timeout=20_000)
            [sent] = [frame for frame in frames if MARKER in frame.get("content", "")]
            assert sent["new_work"] == choice["choice_token"], sent
            echo = _echo_for(page, echoes, sent["client_message_id"])
            assert echo["new_work"] is True, echo
            seen["accepted_new_work"] = {"sent": sent, "echo": echo}
            provider.release(BUSY)  # now the saved new task can proceed even if it was queued behind the old turn
            page.unroute("**/api/state*")
            assert provider.held(MARKER), "the new task never reached its held call"
            assert provider.models_of(MARKER)[:1] == ["mock-other"], provider.models_of(MARKER)
            task_id = page.wait_for_function("() => Array.from(document.querySelectorAll('#chat-messages .chat-live-card'))"
                                             ".find(card => card.querySelector('.card-model-fact')?.innerText.includes('mock-other'))"
                                             "?.dataset.taskId", timeout=60_000).json_value()
            card = f'#chat-messages .chat-live-card[data-task-id="{task_id}"]'
            page.wait_for_function("(sel) => Boolean(document.querySelector(sel + ' .card-model-why .card-model-words')?.innerText.trim())",
                                   arg=card, timeout=30_000)
            running = page.evaluate(_CARD, card)
            seen["running"] = running
            assert running["why"] == "by your rules", running
            work = _work_of(_state(page), running["task"])
            seen["work"] = work
            assert work and work["lead"]["model"] == OTHER and work["lead"]["basis"] == "rules", work
            routed = work.get("model_routing_result") or {}
            assert routed.get("status") == "selected" and routed.get("model") == OTHER, routed
            assert "names mock-other" in str(routed.get("reason") or ""), ("the router's own reason", routed)
            card = _details(page, running["task"])
            said = page.evaluate(_AGENT_MODEL, card)
            seen["agent_model"] = said
            assert said and "your model rules chose mock-other: " in said and "names mock-other" in said, said
            look.take(page, "rules", "desk", "card-running", card)
            _look_at_queued(browser, server["url"], look, work)

            # --- 5. Reopened, the sheet marks the rules chosen and counts their models; Edit opens their page.
            _sheet(page)
            row = _sheet_row(page.evaluate(_SHEET), "rules")
            seen["ready_row"] = row
            assert row and row["selected"] and row["facts"] == "2 models, mock-main by default", row
            assert page.evaluate(_RULES_ROW, RULES_ROW) == {"edit": True, "apart": True}
            _close_sheet(page)
            provider.release(MARKER)
            _answered(page, "chat", MARKER)
            _idle(page)
            assert set(provider.models_of(MARKER)) == {"mock-other"}, provider.models_of(MARKER)
            assert set(provider.models_of(BUSY)) == {"mock-main"}
            task = page.evaluate("async (id) => (await fetch(`/api/tasks/${encodeURIComponent(id)}`, { cache: 'no-store' })).json()",
                                 running["task"])
            assert (task.get("model_routing_result") or {}).get("status") == "selected", task
            page.fill("#chat-input", AFTER)
            assert page.locator("#chat-send").inner_text() == "Send"
            page.click("#chat-send")
            _answered(page, "chat", AFTER)
            [ordinary] = [frame for frame in frames if AFTER in frame.get("content", "")]
            assert "new_work" not in ordinary

            # --- 6. A Save the owner cancels at the question changes nothing.
            open_settings(page, "models/rules")
            rules.locator("[data-read=\"memory\"]").check()
            rules.locator("[data-editor-save]").click()
            page.wait_for_selector(".confirm-dialog [data-confirm-cancel]", timeout=20_000)
            assert page.locator(f"{DIALOG} [data-confirm-body]").inner_text() == "Confirm to allow these requests."
            look.take(page, "rules", "desk", "receive", ".confirm-dialog")
            page.click(".confirm-dialog [data-confirm-cancel]")
            page.wait_for_function("() => !document.querySelector('.confirm-dialog')", timeout=10_000)
            assert _routing(_state(page))["revision"] == routing["revision"], "a cancelled Save saved nothing"
            assert writes[-1][0] == "model-routing" and len([path for path, _ in writes if path == "model-routing"]) == 3, writes
            rules.locator("[data-read=\"memory\"]").uncheck()

            # --- 7. For the eye: the places at the owner's window, then on a phone; dark and light.
            look.take(page, "rules", "desk", "rules", '#page-settings [data-settings-page="models/rules"]', frame=True)
            models = open_settings(page, "models")
            models.locator("[data-models-rules]").wait_for(state="visible", timeout=20_000)
            models.locator("[data-models-rules]").scroll_into_view_if_needed()
            assert "2 models, mock-main by default" in models.locator("[data-models-rules]").inner_text()
            look.take(page, "rules", "desk", "models", "[data-models-rules]", frame=True)
            _chat(page)
            look.take(page, "rules", "desk", "sheet", ".ui-popup.model-sheet", frame=True, ready=lambda: _sheet(page))
            _close_sheet(page)
            card = _details(page, running["task"])
            look.take(page, "rules", "desk", "card", card, frame=True, ready=lambda: _show_card(page, card))

            phone = browser.new_page(**PHONE)
            try:
                _reopen_without_progress_model(phone, running["task"])
                phone.goto(server["url"], wait_until="domcontentloaded")
                _capsule_ready(phone, CAPSULE)
                phone.wait_for_function("(sel) => document.querySelector(sel + ' .chat-capsule-value')?.textContent === 'By my rules'",
                                        arg=CAPSULE, timeout=20_000)
                phone.fill("#chat-input", "A different window did not pick a new task")
                assert phone.locator("#chat-send").inner_text() == "Send"
                phone.fill("#chat-input", "")
                look.take(phone, "rules", "phone", "chat", CAPSULE)
                look.take(phone, "rules", "phone", "sheet", ".ui-popup.model-sheet", ready=lambda: _sheet(phone, finger=True))
                _sheet(phone, finger=True)
                sheet = phone.evaluate(_SHEET)
                seen["phone_sheet"] = sheet
                assert sheet["bottom"] and sheet["inside"], sheet
                assert phone.evaluate(_RULES_ROW, RULES_ROW) == {"edit": True, "apart": True}, "Edit stands clear on a phone"
                _close_sheet(phone)
                card = _details(phone, running["task"])
                phone.wait_for_function("sel => document.querySelector(sel + ' [data-live-fact-key=agent-model]')?.innerText.includes('names mock-other')",
                                        arg=card, timeout=20_000)
                settled = phone.evaluate(_AGENT_MODEL, card)
                seen["reopened_agent_model"] = settled
                assert settled and "your model rules chose mock-other: The message names mock-other." in settled, settled
                assert "mock-other" in phone.locator(f"{card} [data-live-fact-key=execution]").inner_text()
                look.take(phone, "rules", "phone", "card", card, ready=lambda: _show_card(phone, card))
                open_settings(phone, "models/rules")
                fit = phone.evaluate(_FIT, '#page-settings [data-settings-page="models/rules"]')
                seen["phone_rules"] = fit
                assert fit and fit["wide"] <= 0, fit
                look.take(phone, "rules", "phone", "rules", '#page-settings [data-settings-page="models/rules"]')
                pocket_rules = settings_page(phone, "models/rules")
                pocket_rules.locator('[data-read="memory"]').check()
                pocket_rules.locator("[data-editor-save]").click()
                phone.wait_for_selector(".confirm-dialog [data-confirm-ok]", timeout=20_000)
                for selector in (".confirm-dialog", ".confirm-dialog [data-confirm-ok]"):
                    shown = phone.evaluate(_FIT, selector)
                    assert shown and shown["inside"] and shown["whole"] and shown["wide"] <= 0, shown
                look.take(phone, "rules", "phone", "receive", ".confirm-dialog")
                seen["phone_receive_end"] = _disclosure_end(phone)
                look.take(phone, "rules", "phone", "receive-end", DIALOG)
                phone.click(".confirm-dialog [data-confirm-cancel]")
            finally:
                phone.close()

            # --- 8. Today's interface against the same server, when the base is given: the same places.
            if base_root is not None:
                now = browser.new_page(**DESK)
                try:
                    _serve_base(now, base_root, server["url"], refused)
                    now.goto(server["url"], wait_until="domcontentloaded")
                    _capsule_ready(now, CAPSULE)
                    look.take(now, "now", "desk", "sheet", ".ui-popup.model-sheet", frame=True, ready=lambda: _sheet(now))
                    _close_sheet(now)
                    card = _details(now, running["task"])
                    look.take(now, "now", "desk", "card", card, frame=True)
                    open_settings(now, "models")
                    look.take(now, "now", "desk", "models", '#page-settings [data-settings-page="models"]', frame=True)
                    look.note("now", "rules", "Today's interface has no page for model rules.")
                finally:
                    now.close()
            _look_at_unapplied(page, look, provider)
            _check_removals(page, look, writes)
            _check_project_apply(page, look)
            _look_at_obstacles_and_local(page, look)
        finally:
            provider.release_all()
            look.write([("sheet", "Model sheet"), ("models", "Settings › Models"), ("rules", "Model rules"),
                        ("card", "Work card")])
            (evidence / "rules-seen.json").write_text(json.dumps({**seen, "base_writes_refused": refused}, indent=1,
                                                                 default=str), encoding="utf-8")
            (evidence / "rules-writes.json").write_text(json.dumps(writes, indent=1), encoding="utf-8")
            (evidence / "rules-models.json").write_text(json.dumps(
                [{"model": body.get("model"), "marker": provider.marker_of(body)} for body in provider.received]), encoding="utf-8")
            for name in ("events.jsonl", "supervisor.jsonl"):
                log = server["data_dir"] / "logs" / name
                if log.exists():
                    (evidence / f"rules-{name}").write_text(
                        "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-400:]), encoding="utf-8")
            try:
                (evidence / "rules-state.json").write_text(json.dumps(_state(page), indent=1, default=str), encoding="utf-8")
                (evidence / "rules-page.txt").write_text(page.locator("body").inner_text(), encoding="utf-8")
                page.screenshot(path=str(evidence / "rules-last.png"))
            except Exception:  # noqa: BLE001 - diagnostics only: the page may be gone
                pass
            browser.close()
