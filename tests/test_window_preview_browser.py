"""App Cast on a running task's card, on the real page: one quiet view of the exact task's window, its guide mark.

Owner, 15.12.2026: «превью - мне нравится, давай заберем (это я про app cast)». The real page, its ``/api/state``
answered from the card stand (tests/_card_model_stand.py) with one member state naming its window's session
(``works[].members.states[task].window_preview``, the member's own ``task_attempt``), the window's reads
(``GET /api/tasks/{task}/window-preview``) answered here from synthetic PNGs, and the desktop bridge's ticket call
recorded. Walked: closed by default (no ticket, no read); opening asks one ticket with integer attempt and room, then
reads with all four query parameters from ``after=0``, the ticket and the page's profile scope; a live frame's pixels;
a guide snapshot older than the live frame, its mark over the very pixel it names, then moved by a 204 on the same
picture; live again; a window of another shape and a 503 that never move the card; a translucent frame that replaces
the last; Close while a read is out, whose late answer paints nothing; 409. A browser tab without the bridge says
quietly that the view opens in the desktop app. Frames in both themes at the owner's two pane widths and on a phone.
"""
from __future__ import annotations

import json
import os
import pathlib
import struct
import zlib
from urllib.parse import parse_qs, urlsplit

import pytest

from tests._card_model_stand import LAYOUTS, Stand, _launch, _open, _serve, _show
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 - pytest fixture import

pytestmark = [pytest.mark.ui_browser]

TASK = "t-own"
SESSION = "5" * 8 + "a" * 24
TICKET = "c" * 64
CARD = f'.chat-live-card[data-task-id="{TASK}"]'
# The desktop bridge as pywebview injects it, recording each ticket call's argument types.
BRIDGE = """
window.__ticketCalls = [];
window.pywebview = { api: { window_preview_ticket(...args) {
    window.__ticketCalls.push(args.map((value) => [typeof value, value]));
    return Promise.resolve('%s');
} } };
""" % TICKET


def _png(width: int, height: int, paint, alpha: bool = False) -> bytes:
    """A PNG of `paint(x, y)` colours: RGB, or RGBA with `alpha`."""
    raw = b"".join(b"\x00" + b"".join(bytes(paint(x, y)) for x in range(width)) for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 6 if alpha else 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")


def _inside(x, y, box):
    return box[0] <= x < box[2] and box[1] <= y < box[3]


BLUE, GREEN, GREY, RED, YELLOW, PURPLE, TEAL = (32, 80, 192), (40, 200, 90), (120, 120, 120), (220, 40, 40), (240, 210, 40), (130, 60, 170), (30, 160, 160)
SEND, CANCEL = (100, 200, 160, 230), (280, 40, 320, 60)  # the guide snapshot's two targets: x0, y0, x1, y1
LIVE = _png(480, 300, lambda x, y: GREEN if _inside(x, y, (360, 60, 400, 100)) else BLUE)
GUIDE = _png(480, 300, lambda x, y: RED if _inside(x, y, SEND) else YELLOW if _inside(x, y, CANCEL) else GREY)
LIVE_AGAIN = _png(480, 300, lambda x, y: PURPLE)
PORTRAIT = _png(300, 400, lambda x, y: TEAL)
CLEAR = _png(480, 300, lambda x, y: (0, 0, 0, 0), alpha=True)


class Cast:
    """The core's side of the window's reads: what the window shows now, every read it was asked, held ones."""

    def __init__(self) -> None:
        self.now: dict = {"status": 503}
        self.reads: list = []
        self.hold = False
        self.held: list = []

    def show(self, seq: int, png: bytes, width: int, height: int, point=None, age: int = 140) -> None:
        self.now = {"status": 200, "seq": seq, "png": png, "width": width, "height": height, "point": point, "age": age}

    def handle(self, route) -> None:
        url = urlsplit(route.request.url)
        query = {key: values[0] for key, values in parse_qs(url.query).items()}
        headers = route.request.headers
        self.reads.append({"path": url.path, "query": query, "ticket": headers.get("x-window-preview"),
                           "scope": headers.get("x-profile-scope")})
        if self.hold:
            self.held.append((route, query))
            return
        self.answer(route, query)

    def answer(self, route, query) -> None:
        now = self.now
        if now["status"] != 200:
            route.fulfill(status=now["status"], body="")
            return
        meta = {"session_id": SESSION, "seq": now["seq"], "image_width": now["width"], "image_height": now["height"],
                "frame_age_ms": now["age"], "app": "TextEdit", "window_id": 41, "point": now["point"]}
        headers = {"X-Window-Frame": json.dumps(meta, ensure_ascii=True), "Cache-Control": "no-store"}
        if query.get("after") == str(now["seq"]):
            route.fulfill(status=204, headers=headers, body=b"")
        else:
            route.fulfill(status=200, headers={**headers, "Content-Type": "image/png"}, body=now["png"])


class CastStand(Stand):
    """The card stand with one member that names its window's session, as WorkMemberState publishes it."""

    def state(self, real: dict) -> dict:
        body = super().state(real)
        for work in body["works"]:
            member = work.get("members", {}).get("states", {}).get(TASK)
            if member is not None:
                member.update(task_attempt=0, window_preview=SESSION)
        return body


_LOOK = """(card) => {
    const root = document.querySelector(card);
    const q = (sel) => root?.querySelector(sel);
    const toggle = q('[data-window-preview-toggle]'), panel = q('[data-window-preview]'), canvas = q('[data-window-preview-frame]');
    const point = q('[data-window-preview-point]'), status = q('[data-window-preview-status]'), note = q('[data-window-preview-note]');
    const rect = (node) => { const b = node?.getBoundingClientRect(); return b ? [b.left, b.top, b.right, b.bottom].map((v) => Math.round(v * 10) / 10) : null; };
    let mark = null;
    if (canvas && canvas.width && point && !point.hidden) {
        const c = canvas.getBoundingClientRect(), p = point.getBoundingClientRect();
        const x = Math.min(canvas.width - 1, Math.floor((p.left - c.left) * canvas.width / c.width));
        const y = Math.min(canvas.height - 1, Math.floor((p.top - c.top) * canvas.height / c.height));
        mark = { x, y, rgba: [...canvas.getContext('2d').getImageData(x, y, 1, 1).data],
            label: q('.chat-live-window-point-label')?.textContent || '', labelBox: rect(q('.chat-live-window-point-label')) };
    }
    return {
        toggles: document.querySelectorAll('[data-window-preview-toggle]:not([hidden])').length,
        toggle: toggle && !toggle.hidden ? { expanded: toggle.getAttribute('aria-expanded'), text: toggle.textContent.trim(),
            controls: toggle.getAttribute('aria-controls') === panel?.id, box: rect(toggle) } : null,
        note: note && !note.hidden ? note.textContent.trim() : null,
        open: Boolean(panel && !panel.hidden),
        canvas: canvas ? [canvas.width, canvas.height] : null,
        canvasBox: rect(canvas), box: rect(q('.chat-live-window-box')), cardBox: rect(root),
        status: status?.textContent.trim() || '', state: status?.dataset.state || '',
        pointHidden: point ? point.hidden : null, mark,
        name: canvas?.getAttribute('aria-label') || '',
        wide: document.documentElement.scrollWidth - innerWidth,
    };
}"""

_PIXEL = """([card, x, y]) => {
    const canvas = document.querySelector(card)?.querySelector('[data-window-preview-frame]');
    return canvas && canvas.width ? [...canvas.getContext('2d').getImageData(x, y, 1, 1).data] : null;
}"""


def _near(rgba, rgb, alpha=255, slack=8) -> bool:
    return rgba is not None and all(abs(a - b) <= slack for a, b in zip(rgba, (*rgb, alpha)))


def _theme(page, theme: str) -> None:
    page.evaluate("(t) => window.ouroTheme.set(t)", theme)
    page.wait_for_function("(t) => document.documentElement.dataset.theme === t", arg=theme)
    page.wait_for_timeout(150)


def _walk(page, url: str, shots: pathlib.Path, tag: str, transcript: int | None) -> None:
    cast = Cast()
    page.unroute_all()
    _serve(page, CastStand())
    page.route("**/api/tasks/*/window-preview*", cast.handle)
    _open(page, url, tag, transcript)
    assert page.evaluate("() => import('/static/modules/window_preview.js').then((m) => typeof m.createWindowStream)") == "function", \
        "the page under test is this change's"

    def look() -> dict:
        seen = page.evaluate(_LOOK, CARD)
        assert seen["wide"] <= 0, (tag, seen)
        return seen

    def until(expression: str, what: str) -> dict:
        page.wait_for_function(f"(card) => {{ const root = document.querySelector(card); {expression} }}", arg=CARD, timeout=10_000)
        return look()

    def shoot(name: str) -> None:
        _show(page, TASK)
        for theme in ("dark", "light"):
            _theme(page, theme)
            page.screenshot(path=str(shots / f"{tag}-{name}-{theme}.png"), animations="disabled")
        _theme(page, "dark")

    # 1. Closed by default: the door on this card alone, no ticket asked, nothing read.
    seen = until("return root?.querySelector('[data-window-preview-toggle]:not([hidden])');", "door")
    assert seen["toggles"] == 1 and seen["toggle"]["expanded"] == "false" and seen["toggle"]["controls"], seen
    assert seen["toggle"]["text"] == "Window" and not seen["open"] and seen["note"] is None, seen
    assert page.evaluate("() => window.__ticketCalls.length") == 0 and cast.reads == [], cast.reads
    shoot("1-closed")

    # 2. Opened: one ticket with integer attempt and room, then a read with all four parameters from after=0.
    cast.show(5, LIVE, 480, 300)
    page.locator(f"{CARD} [data-window-preview-toggle]").click()
    seen = until("const c = root.querySelector('[data-window-preview-frame]'); return c.width === 480 && c.height === 300;", "live")
    calls = page.evaluate("() => window.__ticketCalls")
    assert calls == [[["string", TASK], ["number", 0], ["number", 1], ["string", SESSION]]], calls
    first = cast.reads[0]
    assert first["path"] == f"/api/tasks/{TASK}/window-preview", first
    assert first["query"] == {"attempt": "0", "room": "1", "session": SESSION, "after": "0"}, first
    scope = page.evaluate("() => import('/static/modules/chat_preview.js').then((m) => m.documentScope(document))")
    assert first["ticket"] == TICKET and first["scope"] == scope, (first, scope)
    assert seen["open"] and seen["toggle"]["expanded"] == "true" and seen["status"] == "Live · TextEdit" and seen["state"] == "live", seen
    assert seen["pointHidden"] and _near(page.evaluate(_PIXEL, [CARD, 380, 80]), GREEN) and _near(page.evaluate(_PIXEL, [CARD, 10, 10]), BLUE)
    height = seen["cardBox"][3] - seen["cardBox"][1]
    page.wait_for_timeout(700)
    later = [read["query"]["after"] for read in cast.reads[1:]]
    assert later and set(later) == {"5"}, later  # the same frame is asked after its seq: 204s, one at a time
    assert len(cast.reads) <= 1 + 700 // 200 + 1, len(cast.reads)  # never faster than one read every 200 ms
    shoot("2-live")

    # 3. A guide: the snapshot the agent pointed on, older than the live frame, its mark over the target's own pixel.
    cast.show(3, GUIDE, 480, 300, point={"x": 130, "y": 215, "label": "Send"}, age=2_400)
    seen = until("return root.querySelector('[data-window-preview-status]').dataset.state === 'guide';", "guide")
    assert seen["status"] == "Guide · snapshot, no click · 2 s ago · TextEdit", seen
    assert seen["mark"]["label"] == "Send" and _inside(seen["mark"]["x"], seen["mark"]["y"], SEND) and _near(seen["mark"]["rgba"], RED), seen
    label, box = seen["mark"]["labelBox"], seen["box"]
    assert box[0] <= label[0] and label[2] <= box[2] and box[1] <= label[1] and label[3] <= box[3], (label, box)
    assert "Send" in seen["name"] and seen["cardBox"][3] - seen["cardBox"][1] == height, seen
    shoot("3-guide")

    # 4. A 204 on the same picture moves the mark; the picture stays the snapshot.
    cast.show(3, GUIDE, 480, 300, point={"x": 300, "y": 50, "label": "Cancel"}, age=3_100)
    seen = until("return root.querySelector('.chat-live-window-point-label').textContent === 'Cancel';", "moved")
    assert _inside(seen["mark"]["x"], seen["mark"]["y"], CANCEL) and _near(seen["mark"]["rgba"], YELLOW), seen
    assert _near(page.evaluate(_PIXEL, [CARD, 130, 215]), RED), "the snapshot under the moved mark is the same picture"
    assert any(read["query"]["after"] == "3" for read in cast.reads), "the move came as a 204 after the snapshot's seq"

    # 5. Live again, then a window of another shape: contained in the same box, the card does not move.
    cast.show(6, LIVE_AGAIN, 480, 300)
    seen = until("return root.querySelector('[data-window-preview-status]').dataset.state === 'live';", "live again")
    assert seen["pointHidden"] and _near(page.evaluate(_PIXEL, [CARD, 200, 150]), PURPLE), seen
    cast.show(7, PORTRAIT, 300, 400)
    seen = until("return root.querySelector('[data-window-preview-frame]').height === 400;", "portrait")
    assert seen["canvasBox"][2] - seen["canvasBox"][0] < seen["box"][2] - seen["box"][0], seen  # contained, not stretched
    assert seen["cardBox"][3] - seen["cardBox"][1] == height, seen

    # 6. A translucent frame replaces the last one; it never lies over it.
    cast.show(8, LIVE, 480, 300)
    until("const c = root.querySelector('[data-window-preview-frame]'); return c.width === 480;", "opaque")
    cast.show(9, CLEAR, 480, 300)
    page.wait_for_function("([card]) => { const c = document.querySelector(card).querySelector('[data-window-preview-frame]');"
                           " return c.width && c.getContext('2d').getImageData(380, 80, 1, 1).data[3] === 0; }", arg=[CARD], timeout=10_000)

    # 7. 503: the pixels go and the card says so, at the same height; the view asks again by itself.
    cast.now = {"status": 503}
    seen = until("return root.querySelector('[data-window-preview-status]').dataset.state === 'unavailable';", "503")
    assert seen["canvas"] == [0, 0] and seen["status"] == "Window unavailable · retrying", seen
    assert page.locator(f"{CARD} [data-window-preview-status]").evaluate("el => el.scrollWidth <= el.clientWidth")
    assert seen["cardBox"][3] - seen["cardBox"][1] == height, seen
    shoot("4-unavailable")
    cast.show(10, LIVE, 480, 300)
    until("return root.querySelector('[data-window-preview-frame]').width === 480;", "back")

    # 8. Close while a read is out: the view is blank and closed at once; the late answer paints nothing, nothing more is read.
    cast.hold = True
    page.wait_for_function("() => true")
    for _ in range(20):
        if cast.held:
            break
        page.wait_for_timeout(100)
    assert cast.held, "a read is out"
    page.locator(f"{CARD} [data-window-preview-toggle]").click()
    seen = look()
    assert not seen["open"] and seen["toggle"]["expanded"] == "false" and seen["canvas"] == [0, 0], seen
    asked = len(cast.reads)
    cast.hold = False
    for route, query in cast.held:
        cast.answer(route, query)
    cast.held.clear()
    page.wait_for_timeout(800)
    seen = look()
    assert not seen["open"] and seen["canvas"] == [0, 0] and len(cast.reads) == asked, (seen, len(cast.reads), asked)

    # 9. Opened again: a new ticket; then 409 ends the view and nothing more is read.
    page.locator(f"{CARD} [data-window-preview-toggle]").click()
    until("return root.querySelector('[data-window-preview-frame]').width === 480;", "reopened")
    assert len(page.evaluate("() => window.__ticketCalls")) == 2
    cast.now = {"status": 409}
    seen = until("return root.querySelector('[data-window-preview-status]').dataset.state === 'ended';", "409")
    assert seen["canvas"] == [0, 0] and seen["status"] == "This window view has ended", seen
    asked = len(cast.reads)
    page.wait_for_timeout(700)
    assert len(cast.reads) == asked


def _no_bridge(page, url: str, shots: pathlib.Path, tag: str, transcript: int | None) -> None:
    """A browser tab: the offered card says, quietly, that its window shows in the desktop app; nothing is read."""
    cast = Cast()
    page.unroute_all()
    _serve(page, CastStand())
    page.route("**/api/tasks/*/window-preview*", cast.handle)
    _open(page, url, tag, transcript)
    page.wait_for_function("(card) => document.querySelector(card)?.querySelector('[data-window-preview-note]:not([hidden])')",
                           arg=CARD, timeout=10_000)
    seen = page.evaluate(_LOOK, CARD)
    assert seen["note"] == "Its window shows in the desktop app" and seen["toggles"] == 0 and not seen["open"], seen
    assert page.evaluate("() => document.querySelectorAll('[data-window-preview-note]:not([hidden])').length") == 1
    assert cast.reads == []
    _show(page, TASK)
    page.screenshot(path=str(shots / f"{tag}-browser-tab.png"), animations="disabled")


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_running_tasks_window_on_its_card_and_the_guide_over_its_own_picture(direct_server_with_data, engine, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    shots = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path))) / "window-preview"
    shots.mkdir(parents=True, exist_ok=True)
    url = direct_server_with_data["url"]
    errors: list = []
    with sync_playwright() as pw:
        for tag, transcript, phone in LAYOUTS:
            context = ({"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True} if phone
                       else {"viewport": {"width": 1000 if transcript > 400 else 360, "height": 900}})
            browser, page = _launch(pw, engine, **context)
            page.on("pageerror", lambda error: errors.append(str(error)))
            try:
                page.add_init_script(BRIDGE)
                _walk(page, url, shots, f"{engine}-{tag}", transcript)
            finally:
                browser.close()
        browser, page = _launch(pw, engine, viewport={"width": 1000, "height": 900})
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            _no_bridge(page, url, shots, f"{engine}-desk581", 581)
        finally:
            browser.close()
    (shots / f"{engine}-errors.json").write_text(json.dumps(errors, indent=1), encoding="utf-8")
    assert errors == [], errors
