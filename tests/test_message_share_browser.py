"""Share over the static SPA in a real engine (no runtime): a saved Ouroboros answer's Share opens the sheet on exactly
what would leave; Copy, the system share sheet and Download pass the shown Text or the Card's own PNG on; Choose
excerpt takes whole parts or the exact words selected inside the preview; a table refuses the Card with its reason;
Escape and Panic close it. In a synthetic Telegram client (Bot API 8.0 shape, not a real Telegram app) the bot is
asked for exactly the shown words, the picker's outcome is said as Telegram tells it, and a room leaving the screen
while the message is prepared closes the sheet so the late answer opens no picker. 1100 px and 390 px, both themes."""
from __future__ import annotations

import base64
import contextlib
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.ui_way_out import assert_shared_close

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

PREPARE = "/api/extensions/telegram/miniapp/prepare-share"
GUIDE = "https://example.org/route?day=1&language=en"
ANSWER = ("Stay by the river: the hills are behind you.\n\n## The route\n\n"
          "1. **Praça do Comércio, 9:30.** Start in the square.\n2. **Ribeira das Naus, 9:45.** Turn right.\n\n"
          f"```sh\n  npm test\n```\n\nMore at [the guide]({GUIDE}).")
TEXT = ("Stay by the river: the hills are behind you.\n\nThe route\n\n"
        "1. Praça do Comércio, 9:30. Start in the square.\n2. Ribeira das Naus, 9:45. Turn right.\n\n"
        f"```sh\n  npm test\n```\n\nMore at the guide ({GUIDE}).")
TABLE = "| Stop | Time |\n|---|---|\n| Belém | 11:00 |"
DEEP = '\n'.join('  ' * level + '- parent' for level in range(20)) + '\n\n' \
    + '\n'.join(' ' * 40 + line for line in ('```text', 'deep payload', '```'))
HISTORY = {"messages": [
    {"role": "user", "text": "Which way along the river?", "chat_id": 1, "source": "web", "ts": "2026-11-09T09:00:00Z",
     "history_id": "h-0", "row_address": "row:1@2026-11-09T09:00:00Z#aaaaaaaaaaaa"},
    {"role": "assistant", "text": ANSWER, "chat_id": 1, "ts": "2026-11-09T09:00:20Z", "history_id": "h-1",
     "row_address": "row:1@2026-11-09T09:00:20Z#bbbbbbbbbbbb"},
    {"role": "assistant", "text": TABLE, "chat_id": 1, "ts": "2026-11-09T09:01:00Z", "history_id": "h-2",
     "row_address": "row:1@2026-11-09T09:01:00Z#cccccccccccc"},
    {"role": "assistant", "text": DEEP, "chat_id": 1, "ts": "2026-11-09T09:02:00Z", "history_id": "h-3",
     "row_address": "row:1@2026-11-09T09:02:00Z#dddddddddddd"},
], "progress": []}

FAKES = """(() => {
    window.__copied = [];
    window.__images = [];
    window.__shared = [];
    Object.defineProperty(navigator, 'clipboard', { configurable: true, value: {
        writeText: async (text) => { window.__copied.push(text); },
        write: async (items) => { window.__images.push(items.length); },
    } });
    Object.defineProperty(navigator, 'canShare', { configurable: true,
        value: (data) => Boolean(data && (typeof data.text === 'string' || (data.files || []).length)) });
    Object.defineProperty(navigator, 'share', { configurable: true, value: async (data) => {
        window.__shared.push({ text: data.text ?? null,
            files: (data.files || []).map((file) => ({ name: file.name, type: file.type, size: file.size })) });
    } });
    // A Telegram client's surface as Bot API 8.0 documents it: a synthetic stand-in, not a Telegram app.
    window.__installTelegram = () => {
        const handlers = {};
        const fire = (name, arg) => (handlers[name] || []).slice().forEach((handler) => handler(arg));
        window.__tg = { shared: [], outcome: 'sent' };
        window.Telegram = { WebApp: {
            initData: 'signed-by-telegram', version: '8.0',
            isVersionAtLeast: (version) => Number(version) <= 8,
            onEvent: (name, handler) => { (handlers[name] ||= []).push(handler); },
            offEvent: (name, handler) => { handlers[name] = (handlers[name] || []).filter((item) => item !== handler); },
            shareMessage: (id, callback) => {
                window.__tg.shared.push(id);
                const outcome = window.__tg.outcome;
                setTimeout(() => {
                    if (outcome === 'sent') { callback?.(true); fire('shareMessageSent'); }
                    else { callback?.(false); fire('shareMessageFailed', { error: outcome }); }
                }, 20);
            },
        } };
    };
})();"""


def open_app(ui, *, width, scheme, history=HISTORY):
    page = ui["page"]
    origin = urlparse(ui["url"]).netloc
    outside: list[str] = []

    def only_this_origin(route):
        url = urlparse(route.request.url)
        # The page's own bytes (WebKit routes a blob: URL too) and its own origin; anything else would leave.
        if url.scheme in {"blob", "data"} or url.netloc == origin:
            route.fallback()
        else:
            outside.append(route.request.url)
            route.abort()
    page.add_init_script(FAKES)
    page.route("**/*", only_this_origin)
    page.route("**/api/chat/history*", lambda route: route.fulfill(
        content_type="application/json", body=json.dumps({**history, "profile_scope": setup_browser.PREVIEW_SCOPE})))
    page.set_viewport_size({"width": width, "height": 750 if width > 620 else 844})
    page.emulate_media(color_scheme=scheme)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#chat-input", state="attached")
    return page, outside


def wait_until(predicate, page, timeout=10):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out"
        page.wait_for_timeout(50)


def sheet_text(page):
    return page.locator(".message-share .message-share-text").evaluate("node => node.textContent")


def ways(page):
    return page.locator(".message-share .message-share-actions [data-share-action]").evaluate_all(
        "nodes => nodes.map((node) => node.dataset.shareAction)")


def status(page):
    return page.locator(".message-share .message-share-status").evaluate("node => node.hidden ? '' : node.textContent")


def save_card(page, name):
    page.wait_for_function("""() => {
        const image = document.querySelector('.message-share-card');
        return image && image.complete && image.naturalWidth > 0;
    }""")
    data = page.evaluate("""async () => {
        const image = document.querySelector('.message-share-card');
        const bytes = new Uint8Array(await (await fetch(image.src)).arrayBuffer());
        let binary = '';
        bytes.forEach((byte) => { binary += String.fromCharCode(byte); });
        return { width: image.naturalWidth, height: image.naturalHeight, shown: image.getAttribute('width'),
            box: image.getBoundingClientRect().width, png: btoa(binary) };
    }""")
    raw = base64.b64decode(data["png"])
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
        (Path(root) / f"{name}.png").write_bytes(raw)
    return data, raw


def test_share_card_draws_inline_code_with_each_space_the_message_wrote(subscription_ui):
    """Markdown → Share → Card in a real engine, read from the card's own drawing calls, never its pixels: inline code
    keeps each space, left to right and in a right-to-left paragraph. The PNG is kept as evidence to look at."""
    answer = {**HISTORY["messages"][1], "text": "Run `X  X` now\n\nהרץ `X  X` עכשיו"}
    page, _ = open_app(subscription_ui, width=1100, scheme="light", history={"messages": [answer], "progress": []})
    page.evaluate("""() => {
        window.__cardText = [];
        const fill = CanvasRenderingContext2D.prototype.fillText;
        CanvasRenderingContext2D.prototype.fillText = function (text, x, ...rest) {
            window.__cardText.push({ text: String(text), x, width: this.measureText(String(text)).width });
            return fill.call(this, text, x, ...rest);
        };
    }""")
    page.locator(".chat-bubble.assistant [data-message-action='share']").click()
    page.locator("[data-share-format='card']").click()
    save_card(page, "share-inline-spaces")
    calls = page.evaluate("window.__cardText")
    texts = [call["text"] for call in calls]
    # Each piece is drawn at its own place: the two spaces of the code are one piece, and the X after them starts
    # where the first X and those two spaces end.
    at = next((i for i in range(len(texts) - 2) if texts[i:i + 3] == ["X", "  ", "X"]), None)
    assert at is not None, texts
    first, gap, second = calls[at:at + 3]
    assert abs(second["x"] - (first["x"] + first["width"] + gap["width"])) < 0.01, (first, gap, second)
    assert "הרץ X  X עכשיו" in texts, texts


def test_share_card_checks_the_words_selected_from_a_formula_paragraph(subscription_ui):
    answer = {**HISTORY["messages"][1], "text": "The distance is given by $$x^2$$."}
    page, _ = open_app(subscription_ui, width=1100, scheme="light", history={"messages": [answer], "progress": []})
    page.locator(".chat-bubble.assistant [data-message-action='share']").click()
    sheet = page.locator(".message-share[open]")
    sheet.locator("[data-share-format='card']").click()
    sheet.locator(".document-reader-status.is-error", has_text="a formula").wait_for()
    sheet.locator("[data-share-action='choose']").click()
    sheet.locator(".message-share-part [data-share-run]").first.evaluate("""span => {
        const range = document.createRange();
        range.setStart(span.firstChild, 0);
        range.setEnd(span.firstChild, 'The distance'.length);
        getSelection().removeAllRanges();
        getSelection().addRange(range);
    }""")
    page.wait_for_function("document.querySelector('.message-share-count').textContent.startsWith('2 of ')")
    sheet.locator("[data-share-action='use']").click()
    save_card(page, "share-words-before-formula")
    sheet.locator("[data-share-format='text']").click()
    assert sheet_text(page) == "The distance"


@pytest.mark.parametrize("width,scheme", [(1100, "light"), (390, "dark")])
def test_share_shows_exactly_what_leaves_and_passes_it_on_by_the_ways_this_device_has(subscription_ui, width, scheme):
    page, outside = open_app(subscription_ui, width=width, scheme=scheme)
    answer = page.locator(".chat-bubble.assistant").first
    share = answer.locator("[data-message-action='share']")
    share.wait_for()
    controls = answer.locator(".chat-message-actions > *").evaluate_all(
        "nodes => nodes.map(node => node.dataset.messageAction || node.className.split(' ')[0])")
    assert controls == ["chat-message-reply", "share", "chat-message-copy"], controls
    assert share.get_attribute("aria-label") == "Share"
    assert page.locator(".chat-bubble.user [data-message-action='share']").count() == 0, "the owner's own words stay"
    # Share → the whole answer as Text: its words, the link's whole address, the code's own spaces; nothing else.
    share.click()
    sheet = page.locator(".message-share[open]")
    sheet.wait_for()
    assert_shared_close(sheet, "[data-share-action='close']", "Close sharing")  # its way out (#4373 item 7)
    assert sheet.locator("[data-share-format='text']").get_attribute("aria-pressed") == "true"
    assert sheet_text(page) == TEXT
    assert "Which way" not in sheet.inner_text(), "the question stays in the chat"
    assert sheet.locator(".message-share-body").evaluate(
        "node => node.classList.contains('is-quiet-focus') && getComputedStyle(node).outlineStyle") == "none", \
        "opened by a pointer: no ring until a key"
    assert ways(page) == ["copy", "share"]
    box = sheet.bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= width + 0.5, box
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    setup_browser.capture(page, f"share-text-{width}-{scheme}")
    sheet.locator("[data-share-action='copy']").click()
    wait_until(lambda: status(page) == "Copied.", page)
    assert page.evaluate("window.__copied") == [TEXT]
    sheet.locator("[data-share-action='share']").click()
    wait_until(lambda: status(page) == "Passed to the share sheet.", page)
    assert page.evaluate("window.__shared") == [{"text": TEXT, "files": []}]
    # Choose excerpt: whole parts by a tap; Use excerpt passes just those on.
    sheet.locator("[data-share-action='choose']").click()
    parts = sheet.locator(".message-share-part")
    parts.first.wait_for()
    assert parts.count() == 6 and parts.first.get_attribute("role") == "checkbox"
    # Every part's box is the shared check box, drawn by the one control (DESIGN "Controls and editable choices").
    boxes = sheet.locator(".message-share-part .message-share-check").evaluate_all(
        "nodes => nodes.map((node) => [node.classList.contains('ui-checkbox'), getComputedStyle(node).appearance])")
    assert boxes == [[True, "none"]] * 6, boxes
    parts.nth(1).click()
    parts.nth(2).click()
    assert parts.nth(2).get_attribute("aria-checked") == "true"
    count = sheet.locator(".message-share-count").inner_text()
    assert count.endswith(" words") and " of " in count, count
    setup_browser.capture(page, f"share-choose-{width}-{scheme}")
    sheet.locator("[data-share-action='use']").click()
    assert sheet_text(page) == "The route\n\n1. Praça do Comércio, 9:30. Start in the square."
    assert sheet.locator(".message-share-count").inner_text().startswith("Excerpt · ")
    # Exact words selected inside the preview survive the press on Use excerpt (the shell clears a page selection
    # under such a press).
    sheet.locator("[data-share-action='choose']").click()
    parts.first.wait_for()
    page.evaluate("""() => {
        const span = [...document.querySelectorAll('.message-share-part [data-share-run]')]
            .find((node) => node.textContent.includes('Start in the square'));
        const text = span.firstChild;
        const start = text.data.indexOf('Start');
        const range = document.createRange();
        range.setStart(text, start);
        range.setEnd(text, start + 'Start in the square'.length);
        getSelection().removeAllRanges();
        getSelection().addRange(range);
    }""")
    page.wait_for_function("document.querySelector('.message-share-count').textContent.startsWith('4 of ')")
    sheet.locator("[data-share-action='use']").click()
    assert sheet_text(page) == "1. Start in the square"
    # Card: the PNG itself, at full size where it fits; Download and the share sheet take that file.
    sheet.locator("[data-share-format='card']").click()
    sheet.locator(".message-share-card").wait_for()
    card, raw = save_card(page, f"share-card-{width}-{scheme}")
    assert raw[:8] == b"\x89PNG\r\n\x1a\n" and card["width"] == 1320 and card["shown"] == "440", card
    assert card["box"] <= width, card
    assert {"download", "share"} <= set(ways(page)), ways(page)
    setup_browser.capture(page, f"share-card-sheet-{width}-{scheme}")
    if width <= 620:
        tops = sheet.locator(".message-share-actions .btn").evaluate_all(
            "nodes => nodes.map((node) => Math.round(node.getBoundingClientRect().top))")
        assert len(set(tops)) == 1, f"the ways out keep one line together: {tops}"
    with page.expect_download() as download:
        sheet.locator("[data-share-action='download']").click()
    assert download.value.suggested_filename == "ouroboros-excerpt.png"
    wait_until(lambda: status(page) == "Download started.", page)
    sheet.locator("[data-share-action='share']").click()
    wait_until(lambda: len(page.evaluate("window.__shared")) == 2, page)
    [file] = page.evaluate("window.__shared[1].files")
    assert file["name"] == "ouroboros-excerpt.png" and file["type"] == "image/png" and file["size"] == len(raw), file
    # Escape closes and the press's own control has the focus again.
    page.keyboard.press("Escape")
    sheet.wait_for(state="detached")
    assert page.evaluate("document.activeElement?.dataset?.messageAction") == "share"
    # A table: Text carries it, the Card says why it cannot; the sheet is as tall as what it shows.
    table = page.locator(".chat-bubble.assistant").nth(1)
    table.locator("[data-message-action='share']").click()
    sheet.wait_for()
    assert sheet_text(page) == "Stop | Time\nBelém | 11:00"
    if width > 620:
        assert sheet.bounding_box()["height"] < 400, sheet.bounding_box()
    sheet.locator("[data-share-format='card']").click()
    note = sheet.locator(".document-reader-status.is-error")
    note.wait_for()
    assert note.inner_text() == "A card cannot show a table. Share it as Text, or choose an excerpt without it."
    assert ways(page) == []
    page.keyboard.press("Escape")
    sheet.wait_for(state="detached")
    # A leaf chosen from a deep Markdown list fits by height but not width. Refuse before creating a clipped PNG.
    page.locator(".chat-bubble.assistant").nth(2).locator("[data-message-action='share']").click()
    sheet.wait_for()
    sheet.locator("[data-share-action='choose']").click()
    sheet.locator('.message-share-part.is-code').click()
    sheet.locator("[data-share-action='use']").click()
    exact = sheet_text(page)
    assert 'deep payload' in exact
    sheet.locator("[data-share-format='card']").click()
    note = sheet.locator('.document-reader-status.is-error')
    note.wait_for()
    assert note.inner_text() == 'This layout is too wide for one readable card. Share it as Text, or choose a simpler excerpt.'
    assert sheet.locator('.message-share-card').count() == 0
    sheet.locator("[data-share-format='text']").click()
    assert sheet_text(page) == exact, 'the whole chosen Text remains available after refusal'
    # Panic closes it.
    page.evaluate("window.dispatchEvent(new CustomEvent('ouro:panic'))")
    sheet.wait_for(state="detached")
    assert not outside, f"nothing was fetched from outside the page: {outside}"


@pytest.mark.parametrize("width,scheme", [(390, "light"), (1100, "dark")])
def test_in_telegram_the_bot_prepares_the_shown_words_and_a_room_leaving_cancels_the_late_picker(subscription_ui, width, scheme):
    page, _outside = open_app(subscription_ui, width=width, scheme=scheme)
    answer = page.locator(".chat-bubble.assistant").first
    answer.locator("[data-message-action='share']").wait_for()
    page.evaluate("window.__installTelegram()")
    posted: list[dict] = []
    held: list = []

    def prepare(route):
        posted.append(route.request.post_data_json)
        if len(posted) == 1:
            held.append(route)  # the first preparation waits; the room leaves meanwhile
            return
        route.fulfill(content_type="application/json", body=json.dumps({"id": f"prepared-{len(posted)}",
                                                                        "expiration_date": 1_900_000_000}))
    page.route(f"**{PREPARE}", prepare)
    answer.locator("[data-message-action='share']").click()
    sheet = page.locator(".message-share[open]")
    sheet.wait_for()
    share = sheet.locator("[data-share-action='share']")
    assert share.get_attribute("title") == "Share in Telegram"
    if width < 620:
        # Telegram's bottom safe area as host_telegram.js mirrors it: everything in the sheet's foot stays above it.
        page.evaluate("document.documentElement.style.setProperty('--tg-safe-area-inset-bottom', '34px')")
        page.wait_for_timeout(50)
        edge = sheet.locator(".message-share-foot").evaluate(
            "node => node.getBoundingClientRect().bottom - parseFloat(getComputedStyle(node).paddingBottom)")
        assert edge <= page.viewport_size["height"] - 34, edge
    share.click()
    wait_until(lambda: held, page)
    assert status(page) == "Preparing the message in Telegram…"
    assert sheet.locator("[data-share-format='card']").is_disabled() and sheet.locator("[data-share-action='choose']").is_disabled(), \
        "the preview holds still until Telegram has exactly these words"
    # The room leaves the screen (another page): the sheet closes with what the room opened.
    page.evaluate("document.querySelector('[data-nav-page=\"dashboard\"]').click()")
    sheet.wait_for(state="detached")
    late = held.pop()
    with contextlib.suppress(Exception):  # closing aborted the page's request: then there is nothing to answer
        late.fulfill(content_type="application/json", body=json.dumps({"id": "prepared-late", "expiration_date": 1}))
    page.wait_for_timeout(400)
    assert page.evaluate("window.__tg.shared") == [], "a late preparation opens no picker"
    assert page.locator(".message-share").count() == 0
    page.evaluate("document.querySelector('[data-nav-page=\"chat\"]').click()")
    answer.locator("[data-message-action='share']").wait_for()
    # Each press: one prepared message, one picker; the owner closing the picker is quiet, Telegram's reasons are said.
    answer.locator("[data-message-action='share']").click()
    sheet.wait_for()
    for outcome, said in (("USER_DECLINED", ""), ("MESSAGE_EXPIRED", "That prepared message expired. Press Share… again."),
                          ("MESSAGE_SEND_FAILED", "Telegram could not send it."), ("sent", "Sent in Telegram.")):
        shared = len(page.evaluate("window.__tg.shared"))
        page.evaluate(f"window.__tg.outcome = {json.dumps(outcome)}")
        sheet.locator("[data-share-action='share']").click()
        wait_until(lambda: len(page.evaluate("window.__tg.shared")) == shared + 1, page)
        wait_until(lambda: status(page) == said, page)
        page.wait_for_timeout(100)
        assert status(page) == said, outcome
    assert posted == [{"text": TEXT}] * 5, "the bot is asked for exactly the shown words, once per press"
    assert page.evaluate("window.__tg.shared") == ["prepared-2", "prepared-3", "prepared-4", "prepared-5"]
    # A picture in Telegram: no file download there.
    sheet.locator("[data-share-format='card']").click()
    sheet.locator(".message-share-card").wait_for()
    assert "download" not in ways(page), ways(page)
    setup_browser.capture(page, f"share-telegram-card-{width}-{scheme}")
    page.keyboard.press("Escape")
    sheet.wait_for(state="detached")


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_choose_excerpt_fades_wide_verbatim_blocks_inside_unmasked_tray(request, monkeypatch, engine):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    subscription_ui = request.getfixturevalue("subscription_ui")
    wide_code = "const excerptLine = '" + ("alpha_beta_gamma_" * 10) + "';"
    wide_table = "| Metric | " + " | ".join(f"Column {i}" for i in range(1, 9)) + " |\n|---|" + "---|" * 8 + "\n| Value | " + " | ".join(str(10000 + i) for i in range(1, 9)) + " |"
    answer = {**HISTORY["messages"][1], "text": f"Short lead paragraph.\n\n```js\n{wide_code}\n```\n\n{wide_table}\n\n```js\nshort();\n```"}
    page, _ = open_app(subscription_ui, width=390, scheme="dark", history={"messages": [answer], "progress": []})
    page.locator(".chat-bubble.assistant [data-message-action='share']").click()
    sheet = page.locator(".message-share[open]")
    sheet.wait_for()
    assert sheet.locator(".message-share-text").evaluate(
        "el => getComputedStyle(el).whiteSpace === 'pre-wrap' && el.scrollWidth <= el.clientWidth + 1")
    sheet.locator("[data-share-action='choose']").click()
    sheet.locator(".message-share-code").first.wait_for()
    page.wait_for_function("() => [...document.querySelectorAll('.message-share-code')].slice(0, 2).every(p => p.hasAttribute('data-scroll-end'))")
    code = sheet.locator(".message-share-code")
    for index, label in enumerate(("Code excerpt", "Table excerpt")):
        part = code.nth(index)
        assert part.get_attribute("role") == "region" and part.get_attribute("aria-label") == label
        assert part.evaluate("el => !el.closest('[role=checkbox]')")
    assert code.nth(2).get_attribute("tabindex") is None
    tab = "Alt+Tab" if engine == "webkit" else "Tab"
    sheet.locator(".message-share-part").first.focus()
    page.keyboard.press(tab)
    assert code.first.evaluate("el => document.activeElement === el && el.scrollLeft === 0")
    page.keyboard.down("ArrowRight")  # WebKit's native scroll needs a key held through a frame
    try:
        page.wait_for_function("() => document.querySelector('.message-share-code').scrollLeft > 0", timeout=5000)
    finally:
        page.keyboard.up("ArrowRight")
    page.keyboard.press(tab)
    chooser = sheet.locator(".message-share-part.is-code").first.get_by_role("checkbox")
    assert chooser.evaluate("el => document.activeElement === el")
    # The bare checkbox shows the same token ring as the rows it sits among.
    ring = chooser.evaluate("""el => {
        const probe = document.createElement('span');
        probe.style.color = 'var(--focus-accent-border)';
        el.closest('.message-share').append(probe);
        const token = getComputedStyle(probe).color;
        probe.remove();
        const style = getComputedStyle(el);
        return { token, color: style.outlineColor, width: style.outlineWidth, line: style.outlineStyle,
            visible: el.matches(':focus-visible') };
    }""")
    assert ring["visible"] is True, "the focused checkbox was not shown as focused"
    assert (ring["line"], ring["width"]) == ("solid", "2px") and ring["color"] == ring["token"], ring
    setup_browser.capture(page, f"share-choose-check-focus-{engine}")
    page.keyboard.press("Space")
    assert chooser.get_attribute("aria-checked") == "true"
    # Words selected elsewhere in the list do not mute the checkbox's own activation; a pointer press then only puts
    # the selection away, and a drag that selected words is a selection, not a tap on the part it lands in.
    def select_words():
        page.evaluate("""() => {
            const span = document.querySelector('.message-share-part:not(.is-code):not(.is-table) [data-share-run]');
            const range = document.createRange();
            range.setStart(span.firstChild, 0);
            range.setEnd(span.firstChild, span.firstChild.length);
            getSelection().removeAllRanges();
            getSelection().addRange(range);
        }""")
        page.wait_for_function("() => document.querySelector('.message-share-count').textContent.startsWith('3 of ')")

    select_words()
    page.keyboard.press("Space")
    assert chooser.get_attribute("aria-checked") == "false"
    select_words()
    page.keyboard.press("Enter")
    assert chooser.get_attribute("aria-checked") == "true"
    select_words()
    chooser.click()
    assert chooser.get_attribute("aria-checked") == "true" and page.evaluate("() => getSelection().isCollapsed")
    prose = sheet.locator(".message-share-part").first
    word = prose.locator("[data-share-run]").first
    word_box = word.bounding_box()
    page.mouse.move(word_box["x"] + 2, word_box["y"] + word_box["height"] / 2)
    page.mouse.down()
    page.mouse.move(word_box["x"] + word_box["width"] - 2, word_box["y"] + word_box["height"] / 2, steps=10)
    page.mouse.up()
    assert page.evaluate("() => getSelection().toString()").strip(), "the drag selected no words to read"
    assert prose.get_attribute("aria-checked") == "false" and chooser.get_attribute("aria-checked") == "true"
    seen = sheet.evaluate("""dialog => {
        const prose = dialog.querySelector('.message-share-part:not(.is-code):not(.is-table) .message-share-words');
        const codes = [...dialog.querySelectorAll('.message-share-code')];
        codes[0].scrollLeft = 120;
        codes[0].dispatchEvent(new Event('scroll'));
        return new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve({
            proseCode: prose.querySelectorAll('.message-share-code').length,
            pageOverflow: document.documentElement.scrollWidth - window.innerWidth,
            traysUnmasked: codes.every((p) => !p.parentElement.classList.contains('scroll-fade-x')
                && ['none', ''].includes(getComputedStyle(p.parentElement).webkitMaskImage || '')),
            first: [codes[0].classList.contains('scroll-fade-x'), codes[0].scrollWidth - codes[0].clientWidth > 1,
                codes[0].hasAttribute('data-scroll-start'), codes[0].hasAttribute('data-scroll-end')],
            second: [codes[1].classList.contains('scroll-fade-x'), codes[1].scrollWidth - codes[1].clientWidth > 1,
                codes[1].hasAttribute('data-scroll-start'), codes[1].hasAttribute('data-scroll-end')],
        }))));
    }""")
    assert seen["proseCode"] == 0 and seen["pageOverflow"] <= 0 and seen["traysUnmasked"], seen
    assert seen["first"][:3] == [True, True, True] and seen["second"] == [True, True, False, True], seen
