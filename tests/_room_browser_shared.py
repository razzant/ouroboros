"""Project room browser helpers the room tests share: a room seeded as the server stores it, a client opening the
app, a room opened and turned back into older history, a page reached through the navigation.

Shared by tests/test_project_unread_read_band_browser.py, tests/test_room_return_browser.py,
tests/test_room_suspension_browser.py and tests/test_secondary_place_browser.py: a test module is not imported by
another test module (docs/development/02-naming-and-boundaries.md).
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

from ouroboros import dialogue_store
from tests import _dialogue as dialogue_test
from tests._dialogue import advance_room_revision
from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET, _SETTLE_RESTORE_FRAMES
from tests.settings_section_helpers import press_nav


def _seed_room(data, project_id, name, rows, archives=()):
    """A Project room holding ``rows`` as the server stores them, after ``archives``: an older
    install's chain segments ``(name, rows)`` (a raw string is a line as written), imported first."""
    from ouroboros.projects_registry import create_project

    chat_id = create_project(data, project_id, name=name)["chat_id"]
    if archives:
        from ouroboros import room_appearances

        dialogue_test.seed(data, archives={segment: [line if isinstance(line, str) else {**line, "chat_id": chat_id}
                                                     for line in lines] for segment, lines in archives})
        dialogue_test.import_all(data)
        # Joined segments can leave a Reply pass below the newest page. A concurrent server pass
        # can advance the cursor first, so resume only work the index still owes.
        for _ in range(10):
            if not room_appearances.owed(data):
                break
            room_appearances.run(data, lambda: False)
        assert not room_appearances.owed(data), "the imported room is fully indexed"
    for row in rows:
        dialogue_store.append(data, "chat", {**row, "chat_id": chat_id})
    return chat_id, advance_room_revision(data, chat_id=chat_id)["visible_revision"]


def _unread(row):
    """A Project row's unread fact: its own attribute, never its mark's colour, which the owner's amber outranks."""
    return row.and_(row.page.locator("[data-unread]"))


def _client(browser, url, project_id, acks, init=(), **page_options):
    """One client showing the room's row unread; ``acks`` collects its read receipts."""
    page = browser.new_page(viewport={"width": 1187, "height": 734}, **page_options)
    page.on("request", lambda request: acks.append(json.loads(request.post_data or "{}"))
            if request.method == "POST" and request.url.endswith("/api/ui/preferences") else None)
    for script in (_CAPTURE_TEST_SOCKET, *init):
        page.add_init_script(f"({script})()")
    page.goto(url, wait_until="domcontentloaded")
    page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
    row = page.locator(f'.nav-project-row[data-project-id="{project_id}"]')
    _unread(row).wait_for(state="attached")
    return page, row


def _wait_for(page, check, attempts=100):
    for _ in range(attempts):
        if check():
            return True
        page.wait_for_timeout(100)
    return check()


_ROW_AT_TOP = """pid => {
    const feed = document.querySelector(`[id="panel-pchat-${pid}"] .chat-messages`);
    const top = feed.getBoundingClientRect().top;
    const node = [...feed.querySelectorAll('[data-history-id]')].find(n => n.getBoundingClientRect().bottom > top + 1);
    return node && {id: node.dataset.historyId, offset: Math.round(node.getBoundingClientRect().top - top)};
}"""
_SELECT = """([pid, text]) => {
    const feed = document.querySelector(`[id="panel-pchat-${pid}"] .chat-messages`);
    const node = [...feed.querySelectorAll('[data-history-id] .message')].find(n => n.textContent.includes(text));
    const textNode = document.createTreeWalker(node, NodeFilter.SHOW_TEXT).nextNode();
    const range = document.createRange();
    range.setStart(textNode, 0);
    range.setEnd(textNode, Math.min(9, textNode.length));
    const selection = getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    return selection.toString();
}"""


def _rows(prefix, count):
    return [{"ts": f"2026-09-28T{10 + index // 60:02d}:{index % 60:02d}:00Z", "direction": "out",
             "text": f"{prefix} row {index:02d} " + "words " * 12} for index in range(count)]


def _open(page, pid):
    page.locator(f'.nav-project-row[data-project-id="{pid}"]').evaluate("el => el.click()")
    page.locator(f'[id="panel-pchat-{pid}"]:not([hidden])').wait_for()
    page.wait_for_function("() => !document.querySelector('.chat-instance-panel[data-leaving]')")
    page.locator(f'[id="panel-pchat-{pid}"] [data-history-id]').first.wait_for(state="attached")
    page.evaluate(_SETTLE_RESTORE_FRAMES)


def open_empty_project(page, project):
    """Let the first history replay land before injecting socket-only rows.

    An empty room has no saved row to wait for and need not advance a read receipt.
    """
    def history(response):
        url = urlsplit(response.url)
        return (response.request.method == "GET" and url.path == "/api/chat/history"
                and parse_qs(url.query).get("chat_id") == [str(project["chat_id"])])

    pid = project["id"]
    with page.expect_response(history, timeout=30_000) as loaded:
        page.locator(f'.nav-project-row[data-project-id="{pid}"]').click()
    assert loaded.value.ok, loaded.value.status
    loaded.value.finished()
    room = page.locator(f'#project-panel.open:not([hidden]) [id="panel-pchat-{pid}"]')
    room.locator('.chat-messages[data-history-hydrated="true"]').wait_for(state="visible", timeout=30_000)
    return room


def _read_older(page, pid):
    """The owner's own wheel turns the room back into older history (a gesture, not the app's write)."""
    box = page.locator(f'[id="panel-pchat-{pid}"] .chat-messages').bounding_box()
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    for _ in range(4):
        page.mouse.wheel(0, -500)
        page.wait_for_timeout(120)
    page.evaluate(_SETTLE_RESTORE_FRAMES)
    page.wait_for_timeout(300)
    return page.evaluate(_ROW_AT_TOP, pid)


def _nav(page, name):
    press_nav(page, name)
    page.wait_for_function("name => document.getElementById(`page-${name}`)?.classList.contains('active')", arg=name)
    page.evaluate(_SETTLE_RESTORE_FRAMES)


def recording_chat_bridge(tmp_path, monkeypatch):
    """The real bridge and send seam over a disposable data root; broadcast frames are kept."""
    from supervisor import message_bus

    (tmp_path / "logs").mkdir(exist_ok=True)
    bridge = message_bus.LocalChatBridge({})
    frames: list = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7, "owner_chat_id": 1})
    return bridge, frames


def history_client(data_root, scope=""):
    """A client of the real history endpoint over ``data_root``. It answers as the host does, from the profile its app
    proves (``ServedUI.serving_profile_scope``): a document that proves a profile reads only an answer naming it
    (web/modules/api_client.js ``chatHistory``), so ``scope`` is the proof the page's document carries; ``""`` is an
    app that applied none."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.history import make_chat_history_endpoint

    app = Starlette(routes=[Route("/api/chat/history", make_chat_history_endpoint(data_root))])
    app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda: scope)
    return TestClient(app)


def serve_chat_history(page, data_root, scope=""):
    """The real history endpoint over the same data root (Playwright's routes run in its loop), proving ``scope``
    (:func:`history_client`)."""
    client = history_client(data_root, scope)

    def history(route):
        url = urlsplit(route.request.url)
        result = client.get(url.path + ("?" + url.query if url.query else ""))
        route.fulfill(status=result.status_code, content_type="application/json", body=result.content)

    page.route("**/api/chat/history**", history)


# Main's slot of a tab-kept value (chat_preview.js `roomStoreKey`): exactly `base:<scope>` when the served document
# carries a proven profile scope (its core-stamped meta), the bare legacy `base` only when it carries none. Never
# a key found by prefix: another profile's Main slot, a legacy key or a Project room's slot is not this slot.
MAIN_SLOT_JS = """(base) => {
    const scope = document.querySelector('meta[name="ouroboros-chat-preview-scope"]')?.content || '';
    const raw = sessionStorage.getItem(/^[0-9a-f]{16}$/.test(scope) ? `${base}:${scope}` : base);
    return raw === null ? null : JSON.parse(raw);
}"""
