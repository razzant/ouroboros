"""Real-browser check of the update arrival toast across same-origin pages (owner 8.12, the chosen B delivery).

The real SPA (index.html, app.js, update_status.js, toast.js and their CSS) runs on the ``subscription_ui`` static
server in Chromium and WebKit. Pages opened in one browser context share the browser's real IndexedDB: a claim is one
readwrite transaction on the arrival record, so of visible pages racing for one build only the first transaction
announces, whatever the page's localStorage has yet heard from its peers (WebKit's arrives late; the race below makes
it late on purpose). A hidden page (headless engines report every page visible, so the page's own visibility is
overridden for this check) never claims a build, and closing it unseen loses nothing. A reload stays silent for a
build this browser already announced.

Where the browser refuses IndexedDB, the delivery falls back to the page's own memory: each page still announces a
build at most once and never throws, and it claims nothing it cannot keep (another window may then hear the same
build again; a reload of this page may too, once). No update, apply or stop is ever triggered: the toast's action
only opens Dashboard › Updates, and no mutating POST leaves the page.

A page that cannot show a toast now (a hidden page; one whose notice column toast.js holds under a modal dialog) claims
none: a page that can show announces the build, and the waiting page, let go, reads the claimed record and stays
silent. A status read that could not say (a failed check, a status the server could not read) keeps the toast of the
offer the last whole read confirmed.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import pytest

from tests import test_subscription_setup_browser as setup_browser

subscription_ui = setup_browser.subscription_ui  # the shared static-server + engine fixture (imports register it here)

pytestmark = [pytest.mark.ui_browser]

PREVIEW_SCOPE = setup_browser.PREVIEW_SCOPE
PROFILE_FRAME = json.dumps({"type": "connection_profile", "profile_scope": PREVIEW_SCOPE})
HEARTBEAT_FRAME = json.dumps({"type": "heartbeat"})
TOAST_SEL = '.toast:not(.is-hiding):has(.toast-words:text-is("An update to Ouroboros is available"))'
SETTLE_FRAMES = "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"

# Headless engines report every page visible; the page's own visibility is overridden for the hidden-page checks.
VISIBILITY_SHIM = """() => {
    window.__testVis = null;
    const origState = Object.getOwnPropertyDescriptor(Document.prototype, 'visibilityState');
    const origHidden = Object.getOwnPropertyDescriptor(Document.prototype, 'hidden');
    Object.defineProperty(document, 'visibilityState', {
        configurable: true,
        get() { return window.__testVis ?? origState.get.call(this); },
    });
    Object.defineProperty(document, 'hidden', {
        configurable: true,
        get() { return window.__testVis ? window.__testVis !== 'visible' : origHidden.get.call(this); },
    });
}"""

DENY_IDB_SHIM = """() => {
    const deny = () => { throw new DOMException('storage denied', 'SecurityError'); };
    Object.defineProperty(IDBFactory.prototype, 'open', { configurable: true, value: deny });
}"""

# The record as the page's IndexedDB holds it, '' while none was written; reading never creates the database.
RECORD = """async () => {
    const db = await new Promise((resolve) => {
        const request = indexedDB.open('ouroboros.update-toast');
        request.onupgradeneeded = () => request.transaction.abort();
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => resolve(null);
    });
    if (!db) return '';
    try {
        if (!db.objectStoreNames.contains('arrivals')) return '';
        const value = await new Promise((resolve, reject) => {
            const read = db.transaction('arrivals', 'readonly').objectStore('arrivals').get('ouroboros.update-toast-seen');
            read.onsuccess = () => resolve(read.result);
            read.onerror = () => reject(read.error);
        });
        return value ? JSON.stringify(value) : '';
    } finally { db.close(); }
}"""
# A peer window's write of the record (``None`` forgets it), through the same database and store the page opens.
WRITE_RECORD = """async (record) => {
    const db = await new Promise((resolve, reject) => {
        const request = indexedDB.open('ouroboros.update-toast', 1);
        request.onupgradeneeded = () => request.result.createObjectStore('arrivals');
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
    try {
        await new Promise((resolve, reject) => {
            const tx = db.transaction('arrivals', 'readwrite');
            const store = tx.objectStore('arrivals');
            if (record) store.put(record, 'ouroboros.update-toast-seen'); else store.delete('ouroboros.update-toast-seen');
            tx.oncomplete = resolve;
            tx.onabort = () => reject(tx.error);
        });
    } finally { db.close(); }
}"""

I18N = {"language": "", "chosen": False, "english": True, "revision": 0, "profile": None,
        "plural_select": None, "plural_categories": None, "entries": {}, "languages": [],
        "stats": {"entries": 0, "generated": 0, "owner": 0, "imported": 0, "stale": None,
                  "pending": 0, "refused": 0},
        "updated_at": "", "memory_error": "",
        "generator": {"state": "idle", "error": "", "updated_at": "", "applied": 0,
                      "language": "", "in_flight": 0}}


@pytest.fixture(params=["chromium", "webkit"])
def toast_ui(request, monkeypatch):
    """``subscription_ui`` in each engine; evidence per engine under ``update-toast``."""
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        monkeypatch.setenv("OUROBOROS_UI_EVIDENCE_DIR", str(Path(root) / "update-toast" / request.param))
    return {**request.getfixturevalue("subscription_ui"), "engine": request.param}


def _context(ui, **options):
    """An explicit context of the fixture's browser and static server: its pages share one origin's storage."""
    return ui["page"].context.browser.new_context(
        **{"viewport": {"width": 1100, "height": 750}, "color_scheme": "dark", **options})


def _sha(ch: str) -> str:
    return ch * 40


def _offer(target: str, base_sha: str, **extra) -> dict:
    return {
        "managed": True, "check_ok": None, "from_cache": True, "available": True, "safe_to_apply": True,
        "local_changes": "absent", "checked_at": "2026-12-09T04:00:00Z", "checked_target_sha": target,
        "latest_sha": target, "latest_short_sha": target[:8], "current_sha": base_sha, "running_sha": base_sha,
        "current_short_sha": base_sha[:8], "current_version": "7.13.4-alpha.0",
        "latest_version": "7.13.4-alpha.0", "behind": 2, "ahead": 0, "update_channel": "development",
        "warnings": ["official_status_requires_check"], "update_tx": {"active": False},
        "update_progress": {}, **extra,
    }


def _idle(base_sha: str) -> dict:
    return {**_offer(base_sha, base_sha), "available": False, "latest_sha": "",
            "checked_target_sha": "", "behind": 0}


def _open_page(ui, context, state, posts, *, initial_vis=None, init_scripts=(), history=None, i18n=None, hold_i18n=None):
    """One page of an explicit browser context (the pages of a context share its real IndexedDB), with its own socket and API answers from ``state``: the SPA's fail-soft reads, synthetic replies
    only — no live server and no update, apply or stop path. ``hold_i18n`` (a list) keeps the page's first dictionary
    read unanswered in it, for the caller to fulfil later."""
    page = context.new_page()
    page.add_init_script(f"({VISIBILITY_SHIM})();")
    if initial_vis is not None:
        page.add_init_script(f"window.__testVis = {json.dumps(initial_vis)};")
    page.add_init_script("try { localStorage.setItem('ouroboros.theme', 'dark'); } catch {}")
    for script in init_scripts:
        page.add_init_script(f"({script})();")
    sockets, reads = [], []

    def on_ws(ws):
        sockets.append(ws)
        ws.send(PROFILE_FRAME)
        ws.send(HEARTBEAT_FRAME)

    def respond(route):
        request = route.request
        path = urlparse(request.url).path
        if request.method == "POST":
            posts.append(path)
        if path == "/api/update/status":
            reads.append(path)
            route.fulfill(json=state["status"])
        elif path == "/api/onboarding":
            route.fulfill(status=204)
        elif path == "/api/state":
            route.fulfill(json={"sha": "toast-fixture", "supervisor_ready": True,
                                "active_chat_activities": [], "projects": []})
        elif path == "/api/projects":
            route.fulfill(json={"projects": []})
        elif path == "/api/chat/history":
            route.fulfill(json={"profile_scope": PREVIEW_SCOPE, "messages": list(history or []), "progress": [],
                                "has_more": False, "page_cursor": "recent"})
        elif path == "/api/ui/i18n" and hold_i18n is not None and not hold_i18n:
            hold_i18n.append(route)
        elif path == "/api/ui/i18n":
            route.fulfill(json=i18n or I18N)
        elif path == "/api/git/log":
            route.fulfill(json={"branch": "ouroboros", "sha": "toast-fixture", "tags": [], "commits": []})
        elif path == "/api/health":
            route.fulfill(json={"ok": True, "version": "7.13.4-alpha.0"})
        else:
            route.fulfill(json={})

    page.route_web_socket("**/ws", on_ws)
    page.route("**/api/**", respond)
    ui["errors"].watch(page, navigates=False)
    page.goto(ui["url"] + "/", wait_until="domcontentloaded")
    page.wait_for_selector("#page-chat")
    for _ in range(100):
        if sockets and reads:
            break
        page.wait_for_timeout(30)
    assert sockets, "expected the page's socket"
    assert reads, "expected the initial update status read"
    if initial_vis != "hidden":  # a hidden page never fires its animation frames
        page.evaluate(SETTLE_FRAMES)
    return {"page": page, "sockets": sockets, "reads": reads}


def _push(tabs, state, status):
    """One ``update_progress_changed`` frame to every open tab, each tab's own status re-read waited for."""
    state["status"] = status
    frame = json.dumps({"type": "update_progress_changed"})
    targets = [(tab, len(tab["reads"]) + 1) for tab in tabs if not tab["page"].is_closed()]
    for tab, _ in targets:
        tab["sockets"][-1].send(frame)
    for tab, expected in targets:
        for _ in range(100):
            if len(tab["reads"]) >= expected:
                break
            tab["page"].wait_for_timeout(30)
        assert len(tab["reads"]) >= expected, "the tab re-read the update status"
        if not tab["page"].evaluate("document.hidden"):
            tab["page"].evaluate(SETTLE_FRAMES)


def _wait_toasts(tabs, expected_total, *, settle_ms=300, selector=TOAST_SEL):
    """The toast mounts through a real (asynchronous) IndexedDB claim: poll the tabs until the count settles."""
    def total():
        return sum(tab["page"].locator(selector).count() for tab in tabs if not tab["page"].is_closed())

    deadline = time.monotonic() + 5
    while total() != expected_total and time.monotonic() < deadline:
        for tab in tabs:
            if not tab["page"].is_closed():
                tab["page"].wait_for_timeout(100)
    seen = total()
    assert seen == expected_total, f"expected {expected_total} live update toast(s) across the tabs, saw {seen}"
    for tab in tabs:  # a late second claimant must not appear after the expected count is reached
        if not tab["page"].is_closed() and not tab["page"].evaluate("document.hidden"):
            tab["page"].wait_for_timeout(settle_ms)
    assert total() == expected_total, "a late second claimant appeared after the count settled"


def _capture(page, name):
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if not root:
        return
    out = Path(root)
    out.mkdir(parents=True, exist_ok=True)
    page.evaluate(SETTLE_FRAMES)
    page.screenshot(path=str(out / f"{name}.png"), animations="disabled")


def test_update_toast_one_announcement_per_build_across_visible_pages_and_after_reload(toast_ui):
    from playwright.sync_api import expect

    base = _sha("0")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui)
    try:
        # 1. Two genuinely visible pages, the browser's real IndexedDB: one build, one live toast.
        tab1 = _open_page(toast_ui, context, state, posts)
        tab2 = _open_page(toast_ui, context, state, posts)
        _push([tab1, tab2], state, _offer(_sha("1"), base, update_channel="stable", latest_version="7.14.0",
                                          checked_at="2026-12-09T04:01:00Z"))
        _wait_toasts([tab1, tab2], 1)
        tab2["page"].close()

        # 2. A hidden page never claims; closed without ever showing, the build is not lost for a visible one.
        hidden = _open_page(toast_ui, context, state, posts, initial_vis="hidden")
        _push([hidden], state, _offer(_sha("2"), base, update_channel="development"))
        _wait_toasts([hidden], 0)
        assert _sha("2") not in hidden["page"].evaluate(RECORD), "a hidden page never claims a build"
        hidden["page"].close()
        _push([tab1], state, _offer(_sha("2"), base, update_channel="development",
                                    checked_at="2026-12-09T04:02:00Z"))
        _wait_toasts([tab1], 1)

        # 3. Reload: a build this browser already announced stays silent; the capsule still says Update.
        before = len(tab1["reads"])
        tab1["page"].reload(wait_until="domcontentloaded")
        tab1["page"].wait_for_selector("#page-chat")
        for _ in range(100):
            if len(tab1["reads"]) >= before + 1:
                break
            tab1["page"].wait_for_timeout(30)
        assert len(tab1["reads"]) >= before + 1, "the reloaded page re-read the status"
        tab1["page"].evaluate(SETTLE_FRAMES)
        expect(tab1["page"].locator(TOAST_SEL)).to_have_count(0)
        expect(tab1["page"].locator("#update-pill")).to_have_text("Update")

        # 4. Replacing the live toast preserves focus on the same role; unrelated focus is never stolen.
        _push([tab1], state, _offer(_sha("3"), base, update_channel="development",
                                    checked_at="2026-12-09T04:03:00Z"))
        _wait_toasts([tab1], 1)
        tab1["page"].locator(f"{TOAST_SEL} .toast-action").focus()
        assert tab1["page"].evaluate("document.activeElement?.classList.contains('toast-action')") is True
        _push([tab1], state, _offer(_sha("4"), base, update_channel="development",
                                    checked_at="2026-12-09T04:04:00Z"))
        _wait_toasts([tab1], 1)
        assert tab1["page"].evaluate(
            "document.activeElement?.classList.contains('toast-action') && document.activeElement.isConnected"
        ) is True, "replacing the toast keeps focus on its Update action"
        tab1["page"].locator("#chat-input").focus()
        _push([tab1], state, _offer(_sha("5"), base, update_channel="development",
                                    checked_at="2026-12-09T04:05:00Z"))
        _wait_toasts([tab1], 1)
        assert tab1["page"].evaluate("document.activeElement?.id") == "chat-input", "unrelated focus is never stolen"

        # 5. The toast's action opens Dashboard › Updates; no update is applied or checked by it.
        tab1["page"].locator(f"{TOAST_SEL} .toast-action").click()
        expect(tab1["page"].locator("#dashboard-panel-updates")).to_be_visible()
        assert posts == [], f"the toast never mutates anything, saw POSTs {posts}"
        assert tab1["page"].evaluate(
            "document.documentElement.scrollWidth <= document.documentElement.clientWidth")
        _capture(tab1["page"], f"update-toast-arrival-dark-1100-{toast_ui['engine']}")
    finally:
        context.close()


def test_update_toast_falls_back_to_the_page_own_memory_without_indexeddb(toast_ui):
    base = _sha("0")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui)
    try:
        tab = _open_page(toast_ui, context, state, posts, init_scripts=(DENY_IDB_SHIM,))
        assert tab["page"].evaluate("(() => { try { indexedDB.open('x'); return 'opened'; } catch (e) { return e.name; } })()") \
            == "SecurityError"

        # A browser that refuses IndexedDB still hears each build once, in this page's own memory; nothing throws and
        # nothing is claimed beyond it (another window may hear the same build again; this page may after reload).
        _push([tab], state, _offer(_sha("a"), base, update_channel="development"))
        _wait_toasts([tab], 1)
        tab["page"].locator(f"{TOAST_SEL} .toast-dismiss").click()
        tab["page"].wait_for_timeout(240)
        _wait_toasts([tab], 0)
        # The checked_at keeps rising as real checks do (an older answer is honestly discarded as stale).
        _push([tab], state, _offer(_sha("a"), base, update_channel="development",
                                   checked_at="2026-12-09T04:30:00Z"))
        _wait_toasts([tab], 0, settle_ms=0)
        _push([tab], state, _offer(_sha("b"), base, update_channel="development",
                                   checked_at="2026-12-09T04:40:00Z"))
        _wait_toasts([tab], 1)
        assert posts == [], f"no mutating POST, saw {posts}"
    finally:
        context.close()


# WebKit hands a page its peers' localStorage writes late (retained trace of 10.12: the second tab, granted the Web Lock
# its peer had just released, still read the older record, and two tabs announced one build). Here every page's
# localStorage is made at least that late for the arrival record's old key (its own writes at once, a peer's 1.5 s after
# the storage event), so a claim that read localStorage would announce twice; the IndexedDB transaction does not read it.
STALE_STORAGE_SHIM = """() => {
    const key = 'ouroboros.update-toast-seen', own = new Map();
    const get = Storage.prototype.getItem, set = Storage.prototype.setItem;
    Storage.prototype.getItem = function (k) {
        if (k !== key) return get.call(this, k);
        if (!own.has(k)) own.set(k, get.call(this, k));
        return own.get(k);
    };
    Storage.prototype.setItem = function (k, v) { if (k === key) own.set(k, String(v)); return set.call(this, k, v); };
    addEventListener('storage', (e) => { if (e.key === key) setTimeout(() => own.set(key, e.newValue), 1500); });
}"""
MARK_SHOWN = "() => document.querySelectorAll('#toast-stack .toast').forEach((t) => { t.dataset.before = '1'; })"
# Keeps one readwrite transaction on the record's store open for ``ms``: claims asked meanwhile all wait behind it, so
# they arrive at the engine together and it alone orders them.
HOLD_STORE = """async (ms) => {
    const db = await new Promise((resolve, reject) => {
        const request = indexedDB.open('ouroboros.update-toast', 1);
        request.onsuccess = () => resolve(request.result);
        request.onerror = () => reject(request.error);
    });
    const tx = db.transaction('arrivals', 'readwrite'), store = tx.objectStore('arrivals'), end = performance.now() + ms;
    const spin = () => { if (performance.now() < end) store.get('ouroboros.update-toast-seen').onsuccess = spin; };
    spin();
    window.__held = new Promise((resolve) => { tx.oncomplete = () => { db.close(); resolve(true); }; });
    return true;
}"""


def test_update_toast_racing_tabs_announce_each_build_once_however_late_their_storage(toast_ui):
    """Three visible same-origin tabs hear every build at once (frames sent together, each tab re-reading its status),
    their localStorage stale on purpose: each build mounts exactly one new toast across them, the older live one is
    retired, and the record names the build once. Twice the claims are also made to wait behind a held transaction,
    so they reach the engine together. Fails on the Web Lock + localStorage claim (two or three toasts on build 1)."""
    base = _sha("0")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui)
    try:
        tabs = [_open_page(toast_ui, context, state, posts, init_scripts=(STALE_STORAGE_SHIM,)) for _ in range(3)]
        for i in range(1, 9):
            sha = format(i, "x").rjust(40, "c")
            for tab in tabs:
                tab["page"].evaluate(MARK_SHOWN)
            held = i in (4, 7)
            if held:
                assert tabs[0]["page"].evaluate(HOLD_STORE, 400) is True
            _push(tabs, state, _offer(sha, base, checked_at=f"2026-12-10T09:{i:02d}:00Z"))
            if held:
                assert tabs[0]["page"].evaluate("window.__held") is True
            _wait_toasts(tabs, 1)
            fresh = [tab["page"].locator(f"{TOAST_SEL}:not([data-before])").count() for tab in tabs]
            stale = [tab["page"].locator(f"{TOAST_SEL}[data-before]").count() for tab in tabs]
            assert (sum(fresh), sum(stale)) == (1, 0), (f"build {i}: one new toast, the older retired", fresh, stale)
            record = json.loads(tabs[i % 3]["page"].evaluate(RECORD) or "{}")
            assert record.get("seen", []).count(sha) == 1, (f"build {i} is recorded once", record)
        assert posts == [], f"no mutating POST, saw {posts}"
    finally:
        context.close()


OPEN_DIALOG = """() => {
    const dialog = document.createElement('dialog');
    dialog.id = 'probe-sheet';
    const words = document.createElement('p');
    words.textContent = 'A question is open';
    dialog.append(words);
    document.body.append(dialog);
    dialog.showModal();
    return dialog.open;
}"""
CLOSE_DIALOG = "() => { const dialog = document.getElementById('probe-sheet'); dialog.close(); dialog.remove(); }"
# Counts what a waiting arrival costs the page: notices added to the column and the opportunities it is given.
CHURN_WATCH = """() => {
    window.__churn = { added: 0, opportunities: 0 };
    const stack = document.getElementById('toast-stack');
    new MutationObserver((records) => {
        for (const r of records) window.__churn.added += r.addedNodes.length;
    }).observe(stack, { childList: true });
    window.addEventListener('ouro:toast-held', (e) => { if (e.detail?.held === false) window.__churn.opportunities += 1; });
    return true;
}"""
# Whether the live arrival's words and Update lie whole inside the column's visible window, measured on screen.
READABLE = """() => {
    const stack = document.getElementById('toast-stack');
    const toast = [...stack.querySelectorAll('.toast:not(.is-hiding)')].find((n) => n.querySelector('.toast-action'));
    if (!toast) return false;
    const s = stack.getBoundingClientRect();
    return [toast.querySelector('.toast-words'), toast.querySelector('.toast-action')].every((el) => {
        const r = el.getBoundingClientRect();
        return r.height > 0 && r.top >= s.top - 0.5 && r.bottom <= s.bottom + 0.5 && r.bottom <= innerHeight + 0.5;
    });
}"""


def test_update_toast_waits_for_a_page_that_can_show_and_keeps_its_toast_through_a_read_that_could_not_say(toast_ui):
    base = _sha("0")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui)
    try:
        free = _open_page(toast_ui, context, state, posts)
        # 1. A page under a real modal dialog claims nothing: the page whose column can show announces the build.
        held = _open_page(toast_ui, context, state, posts)
        assert held["page"].evaluate(OPEN_DIALOG) is True
        _push([held, free], state, _offer(_sha("6"), base, checked_at="2026-12-09T04:10:00Z"))
        _wait_toasts([held, free], 1)
        assert held["page"].locator(TOAST_SEL).count() == 0, "a page under a modal dialog mounts no arrival toast"
        assert free["page"].locator(TOAST_SEL).count() == 1, "the page that can show announced the build"
        _capture(held["page"], f"update-toast-page-held-under-dialog-dark-1100-{toast_ui['engine']}")
        # 2. Its dialog closes: the page reads the claimed record and stays silent.
        held["page"].evaluate(CLOSE_DIALOG)
        held["page"].evaluate(SETTLE_FRAMES)
        _wait_toasts([held, free], 1)
        assert held["page"].locator(TOAST_SEL).count() == 0, "a build a peer claimed is not announced by a late page"
        _capture(free["page"], f"update-toast-free-page-dark-1100-{toast_ui['engine']}")
        # 3. Every page held: nobody claims, and each page let go claims only what is still unclaimed.
        assert held["page"].evaluate(OPEN_DIALOG) is True
        assert free["page"].evaluate(OPEN_DIALOG) is True
        _push([held, free], state, _offer(_sha("7"), base, checked_at="2026-12-09T04:20:00Z"))
        _wait_toasts([held, free], 1)
        assert _sha("7") not in free["page"].evaluate(RECORD), "no page that cannot show claims the build"
        free["page"].evaluate(CLOSE_DIALOG)
        free["page"].evaluate(SETTLE_FRAMES)
        _wait_toasts([held, free], 1)
        assert _sha("7") in free["page"].evaluate(RECORD), "the page let go claims the unclaimed build"
        held["page"].evaluate(CLOSE_DIALOG)
        held["page"].evaluate(SETTLE_FRAMES)
        _wait_toasts([held, free], 1)
        assert [tab["page"].locator(TOAST_SEL).count() for tab in (held, free)] == [0, 1]
        # 4. A read that could not say keeps the toast and rewrites nothing; a read that says the offer is gone ends it.
        before = free["page"].evaluate(RECORD)
        for unread in ({"check_ok": False}, {"warnings": ["status_error:index.lock"]},
                       {"check_ok": False, "boot_deferred": True}):
            _push([free], state, {**_offer(_sha("7"), base, checked_at="2026-12-09T04:30:00Z"), **unread})
            _wait_toasts([free], 1)
        assert free["page"].evaluate(RECORD) == before, "a read that could not say rewrites no record"
        _push([free], state, _offer(_sha("7"), base, checked_at="2026-12-09T04:40:00Z"))
        _wait_toasts([free], 1)
        # A read that says the offer is gone ends it (its stamp is newer than the offer's; an older read is the past).
        _push([free], state, {**_idle(base), "checked_at": "2026-12-09T04:50:00Z"})
        _wait_toasts([free], 0, settle_ms=0)
        # 5. Astra 3: an explicit check in a serving generation whose boot left Update alone still carries
        #    boot_deferred; that flag is restart reconciliation, so the freshly checked build announces.
        _push([free], state, {**_offer(_sha("8"), base, checked_at="2026-12-09T05:00:00Z"), "from_cache": False,
                              "check_ok": True, "warnings": [], "boot_deferred": True})
        _wait_toasts([free], 1)
        assert _sha("8") in free["page"].evaluate(RECORD), "the verified build is claimed despite boot_deferred"
        assert posts == [], f"no mutating POST, saw POSTs {posts}"
    finally:
        context.close()


def test_update_toast_first_pending_announcement_appears_after_the_only_modal_closes(toast_ui):
    base = _sha("0")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui)
    try:
        tab = _open_page(toast_ui, context, state, posts)
        page = tab["page"]
        # 1. Very first pending announcement: no toast has ever mounted yet when the modal opens and the offer arrives.
        assert page.evaluate("document.getElementById('toast-stack')") is None
        assert page.evaluate(OPEN_DIALOG) is True
        _push([tab], state, _offer(_sha("1"), base, checked_at="2026-12-09T04:10:00Z"))
        reads_at_offer = len(tab["reads"])
        assert page.evaluate("document.getElementById('toast-stack')") is None
        assert [page.locator(TOAST_SEL).count(), page.evaluate(RECORD)] == [0, ""]
        # Closing the only modal — with no second status read and no fabricated visibility event — announces once.
        page.evaluate(CLOSE_DIALOG)
        _wait_toasts([tab], 1)
        assert page.evaluate("document.hidden") is False
        assert len(tab["reads"]) == reads_at_offer, "announced from the modal closing alone, with no second status read"
        assert _sha("1") in page.evaluate(RECORD)

        # 2. After every notice leaves (#toast-stack empty, modalWatch disconnected), a reopened modal still releases
        #    the next offer on close, and an ordinary page notice survives when the update offer clears.
        page.evaluate("() => document.querySelectorAll('#toast-stack .toast').forEach((t) => t.dispose())")
        assert page.evaluate("document.getElementById('toast-stack')?.childElementCount") == 0
        assert page.evaluate(OPEN_DIALOG) is True
        _push([tab], state, _offer(_sha("2"), base, checked_at="2026-12-09T04:20:00Z"))
        reads_at_second = len(tab["reads"])
        assert [page.locator(TOAST_SEL).count(), _sha("2") in page.evaluate(RECORD)] == [0, False]
        page.evaluate(CLOSE_DIALOG)
        _wait_toasts([tab], 1)
        assert len(tab["reads"]) == reads_at_second
        assert _sha("2") in page.evaluate(RECORD)
        page.evaluate("""async () => {
            const { showToast } = await import('/static/modules/toast.js');
            window.__ordinaryToast = showToast('Saved.', 'ok', { ttl: 0, haptic: false });
        }""")
        ordinary_sel = '.toast:not(.is-hiding):has(.toast-words:text-is("Saved."))'
        assert page.locator(ordinary_sel).count() == 1
        _push([tab], state, {**_idle(base), "checked_at": "2026-12-09T04:25:00Z"})
        _wait_toasts([tab], 0, settle_ms=0)
        assert page.locator(ordinary_sel).is_visible(), "ordinary notice survives update-toast clearance"
        page.evaluate("() => { window.__ordinaryToast?.dispose(); delete window.__ordinaryToast; }")

        # 3. Geometric room-sheet hold (`noticesBelow`): an open room search on a short phone viewport leaves no whole
        #    place for the arrival toast, so nothing mounts or claims until room returns — with no second status read.
        page.set_viewport_size({"width": 375, "height": 240})
        page.evaluate(SETTLE_FRAMES)
        page.keyboard.press("ControlOrMeta+f")
        page.wait_for_selector("#page-chat .chat-find:not([hidden])")
        page.evaluate(SETTLE_FRAMES)
        _push([tab], state, _offer(_sha("3"), base, checked_at="2026-12-09T04:30:00Z"))
        reads_at_third = len(tab["reads"])
        assert [page.locator(TOAST_SEL).count(), _sha("3") in page.evaluate(RECORD)] == [0, False]
        assert page.evaluate("document.getElementById('toast-stack')?.hasAttribute('data-held')") is True
        page.set_viewport_size({"width": 375, "height": 667})
        _wait_toasts([tab], 1)
        assert len(tab["reads"]) == reads_at_third, "announced when room returned below search, with no second status read"
        assert _sha("3") in page.evaluate(RECORD)
        assert posts == [], f"no mutating POST, saw POSTs {posts}"
    finally:
        context.close()


def test_update_toast_replaces_live_build_near_stack_cap_and_defers_overflow_without_scroll_jump(toast_ui):
    base = _sha("0")
    sha_a, sha_b, sha_c = _sha("a"), _sha("b"), _sha("c")
    state = {"status": _offer(sha_a, base, checked_at="2026-12-09T04:01:00Z")}
    posts: list[str] = []
    # The column ends above the room's composer (toast.js --toast-lift): 450 px leave it about the room 340 px did.
    context = _context(toast_ui, viewport={"width": 375, "height": 450})
    try:
        tab = _open_page(toast_ui, context, state, posts)
        page = tab["page"]
        _wait_toasts([tab], 1)
        assert sha_a in page.evaluate(RECORD)

        # 1. Near stack capacity (foreign + gap + A fits with ~3px spare, while foreign + A + B would overflow):
        #    newer build B removes live A first (leaving foreign untouched), mounts B, and claims B.
        page.evaluate("""async () => {
            const { showToast } = await import('/static/modules/toast.js');
            const stack = document.getElementById('toast-stack');
            const toastA = stack.firstElementChild;
            toastA.dataset.reproBuild = 'A';
            const cs = getComputedStyle(stack);
            const maxH = parseFloat(cs.maxHeight);
            const gap = parseFloat(cs.rowGap) || 10;
            const foreign = showToast('Kept notice above update toast', 'warn', { ttl: 0, haptic: false });
            foreign.dataset.reproForeign = '1';
            stack.insertBefore(foreign, toastA);
            foreign.style.minHeight = `${Math.max(40, Math.floor(maxH - gap - toastA.offsetHeight - 3))}px`;
            window.dispatchEvent(new Event('resize'));
        }""")
        page.evaluate(SETTLE_FRAMES)

        _push([tab], state, _offer(sha_b, base, checked_at="2026-12-09T04:05:00Z", latest_version="7.13.5-alpha.0"))
        _wait_toasts([tab], 1)
        after_b = page.evaluate("""() => {
            const stack = document.getElementById('toast-stack');
            const live = [...stack.querySelectorAll('.toast:not(.is-hiding)')].filter((el) => el.querySelector('.toast-action'));
            return {
                foreignKept: Boolean(stack.querySelector('[data-repro-foreign="1"]')),
                count: live.length,
                oldAGone: !live.some((el) => el.dataset.reproBuild === 'A'),
            };
        }""")
        after_b["seen"] = json.loads(page.evaluate(RECORD) or "{}").get("seen", [])
        assert after_b["foreignKept"] is True, "replacing build toast must not touch foreign notices"
        assert after_b["count"] == 1 and after_b["oldAGone"] is True, "live toast A was replaced by B"
        assert sha_b in after_b["seen"], "replacement build B was recorded as announced"

        # 2. If newer build C still does not fit after removing B (tall foreign notice above, reader scrolled to 7px):
        #    B is retired, C stays pending without shifting scrollTop, and mounts once its words and Update fit.
        page.evaluate("""() => {
            const stack = document.getElementById('toast-stack');
            const foreign = stack.querySelector('[data-repro-foreign="1"]');
            foreign.style.minHeight = '420px';
            window.dispatchEvent(new Event('resize'));
        }""")
        page.evaluate(SETTLE_FRAMES)
        page.evaluate("() => { document.getElementById('toast-stack').scrollTop = 7; }")
        _push([tab], state, _offer(sha_c, base, checked_at="2026-12-09T04:10:00Z", latest_version="7.13.6-alpha.0"))
        _wait_toasts([tab], 0, settle_ms=0)
        assert page.evaluate("document.getElementById('toast-stack').scrollTop") == 7, "deferred C must not shift scrollTop"
        assert sha_c not in page.evaluate(RECORD), "unmounted overflowed build C must not be claimed"

        # Scrolled to its end the column shows only its shadow room's tail after the foreign notice (its 62 px padding
        # less the 10 px gap): C's top would lie in it, its Update would not. That is no room, and no retry is made.
        churn = page.evaluate(CHURN_WATCH)
        page.evaluate("""async () => {
            const stack = document.getElementById('toast-stack');
            for (let i = 0; i < 4; i += 1) {
                stack.scrollTop = i % 2 ? stack.scrollHeight : stack.scrollHeight - 5;
                stack.dispatchEvent(new Event('scroll'));
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            }
        }""")
        _wait_toasts([tab], 0, settle_ms=200)
        churn = page.evaluate("() => window.__churn")
        assert churn["added"] == 0 and churn["opportunities"] == 0, ("a tail gap asks for no retry", churn)
        assert sha_c not in page.evaluate(RECORD), "a clipped Update is not an announcement"
        # True room: the foreign notice shrinks; the column's own watch retries and C mounts whole and is claimed.
        page.evaluate("""() => {
            document.querySelector('[data-repro-foreign="1"]').style.minHeight = '40px';
        }""")
        _wait_toasts([tab], 1)
        assert sha_c in page.evaluate(RECORD), "build C mounts and claims once its words and Update fit"
        assert page.evaluate(READABLE) is True, "the claimed toast shows its words and Update whole"
        assert posts == [], f"no mutating POST, saw POSTs {posts}"
    finally:
        context.close()


def test_update_toast_counts_only_whole_words_and_update_and_a_peer_announces_meanwhile(toast_ui):
    """Astra 1: a page whose retained notice leaves an arrival only its top rows (its words or its Update cut at the
    column's end) has shown nothing: it claims nothing, so a page that can show announces the build. The waiting page
    keeps the reader's place, tries again only on real room (a window resized taller), never on a mere tail gap."""
    base = _sha("0")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui, viewport={"width": 375, "height": 420})
    try:
        tight = _open_page(toast_ui, context, state, posts)
        peer = _open_page(toast_ui, context, state, posts, initial_vis="hidden")
        page = tight["page"]
        # A kept notice that ends 40 px above the column's cap: an arrival after it would start inside the window.
        facts = page.evaluate("""async () => {
            const { showToast } = await import('/static/modules/toast.js');
            const kept = showToast('Kept notice that fills the column', 'warn', { ttl: 0, haptic: false });
            kept.dataset.kept = '1';
            const stack = document.getElementById('toast-stack');
            kept.style.minHeight = `${Math.floor(parseFloat(getComputedStyle(stack).maxHeight) - 40)}px`;
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            return { read: stack.scrollTop, view: stack.clientHeight, keptEnd: kept.offsetTop + kept.offsetHeight,
                     cut: stack.hasAttribute('tabindex') };
        }""")
        # Only the shadow room is left below the kept notice: the column is not cut (no scroll region).
        assert facts["read"] == 0 and facts["cut"] is False, facts
        assert facts["keptEnd"] + 10 < facts["read"] + facts["view"], ("the arrival's top would be in view", facts)
        churn = page.evaluate(CHURN_WATCH)
        assert churn is True
        _push([tight, peer], state, _offer(_sha("1"), base, checked_at="2026-12-09T06:00:00Z"))
        _wait_toasts([tight, peer], 0, settle_ms=200)
        assert _sha("1") not in page.evaluate(RECORD), "a toast whose Update the column cuts is not shown: no claim"
        assert page.evaluate("document.getElementById('toast-stack').scrollTop") == 0, "the column did not move"
        assert page.evaluate("document.getElementById('toast-stack').hasAttribute('tabindex')") is False, (
            "the probe left no scroll region behind")
        added = page.evaluate("() => window.__churn.added")
        # It did try (one probe per status read it applied, each removed at once): the absence is the rule's, not the setup's.
        assert 1 <= added <= 2, ("the arrival was probed and not kept", added)
        assert page.locator(TOAST_SEL).count() == 0
        # The peer comes into view: it can show, so it announces the build the tight page could not.
        peer["page"].evaluate("() => { window.__testVis = 'visible'; document.dispatchEvent(new Event('visibilitychange')); }")
        _wait_toasts([tight, peer], 1)
        assert peer["page"].locator(TOAST_SEL).count() == 1, "the page that can show announces"
        assert _sha("1") in page.evaluate(RECORD)
        _capture(page, f"update-toast-tight-column-claims-nothing-375-{toast_ui['engine']}")
        # The tight page's wait belonged to a build the peer has now announced: the first real change of the window
        # (a new width rewraps the words) asks once, finds the build claimed and ends its wait; later changes ask nothing.
        page.evaluate("() => { window.__churn.added = 0; window.__churn.opportunities = 0; }")
        page.set_viewport_size({"width": 360, "height": 420})
        page.wait_for_timeout(150)
        first = page.evaluate("() => ({ ...window.__churn })")
        assert first["added"] == 0 and first["opportunities"] <= 1, ("a claimed build is never probed again", first)
        page.set_viewport_size({"width": 375, "height": 420})
        page.wait_for_timeout(150)
        after = page.evaluate("() => ({ ...window.__churn })")
        assert after == first, ("the ended wait watches the window no more", first, after)
        # The peer goes; a second build waits on the tight page alone. Scrolling through the column's tail asks for no
        # retry; a taller window gives true room, and the tight page announces and claims it.
        peer["page"].close()
        _push([tight], state, _offer(_sha("2"), base, checked_at="2026-12-09T06:10:00Z"))
        _wait_toasts([tight], 0, settle_ms=200)
        page.evaluate("() => { window.__churn.added = 0; window.__churn.opportunities = 0; }")
        page.evaluate("""async () => {
            const stack = document.getElementById('toast-stack');
            for (let i = 0; i < 4; i += 1) {
                stack.scrollTop = i % 2 ? stack.scrollHeight : 0;
                stack.dispatchEvent(new Event('scroll'));
                await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
            }
        }""")
        churn = page.evaluate("() => window.__churn")
        assert churn == {"added": 0, "opportunities": 0}, ("a tail gap asks for no retry", churn)
        assert _sha("2") not in page.evaluate(RECORD)
        # A narrower window rewraps the arrival's words: the measured height no longer holds, so it is measured once
        # again (one probe at most), still does not fit, and the next tail scroll again asks nothing.
        page.set_viewport_size({"width": 360, "height": 420})
        page.wait_for_timeout(200)
        churn = page.evaluate("() => ({ ...window.__churn })")
        assert churn["opportunities"] <= 1 and churn["added"] <= 2, ("one remeasure per real width change", churn)
        assert page.locator(TOAST_SEL).count() == 0 and _sha("2") not in page.evaluate(RECORD)
        assert page.evaluate("document.getElementById('toast-stack').scrollTop") == 0
        page.evaluate("() => { window.__churn.added = 0; window.__churn.opportunities = 0; }")
        page.evaluate("""async () => {
            const stack = document.getElementById('toast-stack');
            stack.scrollTop = stack.scrollHeight;
            stack.dispatchEvent(new Event('scroll'));
            await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
        }""")
        assert page.evaluate("() => window.__churn") == {"added": 0, "opportunities": 0}
        page.set_viewport_size({"width": 375, "height": 640})
        _wait_toasts([tight], 1)
        assert page.locator(TOAST_SEL).count() == 1, "real room: the tight page announces"
        assert page.evaluate(READABLE) is True, "its words and Update lie whole in the column"
        assert _sha("2") in page.evaluate(RECORD)
        assert page.locator('[data-kept="1"]').count() == 1, "the kept notice is untouched"
        _capture(page, f"update-toast-room-returned-375-{toast_ui['engine']}")
        assert posts == [], f"no mutating POST, saw POSTs {posts}"
    finally:
        context.close()



def test_update_toast_in_a_window_with_no_room_is_not_seen_until_room_returns(toast_ui):
    """A visible window too short for any room (the column measures 0px, its cap 0px) mounts a laid-out notice that
    shows nothing: it is not announced or recorded. The window's growth is the opportunity; no new status read."""
    base, sha = _sha("0"), _sha("e")
    state = {"status": _idle(base)}
    posts: list = []
    context = _context(toast_ui, viewport={"width": 375, "height": 85})
    try:
        tab = _open_page(toast_ui, context, state, posts)
        page = tab["page"]
        _push([tab], state, _offer(sha, base, checked_at="2026-12-10T08:00:00Z"))
        page.wait_for_selector("#toast-stack", state="attached")
        page.evaluate(SETTLE_FRAMES)
        page.wait_for_timeout(200)
        room = page.evaluate("""() => { const s = document.getElementById('toast-stack');
            return { height: s.clientHeight, cap: getComputedStyle(s).maxHeight, visible: !document.hidden }; }""")
        assert room == {"height": 0, "cap": "0px", "visible": True}, ("the case is a measured zero room", room)
        assert page.locator(TOAST_SEL).count() == 0 and sha not in page.evaluate(RECORD), page.evaluate(RECORD)
        reads = len(tab["reads"])
        page.set_viewport_size({"width": 375, "height": 430})
        _wait_toasts([tab], 1)
        assert page.evaluate(READABLE) is True, "its words and Update lie whole in the column"
        assert sha in page.evaluate(RECORD) and len(tab["reads"]) == reads, "room returned; no new status read"
        assert posts == [], f"no mutating POST, saw POSTs {posts}"
    finally:
        context.close()


# Any arrival, in whatever words the overlay gives it (the kept notices of these checks carry no action).
ARRIVAL_SEL = ".toast:not(.is-hiding):has(> .toast-action)"
GERMAN_WORDS = "Eine neue Version von Ouroboros steht jetzt zum Herunterladen und Installieren für dich bereit"
GERMAN = {**I18N, "language": "de", "chosen": True, "english": False, "revision": 1, "entries": {
    "An update to Ouroboros is available": {"text": GERMAN_WORDS},
    "Update": {"text": "Jetzt aktualisieren"},
}}
# A kept notice whose end leaves the English arrival room in the column and the German one none: measured on two
# plain notices put up and taken down at once, before the overlay's next frame could translate them.
FILL_FOR_TRANSLATION = """async ([english, german]) => {
    const { showToast } = await import('/static/modules/toast.js');
    const extent = (words, label) => {
        const t = showToast(words, 'info', { ttl: 0, haptic: false, action: { label, run() {} } });
        const ext = t.querySelector('.toast-action').getBoundingClientRect().bottom - t.getBoundingClientRect().top;
        t.dispose();
        return ext;
    };
    const en = extent(english, 'Update');
    const de = extent(german, 'Jetzt aktualisieren');
    const stack = document.getElementById('toast-stack');
    const kept = showToast('Kept notice that fills the column', 'warn', { ttl: 0, haptic: false });
    kept.dataset.kept = '1';
    // The cap of the column that holds it: one with a notice ends above the room's composer (toast.js --toast-lift).
    const cap = parseFloat(getComputedStyle(stack).maxHeight);
    const gap = parseFloat(getComputedStyle(stack).rowGap) || 10;
    kept.style.minHeight = `${Math.floor(cap - gap - en - Math.min(12, (de - en) / 2))}px`;
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const keptEnd = kept.offsetTop + kept.offsetHeight;
    return { en, de, cap, keptEnd, read: stack.scrollTop,
             enFits: keptEnd + gap + en <= cap - 1, deFits: keptEnd + gap + de <= cap + 1 };
}"""


def test_update_toast_is_measured_in_the_words_the_reader_sees(toast_ui):
    """Astra (fifth review, 1): a German page translates the arrival after it was measured; its longer words carried
    Update past the column's end, and the build was recorded shown. Measured in the words shown, it is not shown and
    not recorded; once the window gives room it is announced once, from the offer already read."""
    base, sha = _sha("0"), _sha("d")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui, viewport={"width": 414, "height": 420})
    try:
        tab = _open_page(toast_ui, context, state, posts, i18n=GERMAN)
        page = tab["page"]
        page.wait_for_function("document.documentElement.lang === 'de'")
        facts = page.evaluate(FILL_FOR_TRANSLATION, ["An update to Ouroboros is available", GERMAN_WORDS])
        assert facts["enFits"] is True and facts["deFits"] is False and facts["read"] == 0, (
            "the English arrival would fit after the kept notice, the German one would not", facts)
        _push([tab], state, _offer(sha, base, checked_at="2026-12-10T09:00:00Z"))
        _wait_toasts([tab], 0, settle_ms=300, selector=ARRIVAL_SEL)
        assert sha not in page.evaluate(RECORD), "an arrival whose translated Update the column cuts was not shown"
        assert page.evaluate("document.getElementById('toast-stack').scrollTop") == 0, "the column did not move"
        reads = len(tab["reads"])
        page.set_viewport_size({"width": 414, "height": 640})
        _wait_toasts([tab], 1, selector=ARRIVAL_SEL)
        assert page.locator(f"{ARRIVAL_SEL} > .toast-words").inner_text().strip() == GERMAN_WORDS
        assert page.evaluate(READABLE) is True, "its German words and Update lie whole in the column"
        assert sha in page.evaluate(RECORD) and len(tab["reads"]) == reads, "room returned; no new status read"
        assert page.locator('[data-kept="1"]').count() == 1, "the kept notice is untouched"
        _capture(page, f"update-toast-german-room-returned-414-{toast_ui['engine']}")
        assert all(path == "/api/ui/i18n/missing" for path in posts), f"no mutating POST but word reports, saw {posts}"
    finally:
        context.close()


HISTORY = [
    {"role": "user", "text": "What do we need from the shop?", "chat_id": 1, "source": "web",
     "ts": "2026-12-10T09:00:00Z", "history_id": "h-0", "row_address": "row:1@2026-12-10T09:00:00Z#aaaaaaaaaaaa"},
    {"role": "assistant", "text": "Milk, eggs and bread.", "chat_id": 1,
     "ts": "2026-12-10T09:00:20Z", "history_id": "h-1", "row_address": "row:1@2026-12-10T09:00:20Z#bbbbbbbbbbbb"},
]
MENU = 'body > .chat-row-menu[role="menu"]:not([data-leaving])'
# Where the arrival's words and Update would stand: a plain notice put up and taken down at once.
ARRIVAL_PLACE = """async () => {
    const { showToast } = await import('/static/modules/toast.js');
    const t = showToast('An update to Ouroboros is available', 'info', { ttl: 0, haptic: false,
        action: { label: 'Update', run() {} } });
    await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
    const box = (el) => { const r = el.getBoundingClientRect(); return { left: r.left, top: r.top, right: r.right, bottom: r.bottom }; };
    const place = { words: box(t.querySelector('.toast-words')), action: box(t.querySelector('.toast-action')) };
    t.dispose();
    return place;
}"""
# The row's own Message actions menu, opened by the row's contextmenu at a chosen point (a right press there).
OPEN_MENU_AT = """([x, y]) => {
    const message = document.querySelector('.chat-bubble.assistant .message');
    message.dispatchEvent(new MouseEvent('contextmenu', { bubbles: true, cancelable: true, button: 2, clientX: x, clientY: y }));
    return Boolean(document.querySelector('body > .chat-row-menu[role="menu"]:not([data-leaving])'));
}"""
TOP_AT = """([x, y]) => {
    const hit = document.elementFromPoint(x, y);
    return { menu: Boolean(hit?.closest('.chat-row-menu')), item: hit?.closest('[role="menuitem"]')?.dataset.rowAction || '' };
}"""
MENU_BOX = """() => { const r = document.querySelector('body > .chat-row-menu[role="menu"]:not([data-leaving])').getBoundingClientRect();
    return { left: r.left, top: r.top, right: r.right, bottom: r.bottom }; }"""


def _crosses(a, b):
    return a["left"] < b["right"] and b["left"] < a["right"] and a["top"] < b["bottom"] and b["top"] < a["bottom"]


def test_update_toast_under_an_open_message_menu_waits_until_the_menu_leaves_its_place(toast_ui):
    """Astra (fifth review, 2): a Message actions menu opened over the column was the top of the arrival's Update (a
    press there is Reply), and the build was recorded shown. Covered, it is not shown or recorded; the menu moved off
    or closed, the same offer is announced once without a new status read; a menu elsewhere holds nothing and stays."""
    from playwright.sync_api import expect

    base = _sha("0")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui)
    try:
        tab = _open_page(toast_ui, context, state, posts, history=HISTORY)
        page = tab["page"]
        page.wait_for_selector(".chat-bubble.assistant .message")
        place = page.evaluate(ARRIVAL_PLACE)
        action = place["action"]
        centre = [(action["left"] + action["right"]) / 2, (action["top"] + action["bottom"]) / 2]
        press = [action["left"] - 8, action["top"] - 8]

        def cover():
            assert page.evaluate(OPEN_MENU_AT, press) is True, "the row's menu opened"
            page.wait_for_timeout(300)  # its opening motion ends
            top = page.evaluate(TOP_AT, centre)
            assert top["menu"] is True, ("the menu is what lies over the arrival's Update", top)

        # 1. Covered: nothing shown or recorded; the menu stays open. Moved off (as its own placement writes it), the
        #    same offer is announced once, from the read already made, and the menu stays open.
        cover()
        _push([tab], state, _offer(_sha("1"), base, checked_at="2026-12-10T09:10:00Z"))
        _wait_toasts([tab], 0)
        assert _sha("1") not in page.evaluate(RECORD), "a covered arrival was not shown"
        expect(page.locator(MENU)).to_have_count(1)
        reads = len(tab["reads"])
        page.evaluate("""() => { const m = document.querySelector('body > .chat-row-menu:not([data-leaving])');
            m.style.setProperty('--ui-popup-top', '520px'); m.style.setProperty('--ui-popup-left', '320px'); }""")
        _wait_toasts([tab], 1)
        assert not _crosses(page.evaluate(MENU_BOX), place["action"]), "the menu stands off the arrival now"
        assert page.evaluate(TOP_AT, centre)["menu"] is False
        assert _sha("1") in page.evaluate(RECORD) and len(tab["reads"]) == reads, "no new status read"
        expect(page.locator(MENU)).to_have_count(1)
        _capture(page, f"update-toast-menu-moved-off-{toast_ui['engine']}")
        page.keyboard.press("Escape")
        expect(page.locator(MENU)).to_have_count(0)
        page.locator(f"{TOAST_SEL} .toast-dismiss").click()
        _wait_toasts([tab], 0)
        page.wait_for_timeout(300)  # the dismissed notice has left the column

        # 2. Covered again by a fresh menu; it closes, and the next build is announced once without a new read.
        cover()
        _push([tab], state, _offer(_sha("2"), base, checked_at="2026-12-10T09:20:00Z"))
        _wait_toasts([tab], 0)
        assert _sha("2") not in page.evaluate(RECORD)
        reads = len(tab["reads"])
        page.keyboard.press("Escape")
        expect(page.locator(MENU)).to_have_count(0)
        _wait_toasts([tab], 1)
        assert page.evaluate(READABLE) is True
        assert _sha("2") in page.evaluate(RECORD) and len(tab["reads"]) == reads, "no new status read"
        page.locator(f"{TOAST_SEL} .toast-dismiss").click()
        _wait_toasts([tab], 0)
        page.wait_for_timeout(300)

        # 3. Covered again; the window widens with the menu still open. The menu keeps its coordinates, the column moves
        #    away from under it: the next build is announced once there, without a new read, and the menu stays.
        cover()
        _push([tab], state, _offer(_sha("3"), base, checked_at="2026-12-10T09:30:00Z"))
        _wait_toasts([tab], 0)
        assert _sha("3") not in page.evaluate(RECORD)
        reads = len(tab["reads"])
        menu_before = page.evaluate(MENU_BOX)
        page.set_viewport_size({"width": 1700, "height": 750})
        _wait_toasts([tab], 1)
        expect(page.locator(MENU)).to_have_count(1)
        assert page.evaluate(MENU_BOX) == menu_before, "the menu kept its place; only the column moved"
        assert page.evaluate(READABLE) is True
        shown = page.locator(f"{TOAST_SEL} .toast-action").bounding_box()
        assert not _crosses(page.evaluate(MENU_BOX), {"left": shown["x"], "top": shown["y"],
            "right": shown["x"] + shown["width"], "bottom": shown["y"] + shown["height"]}), "Update lies clear of the menu"
        assert _sha("3") in page.evaluate(RECORD) and len(tab["reads"]) == reads, "no new status read"
        _capture(page, f"update-toast-menu-window-widened-{toast_ui['engine']}")
        page.keyboard.press("Escape")
        expect(page.locator(MENU)).to_have_count(0)
        page.locator(f"{TOAST_SEL} .toast-dismiss").click()
        _wait_toasts([tab], 0)
        page.set_viewport_size({"width": 1100, "height": 750})
        page.wait_for_timeout(300)

        # 4. Covered again; the menu's own Share leaves it for the Share dialog, which then holds every page notice.
        #    Nothing shows or is recorded under the dialog; closed (nothing shared), the build is announced once
        #    without a new read.
        cover()
        _push([tab], state, _offer(_sha("4"), base, checked_at="2026-12-10T09:40:00Z"))
        _wait_toasts([tab], 0)
        reads = len(tab["reads"])
        page.locator(f'{MENU} [data-row-action="share"]').click()
        page.wait_for_selector("dialog.message-share[open]")
        expect(page.locator(MENU)).to_have_count(0)
        _wait_toasts([tab], 0)
        assert _sha("4") not in page.evaluate(RECORD), "nothing is shown or recorded under the Share dialog"
        page.keyboard.press("Escape")
        page.wait_for_selector("dialog.message-share[open]", state="detached")
        _wait_toasts([tab], 1)
        assert page.evaluate(READABLE) is True
        assert _sha("4") in page.evaluate(RECORD) and len(tab["reads"]) == reads, "no new status read"
        page.locator(f"{TOAST_SEL} .toast-dismiss").click()
        _wait_toasts([tab], 0)
        page.wait_for_timeout(300)

        # 5. A menu elsewhere (a right press on the message itself) holds nothing: the build shows and the menu stays.
        page.locator(".chat-bubble.assistant .message").click(button="right")
        expect(page.locator(MENU)).to_have_count(1)
        page.wait_for_timeout(300)
        assert not _crosses(page.evaluate(MENU_BOX), place["words"]) and not _crosses(page.evaluate(MENU_BOX), action), (
            "the menu stands away from the arrival's place")
        _push([tab], state, _offer(_sha("5"), base, checked_at="2026-12-10T09:50:00Z"))
        _wait_toasts([tab], 1)
        assert _sha("5") in page.evaluate(RECORD)
        expect(page.locator(MENU)).to_have_count(1)
        _capture(page, f"update-toast-distant-menu-{toast_ui['engine']}")
        assert posts == [], f"no mutating POST, saw POSTs {posts}"
    finally:
        context.close()

# The empty corner of the arrival's place: right of its Update and below its words, within the box they span together.
MENU_TO = """([left, top]) => { const m = document.querySelector('body > .chat-row-menu:not([data-leaving])');
    m.style.setProperty('--ui-popup-top', `${top}px`); m.style.setProperty('--ui-popup-left', `${left}px`); }"""
ACTIVE = "() => { const a = document.activeElement; return a ? (a.dataset?.rowAction || a.id || a.className || a.tagName) : ''; }"


def test_update_toast_menu_moved_to_the_empty_corner_between_words_and_update_no_longer_holds_it(toast_ui):
    """Astra (narrow re-review): the wait measured a cover against the words and Update one by one, but asked whether
    it had gone against the box they span together. A menu moved into the empty corner right of Update and below the
    words covers neither, yet kept the arrival waiting. It is announced once there, without a new status read, with
    the reader's focus left in the menu; a menu still over Update keeps it waiting."""
    from playwright.sync_api import expect

    base = _sha("0")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui)
    try:
        tab = _open_page(toast_ui, context, state, posts, history=HISTORY)
        page = tab["page"]
        page.wait_for_selector(".chat-bubble.assistant .message")
        place = page.evaluate(ARRIVAL_PLACE)
        words, action = place["words"], place["action"]
        assert words["bottom"] <= action["top"] and action["right"] + 40 < words["right"], (
            "Update stands below the words, short of their end", place)
        centre = [(action["left"] + action["right"]) / 2, (action["top"] + action["bottom"]) / 2]
        assert page.evaluate(OPEN_MENU_AT, [action["left"] - 8, action["top"] - 8]) is True
        page.wait_for_timeout(300)
        assert page.evaluate(TOP_AT, centre)["menu"] is True, "the menu lies over the arrival's Update"
        _push([tab], state, _offer(_sha("1"), base, checked_at="2026-12-10T10:10:00Z"))
        _wait_toasts([tab], 0)
        assert _sha("1") not in page.evaluate(RECORD), "a covered arrival was not shown"
        reads = len(tab["reads"])
        focus = page.evaluate(ACTIVE)

        # A move that still leaves the menu over Update holds the arrival: the control stays negative.
        page.evaluate(MENU_TO, [action["left"] + 4, action["top"] + 2])
        page.wait_for_timeout(300)
        assert _crosses(page.evaluate(MENU_BOX), action)
        _wait_toasts([tab], 0)
        assert _sha("1") not in page.evaluate(RECORD), "still over Update: not shown"

        # Into the empty corner: off the words and Update, still inside the box they span together.
        page.evaluate(MENU_TO, [action["right"] + 6, words["bottom"] + 2])
        page.wait_for_timeout(50)
        menu = page.evaluate(MENU_BOX)
        span = {"left": min(words["left"], action["left"]), "top": words["top"],
                "right": max(words["right"], action["right"]), "bottom": action["bottom"]}
        assert not _crosses(menu, words) and not _crosses(menu, action) and _crosses(menu, span), (
            "the menu lies only in the empty corner of the span", menu, place)
        _wait_toasts([tab], 1)
        assert page.evaluate(READABLE) is True
        assert _sha("1") in page.evaluate(RECORD) and len(tab["reads"]) == reads, "announced once, no new status read"
        expect(page.locator(MENU)).to_have_count(1)
        assert page.evaluate(ACTIVE) == focus, "the reader's focus stays where it was"
        _capture(page, f"update-toast-menu-in-empty-corner-{toast_ui['engine']}")
        assert posts == [], f"no mutating POST, saw POSTs {posts}"
    finally:
        context.close()


def test_update_toast_waits_for_the_dictionary_a_non_english_page_is_still_reading(toast_ui):
    """A German page whose dictionary read had not answered yet when its status offered a build measured the arrival
    in English and recorded it shown; the German words that came a moment later carried Update past the column's end.
    The arrival waits for the page's boot read of the dictionary (i18n.js), then is measured in the words shown: here
    it still finds no room, and once the window gives it, it is announced once, without a new status read."""
    base, sha = _sha("0"), _sha("e")
    state = {"status": _idle(base)}
    posts: list[str] = []
    held: list = []
    context = _context(toast_ui, viewport={"width": 414, "height": 420})
    try:
        tab = _open_page(toast_ui, context, state, posts, i18n=GERMAN, hold_i18n=held)
        page = tab["page"]
        assert len(held) == 1 and page.evaluate("document.documentElement.lang") != "de", "the dictionary read waits"
        facts = page.evaluate(FILL_FOR_TRANSLATION, ["An update to Ouroboros is available", GERMAN_WORDS])
        assert facts["enFits"] is True and facts["deFits"] is False and facts["read"] == 0, facts
        _push([tab], state, _offer(sha, base, checked_at="2026-12-10T10:20:00Z"))
        _wait_toasts([tab], 0, settle_ms=300, selector=ARRIVAL_SEL)
        assert sha not in page.evaluate(RECORD), "nothing is shown or recorded while the page's words are unknown"
        reads = len(tab["reads"])
        held[0].fulfill(json=GERMAN)
        page.wait_for_function("document.documentElement.lang === 'de'")
        _wait_toasts([tab], 0, settle_ms=300, selector=ARRIVAL_SEL)
        assert sha not in page.evaluate(RECORD), "measured in German, Update has no room: not shown"
        page.set_viewport_size({"width": 414, "height": 640})
        _wait_toasts([tab], 1, selector=ARRIVAL_SEL)
        assert page.locator(f"{ARRIVAL_SEL} > .toast-words").inner_text().strip() == GERMAN_WORDS
        assert page.evaluate(READABLE) is True
        assert sha in page.evaluate(RECORD) and len(tab["reads"]) == reads, "announced once, no new status read"
        assert all(path == "/api/ui/i18n/missing" for path in posts), f"no mutating POST but word reports, saw {posts}"
    finally:
        context.close()


FOCUS_FACTS = """() => {
    const a = document.activeElement;
    const sidebar = document.getElementById('primary-sidebar');
    return { id: a?.id || '', toggle: Boolean(a?.matches?.('[data-mobile-nav-toggle]')),
             action: Boolean(a?.classList?.contains('toast-action')), body: a === document.body || !a,
             visible: Boolean(a && a.getClientRects().length && !a.closest('[inert]')),
             drawerInert: Boolean(sidebar?.closest('[inert]') || sidebar?.inert),
             layout: document.documentElement.dataset.layout || '' };
}"""


def _applying(target: str, base_sha: str, op: str, at: str) -> dict:
    return _offer(target, base_sha, checked_at=at, update_tx={"active": True, "phase": "applying"},
                  update_progress={"operation_id": op, "generation": "g", "current_generation": True,
                                   "active": True, "stage": "applying"})


@pytest.mark.parametrize("viewport", [(390, 844), (1100, 750)], ids=["phone-drawer-closed", "desktop"])
def test_update_toast_retired_by_an_apply_begun_elsewhere_hands_its_focus_on(toast_ui, viewport):
    """Astra 4: a reader whose focus stood on the arrival's Update when another window started Apply lands, once the
    row is painted, on a control it can reach: the capsule that now says Updating… on a desktop, the menu button on a
    phone whose closed drawer is inert. Focus that stood elsewhere is left where it was."""
    width, height = viewport
    base = _sha("0")
    state = {"status": _idle(base)}
    posts: list[str] = []
    context = _context(toast_ui, viewport={"width": width, "height": height})
    try:
        tab = _open_page(toast_ui, context, state, posts)
        page = tab["page"]
        _push([tab], state, _offer(_sha("1"), base, checked_at="2026-12-10T08:00:00Z"))
        _wait_toasts([tab], 1)
        page.locator(f"{TOAST_SEL} .toast-action").focus()
        assert page.evaluate(FOCUS_FACTS)["action"] is True
        _push([tab], state, _applying(_sha("1"), base, "op-1", "2026-12-10T08:01:00Z"))
        _wait_toasts([tab], 0)
        page.evaluate(SETTLE_FRAMES)
        facts = page.evaluate(FOCUS_FACTS)
        if width < 700:
            assert facts["drawerInert"] is True, ("the phone's drawer is closed and inert", facts)
            assert facts["toggle"] is True and facts["visible"] is True, ("lands on the menu button", facts)
        else:
            assert facts["id"] == "update-pill" and facts["visible"] is True, ("lands on the capsule", facts)
            assert page.locator("#update-pill").inner_text().strip() == "Updating…", facts
        _capture(page, f"update-toast-apply-elsewhere-focus-{width}-{toast_ui['engine']}")
        # The next build's toast retired the same way while the reader types: focus stays in the composer.
        _push([tab], state, {**_idle(base), "check_ok": True, "checked_at": "2026-12-10T08:02:00Z"})
        _push([tab], state, _offer(_sha("2"), base, checked_at="2026-12-10T08:03:00Z"))
        _wait_toasts([tab], 1)
        page.locator("#chat-input").focus()
        _push([tab], state, _applying(_sha("2"), base, "op-2", "2026-12-10T08:04:00Z"))
        _wait_toasts([tab], 0)
        page.evaluate(SETTLE_FRAMES)
        assert page.evaluate(FOCUS_FACTS)["id"] == "chat-input", "unrelated focus stays where the reader left it"
        assert posts == [], f"no mutating POST, saw POSTs {posts}"
    finally:
        context.close()
