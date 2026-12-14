"""Another Ouroboros opens in this window and Home brings me back (#4920, owner choice №9, 13.12.2026).

Two separate installations, each the real ``server.py`` of its own candidate checkout with its own data
(``tests/separate_ui_support.real_core``), run at once and are linked the way their owners link them: the
real invitation, introduction and six-digit confirmation of ``ouroboros.peer_links`` on both data roots,
with only the introduction's network hop replaced by a direct call. Coda is a letters-only contact of Home:
its link is real and confirmed, but its synthetic data is seeded offline and it has no listening service or saved address.

* Home is ``http://localhost:<port>``, without a network password. It is the only side where an address
  is typed: the owner saves the guest's address in Circles.
* The guest, Velm, has a synthetic network password and is reached only through a small forwarding proxy
  on ``127.0.0.1``. The core never gates a loopback client, so the proxy forwards the TEST-NET-2 visitor
  ``scripts.peer_window_fixture.VISITOR`` (``X-Forwarded-For``, overwritten, never appended);
  uvicorn trusts it from the 127.0.0.1 socket. The browser therefore meets the server's own built-in
  sign-in form: one wrong password leaves that document in place; the right one replaces it in the same
  history entry. Both use the ordinary JSON login endpoint; only success creates an auth cookie.
  Cookies isolate by host, not port, so ``localhost`` and ``127.0.0.1`` keep separate jars.
* The guest keeps no address for Home, so its Home control has to find the way back through this tab's
  history, after the sign-in pages that came between.

The journey, in one tab: Home's Main with its seed; Coda's face opens its letters here (Circles), without
leaving Home; Coda's link is removed from both open clients' rosters; Velm's address is saved; a Main draft; Velm's face
opens Velm's own interface in the same tab (sign-in first); a Main draft and a project draft there, with
the project's real history; Home, and Home's draft is still there; Velm again (no sign-in now), its drafts
restored and the project reopened with its history read again; a project created through Velm's own UI
exists on Velm and not on Home; Home still works after reauthenticating on a Project entry and, without the
Navigation API, using browser Back and reload to revisit the first guest entry;
the same round trip at phone width. Finally Home adds enough dormant
contacts to overflow the rail, and the browser wheels to the far end. No request carries one side's
words to the other origin, and nothing reaches any third origin.

Optional evidence: with ``OUROBOROS_PEER_QA_DIR`` set, PNGs named
``<engine>-<desktop|phone>-<light|dark>-<home|guest>.png`` (8 per engine) plus
``<engine>-desktop-light-signin.png``, ``<engine>-desktop-light-many.png`` and the folded/expanded
``<engine>-phone-light-waiting-*.png``. Desktop 1000x681, phone 375x667.

Run (set the evidence folder in the command after ``--`` because safe_test scrubs it):
``OUROBOROS_RUN_UI_SMOKE=1 python -I -S scripts/safe_test.py --
env OUROBOROS_PEER_QA_DIR=/abs/dir .venv/bin/python -m pytest -o addopts='' -p no:cacheprovider
-m ui_browser tests/test_peer_pair_window_browser.py``. One engine:
``OUROBOROS_UI_BROWSER_ENGINE=webkit`` (CI lanes) or ``-k webkit``.
"""
from __future__ import annotations

import json
import os
import socket
import urllib.request
import uuid
from pathlib import Path
from urllib.parse import parse_qs, unquote_plus, urlsplit

import pytest

from scripts.peer_window_fixture import Door, link
from tests.separate_ui_support import PASSWORD, real_core
from tests.test_client_views_browser import _observe_peer_login_handoff
from tests.ui_console_errors import ENGINE_READS, PageErrors, record_console_errors, unexpected_console_errors

pytestmark = [pytest.mark.ui_browser]

ENGINE = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE")
DESKTOP = {"width": 1000, "height": 681}
PHONE = {"width": 375, "height": 667}
WRONG_PASSWORD = "not-the-pair-password"  # synthetic, like PASSWORD
CONNECTED = "() => window.__ouroWs?.isConnected?.() === true"
# The rail the head and the phone's chat toolbar hold (web/modules/peer_faces.js).
HEAD = ".sidebar-head"
STRIP = "#page-chat .chat-toolbar-row"
MAIN = "#page-chat.active"
DRAFT = f"{MAIN} #chat-input"
CHAT_HEADER = f"{MAIN} .chat-page-header"
SCOPE = 'meta[name="ouroboros-chat-preview-scope"]'
RAIL_SIZE = 12


def _main_rows(prefix: str, count: int = 6) -> list[dict]:
    return [{"ts": f"2026-12-13T09:{index:02d}:00Z", "chat_id": 1, "direction": "out" if index % 2 else "in",
             "text": f"{prefix} {index:02d}"} for index in range(count)]


def _seed_main(data: Path, prefix: str) -> None:
    """Main's rows as the running server stores them."""
    from ouroboros import dialogue_store

    for row in _main_rows(prefix):
        dialogue_store.append(data, "chat", row)


def _seed_project(data: Path, project_id: str, name: str, prefix: str) -> int:
    from tests._room_browser_shared import _seed_room

    rows = [{"ts": f"2026-12-13T08:{index:02d}:00Z", "direction": "out" if index % 2 else "in",
             "text": f"{prefix} {index:02d}"} for index in range(5)]
    return _seed_room(data, project_id, name, rows)[0]


def _dormant_contact(path, home, unopened_url, name):
    """A real confirmed link with file-only state on the far side; no extra listening service."""
    from tests._peer_letters_shared import init_control_state

    (path / "memory").mkdir(parents=True)
    init_control_state(path, enabled=False)
    view, _ = link(path, home.data_dir, inviter_url=unopened_url, accepter_url=home.url,
                   inviter_calls="Atlas", accepter_calls=name)
    return view


def _projects(url: str) -> list[dict]:
    """A core's own project list, read on loopback beside the browser (never through the visitor's door)."""
    with urllib.request.urlopen(url + "/api/projects?all=1", timeout=10) as response:  # noqa: S310 - loopback
        return json.loads(response.read())["projects"]


@pytest.fixture
def pair(tmp_path, monkeypatch):
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("set OUROBOROS_RUN_UI_SMOKE=1 for the two-installation browser proof")
    pytest.importorskip("playwright.sync_api")
    # Reproduce the server's default trust of its local forwarding socket in the disposable children.
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    with real_core(tmp_path / "home", password="", ui_dir="") as home, \
            real_core(tmp_path / "guest", password=PASSWORD, ui_dir="") as guest, socket.socket() as unopened:
        # Each first boot made its own install identity; the links and seeds are written while both are down.
        home.stop()
        guest.stop()
        unopened.bind(("127.0.0.1", 0))  # Held, not listening; revocation cannot reach an unrelated service.
        unopened_url = f"http://127.0.0.1:{unopened.getsockname()[1]}"
        velm, atlas = link(
            guest.data_dir, home.data_dir,
            inviter_url=guest.url, accepter_url=home.url,
            inviter_calls="Atlas", accepter_calls="Velm")
        coda = _dormant_contact(tmp_path / "coda", home, unopened_url, "Coda")
        _seed_main(home.data_dir, "Atlas main seed")
        _seed_main(guest.data_dir, "Velm main seed")
        home_chat = _seed_project(home.data_dir, "home-notes", "Home notes", "Home notes row")
        project_chat = _seed_project(guest.data_dir, "benchmark-sweep", "Benchmark sweep", "Sweep row")
        home.start()
        guest.start()
        proxy = Door(guest.port)
        try:
            yield {"home": home, "guest": guest, "proxy": proxy, "home_origin": f"http://localhost:{home.port}",
                   "velm": velm["link_id"], "home_velm_place": velm["place_id"], "guest_home_place": atlas["place_id"],
                   "coda": coda["link_id"], "home_coda_place": coda["place_id"], "project_chat": project_chat,
                   "home_chat": home_chat, "unopened_url": unopened_url}
        finally:
            proxy.close()


class _Journey:
    """One tab, its requests by origin, and the optional evidence folder."""

    def __init__(self, page, engine: str, pair: dict, nonce: str):
        self.page, self.engine, self.pair = page, engine, pair
        self.home_origin, self.guest_origin = pair["home_origin"], pair["proxy"].url
        self.foreign_words = {
            self.guest_origin: (f"HOME-MAIN-DRAFT-{nonce}", "Atlas main seed", "Home notes", "Coda"),
            self.home_origin: (f"VELM-MAIN-DRAFT-{nonce}", f"VELM-PROJECT-DRAFT-{nonce}", "Velm main seed",
                               "Benchmark sweep", "Sweep row", f"Pair window check {nonce}", PASSWORD, WRONG_PASSWORD),
        }
        self.requests: list[dict] = []
        self.documents: list[dict] = []
        self.responses: list[dict] = []
        self.console = record_console_errors(page, page_errors=False)
        page.context.on("request", self._request)
        page.on("response", self._response)
        page.on("websocket", self._socket)
        qa = os.environ.get("OUROBOROS_PEER_QA_DIR", "").strip()
        self.qa = Path(qa) if qa else None
        if self.qa is not None:
            self.qa.mkdir(parents=True, exist_ok=True)

    def _request(self, request):
        body = (request.post_data_buffer or b"").decode("utf-8", errors="replace")
        self._record_request(request.url, request.method, body)

    def _record_request(self, url: str, method: str, body: str) -> None:
        # Compare while handling the event; keep no password, cookie value or wire text in diagnostics.
        origin = _origin(url)
        wire = unquote_plus(url + "\n" + body)
        path = urlsplit(url).path
        for secret in (PASSWORD, WRONG_PASSWORD):
            path = path.replace(secret, "<redacted>")
        self.requests.append({"origin": origin, "path": path, "method": method,
                              "foreign": any(word in wire for word in self.foreign_words.get(origin, ()))})

    def _socket(self, socket):
        def sent(payload):
            text = payload if isinstance(payload, str) else payload.decode("utf-8", errors="replace")
            self._record_request(socket.url, "WS", text)
        socket.on("framesent", sent)

    def _response(self, response):
        request = response.request
        url = response.url.replace(PASSWORD, "<redacted>").replace(WRONG_PASSWORD, "<redacted>")
        record = {"url": url, "status": response.status, "method": request.method}
        self.responses.append(record)
        if request.resource_type == "document" and request.is_navigation_request() and request.frame == self.page.main_frame:
            self.documents.append({**record, "referer": request.header_value("referer") or ""})

    @property
    def origin(self) -> str:
        return _origin(self.page.url)

    def ready(self, origin: str) -> None:
        self.page.wait_for_url(lambda url: _origin(url) == origin, wait_until="commit", timeout=30_000)
        self.page.wait_for_function(CONNECTED, timeout=30_000)
        self.page.locator(DRAFT).wait_for(timeout=30_000)

    def storage_holds(self, text: str) -> bool:
        return self.page.evaluate("""(text) => [localStorage, sessionStorage].some((store) => {
            for (let i = 0; i < store.length; i++) if (String(store.getItem(store.key(i))).includes(text)) return true;
            return false; })""", text)

    def type_draft(self, selector: str, text: str) -> None:
        field = self.page.locator(selector)
        field.click()
        field.fill(text)
        self.page.wait_for_function("""(text) => [localStorage, sessionStorage].some((store) => {
            for (let i = 0; i < store.length; i++) if (String(store.getItem(store.key(i))).includes(text)) return true;
            return false; })""", arg=text, timeout=10_000)

    def expect_main(self, draft: str, seed: str) -> None:
        from playwright.sync_api import expect

        field = self.page.locator(DRAFT)
        expect(field).to_be_visible()
        expect(field).to_be_editable()
        expect(field).to_have_value(draft, timeout=15_000)
        expect(self.page.locator(f"{MAIN} #chat-messages")).to_contain_text(seed, timeout=20_000)
        expect(self.page.locator("#project-panel.open")).to_have_count(0)

    def shoot(self, name: str, *, themes=("light", "dark"), side: str, page=None) -> None:
        if self.qa is None:
            return
        page = self.page if page is None else page
        for theme in themes:
            page.emulate_media(color_scheme=theme)
            if side == "signin":
                # This is the standalone auth response: the visible form is the screenshot oracle.
                page.locator("form.gate #password").wait_for()
            else:
                page.wait_for_function("theme => document.documentElement.dataset.theme === theme", arg=theme)
            label = f"{self.engine}-{name}-{theme}-{side}"
            page.screenshot(path=str(self.qa / f"{label}.png"), animations="disabled")
        page.emulate_media(color_scheme="light")

    def open_guest_project(self, panel: str) -> None:
        from playwright.sync_api import expect

        def is_room_read(response):
            parts = urlsplit(response.url)
            return (response.request.method == "GET" and parts.path == "/api/chat/history"
                    and parse_qs(parts.query).get("chat_id") == [str(self.pair["project_chat"])])

        with self.page.expect_response(is_room_read) as history:
            self.page.locator('.nav-project-row[data-project-id="benchmark-sweep"]').click()
        assert (_origin(history.value.url), history.value.status) == (self.guest_origin, 200)
        expect(self.page.locator(f"{panel}:not([hidden]) .chat-messages")).to_contain_text("Sweep row 04", timeout=20_000)

    def expect_login_attempts(self, statuses: list[int]) -> None:
        attempts = [r["origin"] for r in self.requests if r["method"] == "POST" and r["path"] == "/auth/login"]
        posts = [r["status"] for r in self.pair["proxy"].records if r["method"] == "POST" and r["path"] == "/auth/login"]
        assert attempts == [self.guest_origin] * len(statuses) and posts == statuses, (attempts, posts)

    def assert_no_crossing(self) -> None:
        """No request carries one side's words to the other origin, and no request leaves the pair."""
        strangers = sorted({r["origin"] for r in self.requests} - {self.home_origin, self.guest_origin})
        assert not strangers, f"requests left the pair of installations: {strangers}"
        crossings = [(r["method"], r["origin"], r["path"]) for r in self.requests if r["foreign"]]
        assert not crossings, f"other installation's words reached {crossings}"

    def assert_only_expected_http_errors(self, expected_401) -> None:
        allowed, unexpected = [], []
        remaining_401 = set(expected_401)
        for row in self.responses:
            url, method, status = row["url"], row["method"], row["status"]
            if status < 400:
                continue
            path = urlsplit(url).path
            if status == 401 and (method, url) in remaining_401:
                remaining_401.remove((method, url))
                allowed.append((path, status))
            elif status == 503 and path in ENGINE_READS:
                allowed.append((path, status))
            else:
                unexpected.append(row)
        assert not unexpected and not remaining_401, (unexpected, remaining_401)
        console = self.console.copy()
        for path, status in allowed:
            if status == 401:
                # Ignore only the renderer's network line for an observed gate response, not application errors.
                line = "Failed to load resource: the server responded with a status of 401"
                match = next((e for e in console if e[1] == path and e[0].startswith(line)), None)
                if match:
                    console.remove(match)
        unexpected = unexpected_console_errors(console, allowed)
        assert not unexpected, unexpected


def _origin(url: str) -> str:
    parts = urlsplit(url)
    scheme = {"ws": "http", "wss": "https"}.get(parts.scheme, parts.scheme)
    return f"{scheme}://{parts.netloc}" if scheme in {"http", "https"} else scheme


def _cookies(context, host: str) -> list[str]:
    return [cookie["name"] for cookie in context.cookies() if cookie["domain"].lstrip(".") == host]


def _expect_json_login(response, status: int) -> None:
    assert response.status == status
    assert not response.request.is_navigation_request()
    assert (response.request.header_value("content-type") or "").split(";", 1)[0] == "application/json"
    assert (response.header_value("content-type") or "").split(";", 1)[0] == "application/json"


def _expect_guest_identity(journey, face_fill: str, *, phone: bool = False) -> None:
    from playwright.sync_api import expect

    page = journey.page
    if phone:
        title = page.locator(f"{CHAT_HEADER} .app-page-title")
        icon = page.locator(f"{CHAT_HEADER} .app-page-title-row")
    else:
        title = page.locator(f"{HEAD} .nav-ouro-name")
        icon = page.locator(f"{HEAD} .nav-ouro-ava")
    expect(title).to_be_visible()
    expect(title).to_have_text(urlsplit(journey.guest_origin).netloc)
    page.locator('html[data-peer-here]').wait_for(state="attached")
    expect(icon).to_be_visible()
    fill = icon.evaluate(r"""(el, pseudo) => {
        const style = getComputedStyle(el, pseudo);
        if (pseudo && (style.content === 'none' || parseFloat(style.width) <= 0)) return null;
        const image = /^url\(["']?data:image\/svg\+xml,([^"']+)["']?\)$/.exec(style.backgroundImage);
        if (!image) return null;
        return new DOMParser().parseFromString(decodeURIComponent(image[1]), 'image/svg+xml')
            .querySelector('path')?.getAttribute('fill');
    }""", "::before" if phone else None)
    assert fill == face_fill, "the guest did not wear the face selected on Home"


def _expect_localized_return_without_private_misses(journey):
    result = journey.page.evaluate("""async () => {
        // The served index maps the exact /static key to its content-addressed module.
        // Importing any other URL would use another, disconnected instance (or 404).
        const key = '/static/modules/i18n.js';
        const mapped = JSON.parse(document.querySelector('script[type=importmap]').textContent).imports[key];
        if (!mapped?.startsWith(key + '?v=')) throw new Error('the served i18n module has no version mapping');
        const i18n = await import(key);
        const misses = [];
        i18n.setMissTransport(({items}) => { misses.push(...items); });
        await i18n.setLanguage('es', {language: 'es', english: false, revision: 100,
            entries: {'Back to {name}': {text: 'Volver a {name}'}, 'code:peer.face.home': {text: 'Inicio'}}});
        try {
            const head = document.querySelector('.sidebar-head');
            const title = document.querySelector('#page-chat .chat-page-header .app-page-title');
            i18n.translateNow(head);
            i18n.translateNow(title);
            await i18n.flushMisses();
            const control = head.querySelector('[data-peer-home]');
            return {label: control.getAttribute('aria-label'), word: control.querySelector('.peer-seat-line').textContent,
                title: title.textContent, keys: misses.map(({key}) => key)};
        } finally {
            await i18n.setLanguage('en', {language: 'en', english: true, entries: {}});
        }
    }""")
    host = urlsplit(journey.guest_origin).netloc
    assert (result["label"], result["word"], result["title"]) == ("Volver a Atlas", "Inicio", host)
    assert "code:peer.faces.return" in result["keys"], "the miss observer did not see the real render"
    assert not [key for key in result["keys"] if any(word in key for word in ("Atlas", host))], result["keys"]


def _expect_phone_targets(page, *targets):
    """Measure real hit areas as well as boxes; neither a cropped scroller nor a sibling can receive the edge."""
    from playwright.sync_api import expect

    assert page.evaluate("matchMedia('(pointer: coarse)').matches")
    for target in targets:
        expect(target).to_be_visible()
        box = target.evaluate("""el => {
            const b = el.getBoundingClientRect(), x = b.x + b.width / 2, y = b.y + b.height / 2;
            return [b.width, b.height, [[x - 21, y], [x + 21, y], [x, y - 21], [x, y + 21]]
                .every(([px, py]) => el.contains(document.elementFromPoint(px, py)))];
        }""")
        assert box[0] >= 43.9 and box[1] >= 43.9 and box[2], box
    toolbar = page.locator(STRIP)
    assert toolbar.evaluate("""el => {
        const r = el.getBoundingClientRect();
        const middle = (r.top + r.bottom) / 2;
        return el.scrollWidth <= el.clientWidth + 1 && [...el.children].every(control => {
            const b = control.getBoundingClientRect();
            return !b.width || getComputedStyle(control).position === 'absolute' || b.top < middle && b.bottom > middle;
        });
    }"""), "the composer toolbar wrapped or began scrolling"


def _right_of(question, peer) -> None:
    from playwright.sync_api import expect

    expect(question).to_be_visible()
    expect(peer).to_be_visible()
    left, right = question.bounding_box(), peer.bounding_box()
    assert left and right and left['x'] + left['width'] <= right['x'] + 1, (left, right)
    assert abs((left['y'] + left['height'] / 2) - (right['y'] + right['height'] / 2)) <= 2, (left, right)
    # Together, not merely ordered: the chip and the face each claim the row's free space with an auto
    # margin, and two claims would split it (web/style.css, the sibling rule gives one away). What
    # separates them here can only be the row's own gap.
    gap = question.evaluate(
        """(el, peerLeft) => {
            const row = el.closest('.chat-toolbar-row');
            return { between: peerLeft - el.getBoundingClientRect().right,
                     row: parseFloat(getComputedStyle(row).columnGap) || 0 };
        }""",
        right['x'],
    )
    assert -1 <= gap['between'] <= gap['row'] + 1, gap


def _remove_coda(journey, browser, coda_face, face, velm_face):
    from playwright.sync_api import expect

    pair, page = journey.pair, journey.page
    observer_context = browser.new_context(viewport=PHONE, has_touch=True, color_scheme="light", locale="en-US")
    try:
        observer = observer_context.new_page()
        # Only add a waiting Project question to the real census. Its card is off this feed, so the real waiting
        # capsule stays visible. Leave roster, WebSocket, theme and composer untouched and prove the actual revoke.
        question = {"task_id": "pair-layout-task", "quiz_id": "pair-layout-quiz", "quiz_state": "open",
                    "project_id": "home-notes", "project_name": "Home notes", "project_chat_id": pair["home_chat"],
                    "question": "Keep the sample?", "options": ["Yes", "No"], "ts": "2026-12-13T09:00:00Z"}

        def with_waiting_question(route):
            response = route.fetch()
            route.fulfill(response=response, json={**response.json(), "current_questions": [question],
                                                    "current_questions_complete": True})

        observer.route(lambda url: urlsplit(url).path == "/api/state", with_waiting_question)
        observer.goto(journey.home_origin + "/")
        observer.wait_for_function(CONNECTED)
        folded = observer.locator(f"{STRIP} .peer-toggle")
        waiting = observer.locator(f"{STRIP} .chat-question-nav")
        toolbar = observer.locator(STRIP)
        expect(waiting).to_have_accessible_name("1 unanswered: show the next question")
        _expect_phone_targets(observer, folded)
        _right_of(waiting, folded)
        before = toolbar.bounding_box()
        assert before, "folded Main composer row is missing"
        journey.shoot("phone", themes=("light",), side="waiting-folded", page=observer)
        folded.tap()
        cells = observer.locator(f"{STRIP} .peer-row .peer-cell")
        expect(cells).to_have_count(2)
        expect(waiting).to_be_hidden()
        _expect_phone_targets(observer, cells.first, cells.last, folded)
        journey.shoot("phone", themes=("light",), side="waiting-expanded", page=observer)
        folded.tap()
        expect(folded).to_have_attribute("aria-expanded", "false")
        _expect_phone_targets(observer, folded)
        _right_of(waiting, folded)
        after = toolbar.bounding_box()
        assert after and abs(before['height'] - after['height']) <= 1, (before, after)
        folded.tap()  # keep the existing revoke-while-expanded case
        expect(folded).to_have_attribute("aria-expanded", "true")
        observer.evaluate("""place => {
            document.__peerRosterWitness = {changed: false};
            window.__ouroWs.on('extension_lifecycle', frame => {
                if (frame.skill === 'ouroboros' && frame.action === 'place_changed' && frame.data?.place_id === place)
                    document.__peerRosterWitness.changed = true;
            });
        }""", pair["home_coda_place"])

        coda_row = f'[data-own-row="{pair["home_coda_place"]}"]'
        if page.locator(coda_row).get_attribute("open") is None:
            page.locator(f"{coda_row} > summary").click()
        page.locator(f'{coda_row} [data-own-act="remove"][data-place="{pair["home_coda_place"]}"]').click()
        page.locator(".confirm-dialog").get_by_role("button", name="Remove link", exact=True).click()
        expect(page.locator(f'{HEAD}[data-peer-faces="one"] {velm_face}')).to_have_count(1, timeout=15_000)
        expect(coda_face).to_have_count(0)
        expect(page.locator(face)).to_have_attribute("aria-label", "Velm: your letters")

        observer.wait_for_function("() => document.__peerRosterWitness?.changed === true")
        expect(observer.locator(f'{STRIP} [data-peer-link="{pair["coda"]}"]')).to_have_count(0)
        single = observer.locator(f"{STRIP} {velm_face}")
        _expect_phone_targets(observer, single)
        _right_of(waiting, single)
        assert observer.evaluate("() => document.__peerRosterWitness?.changed === true"), "the observing client reloaded"
    finally:
        observer_context.close()


def _fill_password(field, synthetic_password: str) -> None:
    # Keep even Playwright's locator failure log from including the input value.
    from playwright.sync_api import Error as PlaywrightError

    try:
        field.fill(synthetic_password)
    except PlaywrightError:
        raise AssertionError("could not fill the guest's password field") from None


def _home_control_or_gap(journey: _Journey, where: str):
    """The guest's Home control; when the tab's way back is unknown here, say which branch of peer_door.js left it."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    page = journey.page
    try:
        page.locator(f'{HEAD}[data-peer-faces="home"] [data-peer-home]').wait_for(timeout=15_000)
    except PlaywrightTimeout:
        facts = page.evaluate("""() => ({navigation: typeof window.navigation,
            index: window.navigation?.currentEntry?.index ?? null, marked: Boolean(history.state?.ouroPeerArrival),
            layers: history.state?.ouroLayers ?? null, length: history.length,
            visit: sessionStorage.getItem('ouroboros.peer-visit') !== null,
            faces: document.querySelector('.sidebar-head')?.dataset.peerFaces ?? null})""")
        pytest.fail(f"{journey.engine}: no Home control on the guest {where}. Check the reciprocal link and "
                    f"peer_door.js homeRoute, including its no-Navigation-API branch after sign-in. Facts: {facts}")
    return page.locator(f"{HEAD} [data-peer-home]")


def _exercise_long_rail(journey, tmp_path):
    from playwright.sync_api import expect

    pair, page = journey.pair, journey.page
    # After proving the actual Home return, reload to read the expanded roster from the same Home server.
    for n in range(1, RAIL_SIZE):
        _dormant_contact(tmp_path / f"rail-{n}", pair["home"], pair["unopened_url"], f"Peer {n:02}")
    page.set_viewport_size(DESKTOP)
    page.reload()
    journey.ready(journey.home_origin)
    selector = f"{HEAD} .peer-cells"
    rail = page.locator(selector)
    expect(rail.locator(".peer-cell")).to_have_count(RAIL_SIZE, timeout=20_000)
    box = rail.bounding_box()
    left, width, total = rail.evaluate("el => [el.scrollLeft, el.clientWidth, el.scrollWidth]")
    assert box and left == 0 and total > width + 100, (box, left, width, total)
    # Neither scrollLeft assignment nor Playwright click auto-scroll can pass this input check.
    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    page.mouse.wheel(0, total)
    page.wait_for_function("sel => { const rail = document.querySelector(sel); "
                           "return rail && rail.scrollLeft >= rail.scrollWidth - rail.clientWidth - 2; }",
                           arg=selector)
    expect(rail.get_by_role("button", name=f"Peer {RAIL_SIZE - 1:02}: your letters", exact=True)).to_be_in_viewport()
    journey.shoot("desktop", themes=("light",), side="many")


@pytest.mark.parametrize("engine", [ENGINE] if ENGINE else ["chromium", "webkit"])
def test_another_main_opens_in_this_window_signs_in_and_home_keeps_both_drafts(pair, engine, tmp_path):
    from playwright.sync_api import expect, sync_playwright

    from ouroboros.server_auth import AUTH_COOKIE_NAME

    nonce = uuid.uuid4().hex[:8]
    home_draft, guest_draft, project_draft = (f"HOME-MAIN-DRAFT-{nonce}", f"VELM-MAIN-DRAFT-{nonce}",
                                              f"VELM-PROJECT-DRAFT-{nonce}")
    created = f"Pair window check {nonce}"
    home_origin, guest_origin, velm = pair["home_origin"], pair["proxy"].url, pair["velm"]
    visit_path = f"/?_ouro_visit={velm}"
    visit_url = guest_origin + visit_path
    project = '[id="panel-pchat-benchmark-sweep"]'
    velm_face = f'[data-peer-link="{velm}"]'
    face = f"{HEAD} {velm_face}"
    project_input = f"{project} .chat-input-wrap textarea"

    with sync_playwright() as playwright:
        browser = getattr(playwright, engine).launch(headless=True)
        try:
            context = browser.new_context(viewport=DESKTOP, color_scheme="light", locale="en-US")
            if engine == "webkit":
                # Keep a real fallback run even when this engine gains the Navigation API.
                context.add_init_script("Object.defineProperty(window, 'navigation', { value: undefined });")
            page = context.new_page()
            extra_pages = []
            context.on("page", lambda opened: extra_pages.append(opened))
            errors = PageErrors(page, engine)
            dialogs: list[str] = []
            page.on("dialog", lambda dialog: (dialogs.append(dialog.message), dialog.dismiss()))
            journey = _Journey(page, engine, pair, nonce)

            # 1. Home: its Main with its seed, and both contacts beside it.
            page.goto(home_origin + "/")
            journey.ready(home_origin)
            journey.expect_main("", "Atlas main seed 05")
            home_scope = page.locator(SCOPE).get_attribute("content")
            assert home_scope and len(home_scope) == 16, home_scope
            expect(page.locator(f'{HEAD}[data-peer-faces="many"] .peer-cells .peer-cell')).to_have_count(2)
            coda_face = page.locator(f'{HEAD} [data-peer-link="{pair["coda"]}"]')
            expect(coda_face).to_have_attribute("aria-label", "Coda: your letters")
            expect(page.locator(face)).to_have_attribute("aria-label", "Velm: your letters")

            # 2. A letters-only face opens its letters here: Circles, the same page, no other origin.
            documents = len(journey.documents)
            coda_face.click()
            page.locator("#page-circles.active").wait_for()
            letters = page.locator(".place-sheet").filter(has_text="Coda")
            expect(letters).to_be_visible(timeout=15_000)  # its conversation, as Open conversation opens it
            assert journey.origin == home_origin and len(journey.documents) == documents
            assert all(r["origin"] == home_origin for r in journey.requests), journey.requests[-5:]
            page.keyboard.press("Escape")
            expect(letters).to_be_hidden(timeout=10_000)

            # 3. A real revoke from Circles updates both open clients without reloading the observer.
            _remove_coda(journey, browser, coda_face, face, velm_face)

            # 4. Velm's address, typed on Home only, kept on this device.
            velm_row = f'[data-own-row="{pair["home_velm_place"]}"]'
            if page.locator(velm_row).get_attribute("open") is None:
                page.locator(f"{velm_row} > summary").click()
            address = page.locator(f'input[data-peer-origin="{velm}"]')
            address.fill(guest_origin)
            address.press("Enter")
            expect(page.locator(face)).to_have_attribute("aria-label", "Open Velm here", timeout=10_000)
            expect(page.locator(f"{face} .peer-seat-line")).to_have_text(urlsplit(guest_origin).netloc)

            # 5. A draft in Home's Main.
            page.locator(f"{HEAD} .nav-ouro").click()
            journey.type_draft(DRAFT, home_draft)
            journey.expect_main(home_draft, "Atlas main seed 05")
            chosen_face = page.locator(f"{face} .peer-face svg")
            expect(chosen_face).to_be_visible()
            face_fill = chosen_face.locator("path").first.get_attribute("fill")
            assert face_fill

            # 6. Velm's face: the same tab goes to Velm, whose own sign-in comes first.
            with page.expect_response(lambda r: r.url == visit_url and r.request.is_navigation_request()) as entrance:
                page.locator(face).click()
            gate = entrance.value
            form = page.locator("form.gate")
            password = form.get_by_label("Password", exact=True)
            unlock = form.get_by_role("button", name="Unlock", exact=True)
            expect(unlock).to_be_visible(timeout=30_000)
            assert gate.status == 401 and gate.request.method == "GET", (gate.status, gate.url)
            assert not gate.request.header_value("referer") and page.evaluate("() => document.referrer") == ""
            expect(form.locator('input[name="next"]')).to_have_value(f"/?_ouro_visit={velm}")
            journey.shoot("desktop", themes=("light",), side="signin")
            # One wrong password: an in-place refusal, not a new document that happens to show the same text.
            page.evaluate("(id) => { document.__pairLoginDocument = id; }", nonce)
            gate_entries = page.evaluate("() => history.length")
            gate_documents = len(journey.documents)
            _fill_password(password, WRONG_PASSWORD)
            login_url = guest_origin + "/auth/login"

            def is_login(response):
                return response.url == login_url and response.request.method == "POST"

            with page.expect_response(is_login) as denial:
                unlock.click()
            expect(form.get_by_role("alert")).to_have_text("Invalid password.", timeout=15_000)
            expect(unlock).to_be_enabled()
            expect(page).to_have_url(visit_url)
            _expect_json_login(denial.value, 401)
            assert page.evaluate("(id) => document.__pairLoginDocument === id", nonce)
            assert page.evaluate("() => history.length") == gate_entries and len(journey.documents) == gate_documents
            expect(form.locator('input[name="next"]')).to_have_value(f"/?_ouro_visit={velm}")
            assert AUTH_COOKIE_NAME not in _cookies(context, "127.0.0.1")
            journey.expect_login_attempts([401])
            # The right one: JSON 200 and the actual destination it produced. The destination sees the
            # form's one-use handoff even though Playwright cannot read the old response body anymore.
            _fill_password(password, PASSWORD)
            _observe_peer_login_handoff(page, visit_url)
            with page.expect_response(is_login) as sign_in, page.expect_response(
                    lambda r: r.url == visit_url and r.request.is_navigation_request()) as replaced:
                unlock.click()
            _expect_json_login(sign_in.value, 200)
            assert replaced.value.status == 200 and replaced.value.request.method == "GET"
            assert replaced.value.request.redirected_from is None
            journey.ready(guest_origin)
            journey.expect_main("", "Velm main seed 05")
            journey.shoot("desktop", side="guest")
            assert page.evaluate("window.__testPeerLoginHandoff === true"), "expected the signed-in mark for this GET"
            assert page.evaluate("() => history.length") == gate_entries
            assert not page.evaluate("(id) => document.__pairLoginDocument === id", nonce)
            journey.expect_login_attempts([401, 200])
            assert AUTH_COOKIE_NAME in _cookies(context, "127.0.0.1")
            assert AUTH_COOKIE_NAME not in _cookies(context, "localhost")
            assert "_ouro_visit" not in page.url, page.url  # the visit's mark leaves the address
            guest_scope = page.locator(SCOPE).get_attribute("content")
            assert guest_scope and len(guest_scope) == 16 and guest_scope != home_scope, (guest_scope, home_scope)
            home_control = _home_control_or_gap(journey, "after its own sign-in")
            expect(home_control).to_have_attribute("aria-label", "Back to Atlas")
            _expect_guest_identity(journey, face_fill)
            _expect_localized_return_without_private_misses(journey)
            left = home_control.bounding_box()
            right = page.locator(f"{HEAD} .nav-ouro").bounding_box()
            assert left and right and left["x"] + left["width"] <= right["x"] + 1, (left, right)
            expect(page.locator(f"{HEAD} [data-peer-link]")).to_have_count(0)  # only the way back, never its own faces
            navigation = page.evaluate("() => typeof window.navigation")
            if engine == "webkit":
                assert navigation == "undefined", "this journey must exercise the History API fallback"

            # 7. Velm's Main draft, then its saved project with its real history, and a draft there.
            journey.type_draft(DRAFT, guest_draft)
            assert not journey.storage_holds(home_draft), "Home's draft is in the guest's storage"
            journey.open_guest_project(project)
            journey.type_draft(project_input, project_draft)

            # 8. Home from the still-open guest Project (the extra layer history entry is real).
            expect(page.locator("#project-panel.open")).to_be_visible()
            page.wait_for_function("() => history.state?.ouroLayers > 0")
            documents = len(journey.documents)
            home_control.click()
            journey.ready(home_origin)
            returned = "load" if len(journey.documents) > documents else "page cache"
            journey.expect_main(home_draft, "Atlas main seed 05")
            assert not journey.storage_holds(guest_draft) and not journey.storage_holds(project_draft)

            # 9. Velm again: signed in already, a direct arrival; both drafts restored, the project read again.
            with page.expect_response(lambda r: r.url == visit_url and r.request.is_navigation_request()) as revisit:
                page.locator(face).click()
            journey.ready(guest_origin)
            again = revisit.value
            assert again.status == 200 and not again.request.header_value("referer"), (again.status, again.url)
            expect(page.locator("#password")).to_have_count(0)
            journey.expect_main(guest_draft, "Velm main seed 05")
            journey.open_guest_project(project)
            expect(page.locator(project_input)).to_have_value(project_draft, timeout=15_000)
            page.locator("#project-panel-close").click()

            # 10. A project made through Velm's own UI lives on Velm only.
            expect(page.locator("#project-panel.open")).to_have_count(0)
            page.get_by_role("button", name="New project", exact=True).click()
            dialog = page.get_by_role("dialog", name="New project", exact=True)
            dialog.get_by_role("textbox", name="Name", exact=True).fill(created)
            expect(dialog.get_by_role("radio", name="No folder", exact=True)).to_be_checked()
            with page.expect_response(lambda r: r.url == guest_origin + "/api/projects" and r.request.method == "POST") as made:
                dialog.get_by_role("button", name="Create project", exact=True).click()
            assert made.value.status == 200
            project_id = made.value.json()["project"]["id"]
            expect(page.locator(f'.nav-project-row[data-project-id="{project_id}"]')).to_contain_text(created)
            expect(page.locator(f'[id="panel-pchat-{project_id}"]:not([hidden])')).to_be_visible()
            assert any(p["id"] == project_id and p["name"] == created for p in _projects(pair["guest"].url))
            assert not any(p["id"] == project_id or p["name"] == created for p in _projects(pair["home"].url))
            assert not any(p.get("name") == "Home notes" for p in _projects(pair["guest"].url))
            creates = [r for r in journey.requests if r["method"] == "POST" and r["path"] == "/api/projects"]
            assert creates and all(r["origin"] == guest_origin for r in creates), creates
            for absent in ("Coda", "Home notes", "Atlas main seed"):
                expect(page.locator("body")).not_to_contain_text(absent)
            assert page.evaluate("() => localStorage.getItem('ouroboros.peer-ui.v1')") is None
            page.locator("#project-panel-close").click()
            journey.expect_main(guest_draft, "Velm main seed 05")

            # 11. Cold return: replace the guest document while a real Project layer holds a history entry.
            page.wait_for_function("() => !history.state?.ouroLayers")
            page.locator('.nav-project-row[data-project-id="benchmark-sweep"]').click()
            expect(page.locator(f"{project}:not([hidden])")).to_be_visible()
            expect(page.locator(project_input)).to_have_value(project_draft, timeout=15_000)
            page.wait_for_function("() => history.state?.ouroLayers > 0")
            page.evaluate("() => { document.__pairBeforeRefresh = true; }")
            with page.expect_response(lambda r: _origin(r.url) == guest_origin and r.request.is_navigation_request()
                                      and "_ouro_refresh" in parse_qs(urlsplit(r.url).query)) as refresh:
                page.evaluate("() => window.__ouroWs._refreshWindow('ui-source')")
            assert refresh.value.status == 200
            page.wait_for_function("() => !document.__pairBeforeRefresh && window.__ouroWs?.isConnected?.() === true")
            journey.expect_main(guest_draft, "Velm main seed 05")
            assert journey.storage_holds(project_draft)
            # Expire the cookie, then reload this layered entry's clean address. The ordinary gate GET sees no visit
            # in its URL. It must use this exact entry's mark or the handoff its page left as it was reloaded, not a
            # stale tab record or another credential POST.
            expired_url = page.url
            assert "_ouro_visit" not in expired_url
            context.clear_cookies(name=AUTH_COOKIE_NAME, domain="127.0.0.1")
            expired = page.reload(wait_until="domcontentloaded")
            assert expired and expired.status == 401 and expired.url == expired_url
            expect(form.locator('input[name="next"]')).to_have_value(f"/?_ouro_visit={velm}")
            entries = page.evaluate("() => history.length")
            _fill_password(password, PASSWORD)
            with page.expect_response(is_login) as reauth, page.expect_response(
                    lambda r: r.url == visit_url and r.request.is_navigation_request()) as resumed:
                unlock.click()
            _expect_json_login(reauth.value, 200)
            assert resumed.value.status == 200 and resumed.value.request.method == "GET"
            assert resumed.value.request.redirected_from is None
            journey.ready(guest_origin)
            assert page.evaluate("window.__testPeerLoginHandoff === true"), "expected the renewed mark for this GET"
            assert not page.evaluate("sessionStorage.getItem('ouroboros.peer-departure')"), "the shell took the entry's handoff"
            assert "_ouro_visit" not in page.url and page.evaluate("() => history.length") == entries
            journey.expect_main(guest_draft, "Velm main seed 05")
            if navigation == "undefined":
                assert page.evaluate("history.state.ouroPeerBack") == 2
                # The Project entry's sign-in just used distance two. Browser Back and a reload bring back
                # the first entry of that same visit; the visible face must go one step to Home from there.
                page.go_back(wait_until="commit")
                page.reload(wait_until="domcontentloaded")
                journey.ready(guest_origin)
                journey.expect_main(guest_draft, "Velm main seed 05")
            _home_control_or_gap(journey, "after reauthentication and browser history traversal").click()
            journey.ready(home_origin)
            journey.expect_main(home_draft, "Atlas main seed 05")
            assert not journey.storage_holds(guest_draft) and not journey.storage_holds(project_draft)
            journey.shoot("desktop", side="home")

            # 12. The phone: the dot beside Main's toolbar both ways, and the guest's identity in Main's header.
            page.set_viewport_size(PHONE)
            dot = page.locator(f'{STRIP} [data-peer-link="{velm}"]')
            expect(dot).to_be_visible(timeout=15_000)
            expect(dot).to_have_attribute("aria-label", "Open Velm here")
            journey.shoot("phone", side="home")
            dot.click()
            journey.ready(guest_origin)
            journey.expect_main(guest_draft, "Velm main seed 05")
            home_dot = page.locator(f"{STRIP} [data-peer-home]")
            expect(home_dot).to_be_visible(timeout=15_000)
            expect(home_dot).to_have_attribute("aria-label", "Back to Atlas")
            _expect_guest_identity(journey, face_fill, phone=True)
            journey.shoot("phone", side="guest")
            home_dot.click()
            journey.ready(home_origin)
            journey.expect_main(home_draft, "Atlas main seed 05")
            assert not journey.storage_holds(guest_draft) and not journey.storage_holds("Velm main seed")

            _exercise_long_rail(journey, tmp_path)

            # Nothing crossed: requests, storage, scopes; no dialogs, no page errors.
            journey.expect_login_attempts([401, 200, 200])
            journey.assert_no_crossing()
            journey.assert_only_expected_http_errors({("GET", visit_url), ("POST", login_url), ("GET", expired_url)})
            assert not extra_pages, "switching opened another tab or window"
            assert not dialogs, dialogs
            assert not errors.unexpected(), errors.unexpected()
            print(f"[peer-pair] {engine}: navigation API {navigation}; first Home return {returned}; guest records {len(pair['proxy'].records)}; "
                  f"documents {[(_origin(d['url']), d['method'], d['status']) for d in journey.documents]}")
        finally:
            browser.close()
