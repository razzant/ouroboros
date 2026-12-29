"""``docs/examples/card_object`` as published, on a real server: a card in a message opens the exhibit it names.

The classic script runs in Chromium and WebKit through a card's whole life: several cards of one widget at once (also
on a phone's width in the light theme), a far scroll and back, a fourth frame, leaving the room, a reload, a replaced
card (also one whose read fails until Retry), the ordinary Widgets card, an update and a switch off. The native module
(Chromium) and the example's own page (WebKit) run once each. Every word asserted inside a frame is the example's own;
the refusals (the server's: no rights, another version, nothing there; the widget's: not a number) are read as a
person reads them. The store and the skill's routes are real; a replaced card's ``card_state`` frame, which the core
sends from inside a task, is put on the page's socket here (built by the core's own ``send_card_state``), and one
card's read is answered 503 once in the browser.
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._card_model_stand import _launch
from tests._real_chat_browser import _evidence_dir, _open_chat
from tests._shell_navigation import close_place
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

pytestmark = [pytest.mark.ui_browser]

SKILL = "card_object"
EXAMPLE = Path(__file__).resolve().parents[1] / "docs/examples" / SKILL
ASTROLABE, TIDE_CLOCK = {"exhibit": 7, "version": 3}, {"exhibit": 9, "version": 1}
NOT_A_NUMBER = "Nothing to open: the exhibit's number or version is not a whole number."
FAR = range(2, 26)  # enough conversation between two groups of cards that one is far from view when the other is read

TOGGLE = """async ([skill, enabled]) => {
    const response = await fetch(`/api/skills/${encodeURIComponent(skill)}/toggle`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled }) });
    return { status: response.status, body: await response.json() };
}"""


def _install(data_dir, edit=lambda source: source) -> None:
    from ouroboros.skill_loader import SkillReviewState, compute_content_hash, save_review_state

    target = data_dir / "skills" / "external" / SKILL
    shutil.copytree(EXAMPLE, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    plugin = target / "plugin.py"
    plugin.write_text(edit(plugin.read_text(encoding="utf-8")), encoding="utf-8")
    save_review_state(data_dir, SKILL, SkillReviewState(
        status="pass", content_hash=compute_content_hash(target, manifest_entry="plugin.py")))


class Museum:
    """The seeded room and the page that reads it."""

    def __init__(self, server, page, tab: str) -> None:
        self.server, self.data_dir, self.page, self.tab, self.sockets = server, server["data_dir"], page, tab, []
        page.route_web_socket("**/ws", self._connect)

    def _connect(self, socket) -> None:
        socket.connect_to_server()
        self.sockets.append(socket)

    def _body(self, wanted) -> dict:
        return {"widget": {"skill": SKILL, "tab_id": self.tab, **({} if wanted is None else {"input": wanted})}}

    def _row(self, minute: int, text: str, **fields) -> None:
        from ouroboros import dialogue_store

        dialogue_store.append(self.data_dir, "chat", {
            "ts": f"2026-10-17T10:{minute:02d}:00+00:00", "direction": "out", "chat_id": 1, "user_id": 0,
            "task_id": "", "text": text, **fields})

    def card(self, minute: int, title: str, wanted) -> str:
        from ouroboros.card_store import write_card

        record = write_card(self.data_dir, chat_id=1, task_id="", title=title, fallback_text=f"{title}, in words",
                            kind="widget", body=self._body(wanted))
        self._row(minute, record["fallback_text"], type="card", card={
            "card_id": record["card_id"], "kind": "widget", "title": title, "revision": 1})
        return record["card_id"]

    def notes(self, minutes) -> None:
        for minute in minutes:
            self._row(minute, f"Note {minute}: a line of an ordinary answer.\n\nAnd its second paragraph.")

    def replace(self, card_id: str, title: str, wanted) -> None:
        from ouroboros.card_store import write_card
        from supervisor.card_delivery import send_card_state

        record = write_card(self.data_dir, chat_id=1, task_id="", title=title, fallback_text=f"{title}, in words",
                            kind="widget", body=self._body(wanted), replace=card_id)
        send_card_state(SimpleNamespace(broadcast=lambda frame: self.sockets[-1].send(json.dumps(frame))), record)

    def open(self) -> None:
        # The skill is live before the chat is read, so its first widget list already names the tab.
        self.page.goto(f"{self.server['url']}/api/health", wait_until="domcontentloaded")
        self.toggle(True)
        _open_chat(self.page, self.server["url"], width=1280, height=1500)

    def toggle(self, enabled: bool) -> None:
        answer = self.page.evaluate(TOGGLE, [SKILL, enabled])
        assert answer["status"] == 200 and answer["body"].get("enabled") is enabled, answer

    def at(self, card_id: str):
        return self.page.locator(f'.chat-card[data-card-id="{card_id}"]')

    def inside(self, card_id: str):
        return self.at(card_id).frame_locator("iframe")

    def go_to(self, card_id: str) -> None:
        from playwright.sync_api import expect

        # A room just opened may still be settling at its last row and take the first scroll back.
        in_view = "card => { const box = card.getBoundingClientRect(); return box.bottom > 0 && box.top < innerHeight; }"
        for _ in range(20):
            self.at(card_id).evaluate("card => card.scrollIntoView({ block: 'center' })")
            self.page.wait_for_timeout(500)
            if self.at(card_id).evaluate(in_view):
                break
        expect(self.at(card_id)).to_be_in_viewport()

    def says(self, card_id: str, words) -> None:
        """What a person reads in the card's frame once it settled."""
        from playwright.sync_api import expect

        expect(self.inside(card_id).locator("body")).to_contain_text(words, timeout=30_000)

    def framed(self, card_id: str, condition: str) -> None:
        """Waits until ``condition`` holds in the document of the card's frame."""
        self.at(card_id).locator("iframe").element_handle().content_frame().wait_for_function(condition, timeout=30_000)

    def whole(self, card_id: str) -> None:
        """The frame has grown to its content, so the card cuts nothing off."""
        self.framed(card_id, "() => document.documentElement.scrollHeight <= window.innerHeight")

    def resting(self, card_id: str) -> None:
        from playwright.sync_api import expect

        expect(self.at(card_id).locator("iframe")).to_have_count(0, timeout=30_000)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_classic_card_keeps_its_own_exhibit_through_its_life(direct_server_with_data, engine, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import expect, sync_playwright

    _install(direct_server_with_data["data_dir"])
    evidence = _evidence_dir(tmp_path)
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1280, "height": 1500})
        try:
            room = Museum(direct_server_with_data, page, "classic")
            astrolabe, clock = room.card(0, "Brass astrolabe", ASTROLABE), room.card(1, "Tide clock", TIDE_CLOCK)
            room.notes(FAR)
            answers = {
                room.card(30, "An old version", {"exhibit": 7, "version": 2}):
                    "Exhibit 7 has changed since this message: it was version 2, now it is version 3.",
                room.card(31, "A removed exhibit", {"exhibit": 4, "version": 1}): "Exhibit 4 is not in the collection",
                room.card(32, "A closed exhibit", {"exhibit": 12, "version": 2}): "you have no access to it",
                room.card(33, "Lists for numbers", {"exhibit": [7], "version": [3]}): NOT_A_NUMBER,
            }
            room.open()

            # Four cards near the view, three frames at most: the fourth waits as its words with Open. A press starts
            # it, one of the others makes room, and each start brings the card's own object again.
            frames = page.locator(".chat-card iframe")
            expect(frames).to_have_count(3, timeout=30_000)
            started = set()
            for _ in answers:
                for card_id in answers:
                    if room.at(card_id).locator("iframe").count():
                        room.says(card_id, answers[card_id])
                        expect(room.inside(card_id).locator("h2")).to_have_count(0)  # the list did not open instead
                        started.add(card_id)
                waiting = next(card_id for card_id in answers if not room.at(card_id).locator("iframe").count())
                room.at(waiting).locator("[data-card-open]").click()
                room.says(waiting, answers[waiting])
                expect(frames).to_have_count(3)
            assert started == set(answers), "each of the four ran and was displaced or displaced another"
            page.screenshot(path=str(evidence / f"card-object-{engine}-refusals.png"), animations="disabled")

            # Two cards of one widget side by side, though the tab itself waits for Start on Widgets.
            room.go_to(astrolabe)
            room.says(astrolabe, "Brass astrolabe, version 3")
            room.says(clock, "Tide clock, version 1")
            room.whole(astrolabe)
            room.whole(clock)
            page.screenshot(path=str(evidence / f"card-object-{engine}-two.png"), animations="disabled")

            # Both together on a phone's width in the light theme; then the desk size and the dark theme again.
            page.set_viewport_size({"width": 390, "height": 844})
            page.evaluate("() => window.ouroTheme.set('light')")
            top = "feed => { feed.scrollTop = 0; }"  # both cards are the room's first rows
            page.locator("#chat-messages").evaluate(top)
            for card_id, words in ((astrolabe, "Brass astrolabe, version 3"), (clock, "Tide clock, version 1")):
                room.says(card_id, words)
                room.framed(card_id, "() => document.documentElement.style.colorScheme === 'light'")
                room.whole(card_id)
            page.locator("#chat-messages").evaluate(top)  # again, now that both frames have their phone height
            for card_id in (astrolabe, clock):
                expect(room.at(card_id)).to_be_in_viewport(ratio=0.95)
            page.screenshot(path=str(evidence / f"card-object-{engine}-two-390-light.png"), animations="disabled")
            page.set_viewport_size({"width": 1280, "height": 1500})
            page.evaluate("() => window.ouroTheme.set('dark')")

            # The list opens by a press; a frame scrolled far away and started again is back at the card's object.
            room.inside(astrolabe).get_by_role("button", name="All exhibits").click()
            room.says(astrolabe, re.compile("All exhibits.*Brass astrolabe.*Tide clock"))
            expect(room.inside(astrolabe).locator("body")).not_to_contain_text("Sealed letter")
            room.inside(astrolabe).get_by_role("button", name="Tide clock").click()
            room.says(astrolabe, "Tide clock, version 1")
            room.go_to(next(iter(answers)))
            room.resting(astrolabe)
            room.go_to(astrolabe)
            room.says(astrolabe, "Brass astrolabe, version 3")

            # Under the window of Widgets the room stands as it was, its cards' frames too; the ordinary card there has no
            # object and shows the list.
            frame = room.at(astrolabe).locator("iframe").element_handle()
            page.click('[data-nav-page="widgets"]')
            board = page.locator(f'[data-widget-key="{SKILL}:classic"]')
            board.get_by_role("button", name="Start").click()
            expect(board.frame_locator("iframe").locator("h2")).to_have_text("All exhibits", timeout=30_000)
            expect(board.frame_locator("iframe").get_by_role("button", name="Tide clock")).to_be_visible()
            board.scroll_into_view_if_needed()
            page.screenshot(path=str(evidence / f"card-object-{engine}-widgets.png"), animations="disabled")
            close_place(page)
            assert frame.evaluate("(node) => node.isConnected"), "the very frame he left"
            room.go_to(astrolabe)
            room.says(astrolabe, "Brass astrolabe, version 3")
            room.says(clock, "Tide clock, version 1")

            page.reload(wait_until="domcontentloaded")
            room.go_to(astrolabe)
            room.says(astrolabe, "Brass astrolabe, version 3")

            # A replaced card opens what its new body names, and a body without an object the list.
            room.says(clock, "Tide clock, version 1")
            room.replace(clock, "Now the astrolabe", ASTROLABE)
            room.says(clock, "Brass astrolabe, version 3")
            room.replace(clock, "The museum", None)
            expect(room.inside(clock).locator("h2")).to_have_text("All exhibits", timeout=30_000)
            room.says(astrolabe, "Brass astrolabe, version 3")

            # A replacement whose read fails: the old frame goes, the words read last stand with Retry, and the press
            # opens the new exhibit.
            page.route(f"**/api/cards/{clock}", lambda route: route.fulfill(
                status=503, json={"error": "The card store is not answering."}), times=1)
            room.replace(clock, "The tide clock again", TIDE_CLOCK)
            retry = room.at(clock).get_by_role("button", name="Retry")
            expect(retry).to_be_visible(timeout=30_000)
            expect(room.at(clock).locator("iframe")).to_have_count(0)
            expect(room.at(clock).locator(".chat-card-fallback:visible")).to_have_text("The museum, in words")
            expect(room.at(clock).locator(".chat-card-status")).to_contain_text("The card could not be loaded.")
            room.go_to(clock)
            page.screenshot(path=str(evidence / f"card-object-{engine}-read-failed.png"), animations="disabled")
            retry.click()
            room.says(clock, "Tide clock, version 1")
            room.whole(clock)
            expect(retry).to_have_count(0)
            expect(room.at(clock).locator(".chat-card-title")).to_have_text("The tide clock again")
            page.screenshot(path=str(evidence / f"card-object-{engine}-retried.png"), animations="disabled")

            # Off, then on again with another version of the exhibit: the old card says what changed.
            room.toggle(False)
            expect(room.at(astrolabe)).to_contain_text("This skill is off.", timeout=30_000)
            room.resting(astrolabe)
            _install(room.data_dir, lambda source: source.replace('"Brass astrolabe", "version": 3', '"Brass astrolabe", "version": 4'))
            room.toggle(True)
            room.says(astrolabe, "Exhibit 7 has changed since this message: it was version 3, now it is version 4.")
            room.inside(astrolabe).get_by_role("button", name="Show it as it is now").click()
            room.says(astrolabe, "Brass astrolabe, version 4")
        finally:
            browser.close()


def test_the_native_module_and_the_own_page_open_it_too(direct_server_with_data, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import expect, sync_playwright

    _install(direct_server_with_data["data_dir"])
    evidence = _evidence_dir(tmp_path)
    with sync_playwright() as pw:
        browser, page = _launch(pw, "chromium", viewport={"width": 1280, "height": 1500})
        try:
            room = Museum(direct_server_with_data, page, "page")
            astrolabe = room.card(0, "Brass astrolabe", ASTROLABE)
            old = room.card(1, "An old version", {"exhibit": 7, "version": 2})
            museum = room.card(2, "The museum", None)
            room.notes(FAR)
            room.tab = "native"
            native = [room.card(30, "Brass astrolabe", ASTROLABE),
                      room.card(31, "A closed exhibit", {"exhibit": 12, "version": 2}), room.card(32, "The museum", None)]
            room.open()
            for card_id, words in zip(native, ("Brass astrolabe, version 3", "you have no access to it", "All exhibits")):
                room.says(card_id, words)
            page.screenshot(path=str(evidence / "card-object-native.png"), animations="disabled")
            room.replace(native[1], "Lists for numbers", {"exhibit": [7], "version": [3]})
            room.says(native[1], NOT_A_NUMBER)
            expect(room.inside(native[1]).locator("h2")).to_have_count(0)  # the list waits for the press
            room.inside(native[1]).get_by_role("button", name="All exhibits").click()
            room.says(native[1], "Tide clock")
        finally:
            browser.close()

        browser, page = _launch(pw, "webkit", viewport={"width": 1280, "height": 1500})
        try:
            room = Museum(direct_server_with_data, page, "page")
            room.open()
            room.go_to(old)
            heading = room.inside(astrolabe).locator("h2")
            expect(heading).to_have_text("Brass astrolabe, version 3", timeout=30_000)
            expect(room.inside(museum).locator("h2")).to_have_text("All exhibits", timeout=30_000)
            room.says(old, "Exhibit 7 has changed since this message: it was version 2, now it is version 3.")
            page.screenshot(path=str(evidence / "card-object-page.png"), animations="disabled")
            room.inside(old).get_by_role("link", name="Show it as it is now").click()
            room.says(old, "Brass astrolabe, version 3")
            for title, wrong in (("Lists for numbers", {"exhibit": [7], "version": [3]}),
                                 ("A broken toString", {"exhibit": {"toString": "7"}})):
                room.replace(old, title, wrong)
                expect(room.at(old).locator(".chat-card-title")).to_have_text(title, timeout=30_000)
                room.says(old, NOT_A_NUMBER)
                expect(room.inside(old).locator("h2")).to_have_count(0)
            room.inside(old).get_by_role("link", name="All exhibits").click()
            expect(room.inside(old).locator("h2")).to_have_text("All exhibits", timeout=30_000)

            # Every page of the skill receives the same object; the one a person went to keeps its own through a reload.
            for link, words in (("Tide clock", "Tide clock, version 1"), ("All exhibits", "All exhibits")):
                room.inside(astrolabe).get_by_role("link", name=link).click()
                expect(heading).to_have_text(words, timeout=30_000)
                room.at(astrolabe).locator("iframe").element_handle().content_frame().evaluate(
                    "() => { document.body.dataset.before = 'the reload'; location.reload(); }")
                expect(room.inside(astrolabe).locator("body:not([data-before]) h2")).to_have_text(words, timeout=30_000)
        finally:
            browser.close()
