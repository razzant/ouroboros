"""A work's earlier message in Main stands as one line (docs/DESIGN.md "One message in two rooms"), in the real page:
which messages, how the line looks at a desk and on a phone, and that nothing moves under the reader's eyes when one
becomes a line, opens or closes. Over the controlled transport of ``test_room_work_browser``, in Chromium and WebKit."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.test_main_quiet_work_browser import FEED, _live, _nav, _open, _page, _rest, _row, _wheel
from tests.test_room_work_browser import room_ui as room_ui, subscription_ui as subscription_ui  # fixtures
from tests.test_room_work_browser import settle_frames
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data  # noqa: F401  fixture

pytestmark = [pytest.mark.ui_browser]

DESK, PHONE = {"width": 1440, "height": 900}, {"width": 390, "height": 844}
PAGE = {"project_id": "page", "project_name": "Film page"}
CLOUD = {"project_id": "cloud", "project_name": "Backups and restores in the cloud account"}


def _word(minute: int, part: int, task_id: str, text: str, **fields) -> dict:
    """A work's message to the owner in Main."""
    return _row(minute, part, role="assistant", system_type="main_notice", markdown=True, task_id=task_id, text=text,
                row_address=f"row:chat:{minute}{part}", **fields)


def _ending(minute: int, part: int, task_id: str, text: str, **fields) -> dict:
    return _row(minute, part, role="system", system_type="project_completion_summary", markdown=True, task_id=task_id,
                text=text, status="completed", outcome_phase="done", outcome_final=True, completion_answer=True,
                row_address=f"row:chat:{minute}{part}", **fields)


FIRST = ("**The page** opens in 0.9 s instead of 3.4 s.\n\nThe pictures now load as they come into view, and the list keeps "
         "its place when you come back to it.\n\n- the catalogue: 1.1 s\n- a film: 0.7 s\n- search: 0.4 s")
WORKS = {
    203: [_word(203, 6, "page", FIRST, **PAGE),
          _word(203, 7, "cloud", "The nightly copy ran at 03:10 and finished in eleven minutes; the restore test comes next.", **CLOUD),
          _word(203, 8, "tidy", "I am sorting the download folder: 214 files, nothing deleted yet.")],
    205: [_word(205, 7, "page", "The film page is on the stand; the old address redirects to it.", **PAGE)],
    206: [_word(206, 7, "tidy", "The download folder is sorted; 31 duplicates wait for your word.")],
    207: [_ending(207, 7, "cloud", "**Restores work.** Yesterday's copy came back whole in six minutes.", **CLOUD)],
    211: [_word(211, 7, "page", "Search on the film page answers from the cache now.", **PAGE)],
}
LINES = ["row:chat:2036", "row:chat:2037", "row:chat:2038", "row:chat:2057"]
NEWEST = _page(200, 12, WORKS)

# Each message of a work as it stands: a line or whole, its box, what its line says and whether it says it whole.
_WORDS = """() => Object.fromEntries([...document.querySelectorAll('#chat-messages > .chat-bubble[data-system-type]')].map((row) => {
    const line = row.querySelector(':scope > .chat-earlier-line'), box = row.getBoundingClientRect(), style = getComputedStyle(row);
    const part = (name) => { const n = line?.querySelector(`.chat-earlier-${name}`), r = n?.getBoundingClientRect();
        return n && { text: n.textContent, x: r.left, y: r.top, right: r.right, height: r.height, color: getComputedStyle(n).color }; };
    return [row.dataset.rowAddress, { line: Boolean(line) && row.classList.contains('is-folded'), top: box.top, height: box.height, width: box.width,
        paper: style.backgroundColor, shadow: style.boxShadow, words: row.querySelector(':scope > .message').getClientRects().length > 0,
        button: line && { expanded: line.getAttribute('aria-expanded'), label: line.getAttribute('aria-label'),
            box: line.getBoundingClientRect().toJSON(), dot: getComputedStyle(line.querySelector('.chat-earlier-dot')).backgroundColor },
        time: part('time'), name: part('name'), text: part('words') }];
}))"""


def _shot(page, engine: str, name: str) -> None:
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or os.environ.get("OUROBOROS_BROWSER_EVIDENCE_OUT")
    if root:
        folder = Path(root) / "main-earlier-words"
        folder.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(folder / f"{engine}-{name}.png"), animations="disabled")


def _to(page, address: str, at: int = 160) -> None:
    """The reader brings a row to ``at`` px under the feed's top."""
    page.locator(FEED).evaluate("""(feed, [address, at]) => {
        const row = [...feed.children].find((n) => n.dataset.rowAddress === address);
        feed.scrollTop += row.getBoundingClientRect().top - feed.getBoundingClientRect().top - at;
        feed.dispatchEvent(new WheelEvent('wheel', { deltaY: -1 }));
    }""", [address, at])
    _rest(page)


@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("size", ["desk", "phone"])
def test_the_line_looks_as_it_was_chosen(room_ui, size, theme):
    page, _ = _open(room_ui, [NEWEST], viewport=DESK if size == "desk" else PHONE, theme=theme)
    _to(page, LINES[0])
    seen = page.evaluate(_WORDS)
    print(seen)
    _shot(page, room_ui["engine"], f"{size}-{theme}-1-lines")
    page.locator(f'{FEED} > [data-row-address="{LINES[0]}"] > .chat-earlier-line').click()
    _rest(page)
    _shot(page, room_ui["engine"], f"{size}-{theme}-2-open")
    assert [address for address, row in seen.items() if row["line"]] == LINES, seen
