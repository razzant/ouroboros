"""Storage -> Folders -> Archives: the archiver's successive states on one open page, in a real browser.

One visual pass over the production Storage page (the app files are the ones this tree serves):
the Archives row must say what the evidence packer is doing now, and it must not lose its
neighbour, the compression job that serves the same place.

Successive states of one open document:
  1. the packer is seen running, and its previous run ended with an error;
  2. that pass ends with work left to continue: the page learns it by reading again, untouched;
  3. the pass finishes, and the work it left owed still waits: the page learns it when the owner
     comes back to the tab, as any of its facts;
  4. a later pass was running when the server could not tell any more: neither running nor done.
  5. the rebuild waits on disk space, the receipt on a lock, or both waits overlap.

The Storage endpoints are answered with a synthetic summary (a finished count, one place,
the removers of that place).  The page, its controller and the shared dialog are the production
ones; only the summary is synthetic.  The document is opened once and never reloaded: the row
the owner opened stays open through every state.  The page measures and frees nothing: no POST.

Run in Chromium and WebKit at the same window size:

    python -m pytest tests/test_storage_archives_states_browser.py -q -m ui_browser

The frames are written by the harness into its evidence directory, one per state:
``storage-archives-<state>.png``.
"""
from __future__ import annotations

import json
import re
from urllib.parse import urlparse

import pytest

from tests.test_emoji_free_browser import _browser, _open, _server

direct_server_with_data = _server
pytestmark = [pytest.mark.ui_browser]

STORAGE_API = re.compile(r"/api/storage(/|\?|$)")
VOLUME = {"free_bytes": 170_000_000_000, "total_bytes": 4_000_000_000_000, "observed_at": "2026-11-29T10:00:00Z"}
COUNT = {"started_at": "2026-11-29T09:00:00Z", "finished_at": "2026-11-29T09:00:02Z", "bytes": 12_000_000_000,
         "files": 41, "unreadable": 0,
         "places": [{"id": "archives", "group": "work", "bytes": 12_000_000_000, "files": 41}]}
FREE = {"state": "idle", "plan": None, "started_at": None, "finished_at": None, "done": 0, "total": 0,
        "groups": [], "pool": None, "run": None, "error": None}
AT, SEEN = "2026-11-29T09:00:03Z", "2026-11-29T10:21:00Z"

COMPRESSED = {"compressed": 1204, "saved_bytes": 2_100_000_000}
STATES = {
    "running": [
        {"id": "evidence_packing", "state": "running", "at": AT, "observed_at": SEEN, "waiting": 2,
         "last_error": {"class": "OSError", "at": AT}},
        {"id": "record_compression", "state": "done", "at": AT, **COMPRESSED},
    ],
    "continuing": [
        {"id": "evidence_packing", "state": "pending", "at": AT, "waiting": 2},
        {"id": "record_compression", "state": "pending", "at": AT, **COMPRESSED},
    ],
    "finished": [
        {"id": "evidence_packing", "state": "done", "at": AT, "waiting": 2},
        {"id": "record_compression", "state": "done", "at": AT, **COMPRESSED},
    ],
    "unconfirmed": [
        {"id": "evidence_packing", "state": "unconfirmed", "at": AT, "observed_at": SEEN, "waiting": 2},
        {"id": "record_compression", "state": "done", "at": AT, **COMPRESSED},
    ],
}


for _state in ("space", "lock", "space_and_lock"):
    STATES[_state] = [{**STATES["continuing"][0], "index_retry": _state}, STATES["continuing"][1]]


class Stub:
    """The Storage endpoint: answers the state it is set to; anything but a read is recorded."""

    def __init__(self, state):
        self.state, self.reads, self.writes = state, 0, []

    def answer(self, route):
        url = urlparse(route.request.url)
        if route.request.method != "GET":
            self.writes.append(route.request.url)
            route.abort()
            return
        if url.path.endswith("/api/storage"):
            self.reads += 1
            body = {"count": COUNT, "counting": None, "error": None, "volume": VOLUME, "retention_days": 7,
                    "free": FREE, "removers": {"archives": STATES[self.state]}}
            route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
            return
        route.continue_()


def drive(page, url, evidence, errors):
    from playwright.sync_api import expect

    page.set_viewport_size({"width": 1050, "height": 679})
    stub = Stub("running")
    page.route(STORAGE_API, stub.answer)
    _open(page, url)
    page.locator('[data-nav-page="dashboard"]').click()
    page.wait_for_selector("#page-dashboard")
    page.locator('[data-dashboard-tab="storage"]').click()
    expect(page.locator("#page-storage")).to_be_visible(timeout=10_000)
    row = page.locator('[data-storage-place="archives"]')
    expect(row).to_be_visible(timeout=10_000)
    row.locator("summary").first.click()
    page.evaluate("window.__sameDocument = true")

    line = row.locator(".storage-place-remover")

    def seen(state, phrase):
        expect(line).to_be_visible(timeout=15_000)
        expect(line).to_contain_text(phrase, timeout=15_000)
        expect(line).to_contain_text("Compression")  # the neighbour in the same place is not lost by any state
        expect(row.locator("details").first).to_have_attribute("open", "")  # the owner's open row stays open
        line.scroll_into_view_if_needed()
        expect(line).to_be_in_viewport()
        page.screenshot(path=str(evidence / f"storage-archives-{state}.png"))

    # The old error does not speak over the pass that runs now; when it was seen running does.
    seen("running", "Evidence packing: running, seen")
    assert "OSError" not in row.inner_text()
    stub.state = "continuing"  # the page reads again by itself while its line says running
    seen("continuing", "Evidence packing: waiting to continue, 2 left")
    assert "running" not in row.inner_text()
    stub.state = "finished"  # nothing runs: the page rests until the owner comes back to it
    page.locator('[data-dashboard-tab="logs"]').click()
    page.locator('[data-dashboard-tab="storage"]').click()
    seen("finished", "Evidence packing: pass finished, 2 still pending")
    stub.state = "unconfirmed"
    page.locator('[data-dashboard-tab="logs"]').click()
    page.locator('[data-dashboard-tab="storage"]').click()
    seen("unconfirmed", "Evidence packing: could not tell if it is running, looked")
    for state, phrase in (("space", "disk space"), ("lock", "the archive index"),
                          ("space_and_lock", "disk space and the archive index")):
        stub.state = state
        page.locator('[data-dashboard-tab="logs"]').click()
        page.locator('[data-dashboard-tab="storage"]').click()
        seen(state, f"Evidence packing: waiting for {phrase}, 2 left")
    assert page.evaluate("window.__sameDocument === true"), "the document was opened again"
    assert stub.reads >= 7 and stub.writes == []
    assert not errors, errors


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_archives_shows_the_archiver_states_and_its_neighbour(direct_server_with_data, request, engine):
    server = direct_server_with_data
    with _browser(server, request, engine) as (page, evidence, errors):
        drive(page, server["url"], evidence, errors)
