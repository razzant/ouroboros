"""The sidebar's Projects list beyond its recent feed (web/modules/projects_nav.js) through the actual SPA, the real
gateway and registry (the `pins_ui` fixture): reads that land in either order, a list ordered by the newest message
whose browse keeps sorting and the place being read, the rooms' real unread beyond the feed, and a reference that
reads its room."""
import json
import re
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import pytest

from ouroboros import dialogue_store, projects_registry as registry, room_messages
from tests.test_project_pin_browser import (
    LONG, choose, click_reference, coarse, expect, menu, no_read_acknowledged, open_drawer, order,
    reads_of, refresh, row, seed_archive, settle, shown_ids, until,
)
from tests._dialogue import advance_room_revision
from tests._project_list_requests import is_full, is_page
from tests._shared import producer_evidence_dir
from tests._subscription_browser_shared import PREVIEW_SCOPE
pytest_plugins = ("tests.test_project_pin_browser", "tests.test_subscription_setup_browser")

pytestmark = pytest.mark.ui_browser


LATER = lambda minute: (datetime(2099, 6, 1, tzinfo=timezone.utc) + timedelta(minutes=minute)).isoformat()  # noqa: E731
SPREAD = lambda minute: (datetime(2099, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=minute)).isoformat()  # noqa: E731


def date_history(root):
    """The history pass the first maintenance look after an update runs (``room_messages``)."""
    dialogue_store.ensure(root)
    room_messages.run(root, lambda: False)


def room_of(root, pid):
    return registry.get_project(root, pid)["chat_id"]


def say(root, chat, text, *, ts, **fields):
    """A message in a room through the one writer seam (``dialogue_store.append``)."""
    dialogue_store.append(root, "chat", {"ts": ts, "chat_id": chat, "direction": "out", "role": "assistant",
                                         "text": text, **fields})


def spread(root, count=498):
    """``seed_archive``'s rooms each with a message, a minute apart in their order, after every room's creation."""
    date_history(root)
    for index in range(count):
        say(root, 40000 + index, f"Message {index}", ts=SPREAD(index))


def is_state(request):
    return urlparse(request.url).path == '/api/state'


def expect_full(ui):
    """Allow one full GET for this action. pins_ui counts every attempt, including failures."""
    control = ui["control"]
    assert control["full_reads"] == control["expected_full"]
    control["expected_full"] += 1
    wait = ui["page"].expect_request if control["hold_lists"] else ui["page"].expect_response
    return wait(is_full)


@contextmanager
def expect_whole_browse(ui):
    """Show all and returns to it read the whole list once. Parked rows can reappear before the answer."""
    page, pages = ui["page"], ui["control"]["page_reads"]
    before = len(pages)
    with expect_full(ui) as read:
        yield
    assert read.value.status == 200 and read.value.json()["complete"] is True
    expect()(page.locator('#nav-projects-list > :is(.nav-projects-more, .nav-projects-note)')).to_have_count(0)
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(499)
    assert len(pages) == before, "a full browse also requested a page"


def show_all(ui, *, initial=51):
    page = ui["page"]
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(initial)
    with page.expect_response(is_page) as search:
        page.locator('.nav-find-input').fill("no such name")
    assert len(search.value.request.post_data_json["keep"]) == 51
    command = page.locator('.nav-projects-more', has_text="Show all projects")
    expect()(command).to_be_visible()
    with expect_whole_browse(ui):
        command.click()


def show_more(page):
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    page.locator('.nav-projects-more', has_text="Show 50 more").click()
    expect()(page.locator('.nav-project-item')).to_have_count(101)


def is_cursors(response):
    return urlparse(response.url).path == '/api/ui/preferences' and response.request.method == 'GET'


def changed(control, pid):
    """Force a state read and refresh an open find or browse through the page's socket."""
    control["sockets"][-1].send(json.dumps({"type": "projects_changed", "project_id": pid}))


def reopen(page, control):
    """The page's socket closes and ws.js opens another a second later, as across a network change."""
    opened = len(control["sockets"])
    control["sockets"][-1].close()
    until(page, lambda: page.clock.run_for(500) or len(control["sockets"]) > opened, rounds=60)


def test_reads_meet_in_either_order_by_request_time_and_a_deleted_room_stays_gone(pins_ui):
    """Reads are ordered by their requests, whichever answer lands first. A state read requested before a rename and a
    deletion lands after the search that saw them. A search requested before another rename lands after the state
    read that saw it: the feed's name stands, while the search still speaks for a room only it renamed."""
    ui, page, root, control = pins_ui, pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    refresh(page)
    find = page.locator('#primary-sidebar .nav-find-input')
    status = page.locator('.nav-find-status')
    find.fill("project")
    expect()(status).to_have_text("2 projects found")  # both rows are known before one leaves and one is renamed
    control["unread"].add("newer")
    control["hold"] = True
    with page.expect_request(is_state):
        read_state(ui, page)  # requested now, answered only after the changes below
    until(page, lambda: bool(control["held"]))
    ui["client"].post('/api/projects/newer/update', json={"name": "Renamed freshly"}).raise_for_status()
    registry.begin_project_deletion(root, "older")
    registry.complete_project_deletion(root, "older")
    with page.expect_response(is_page):
        changed(control, "newer")
    expect()(status).to_have_text('No project names contain “project”.')
    stale_route, stale_body = control["held"].pop(0)
    with page.expect_request(is_state):  # the forced read queued behind it starts once it settles, and is held
        stale_route.fulfill(content_type="application/json", body=stale_body)
    expect()(page.locator('#nav-projects-count')).to_have_count(0)  # Projects has no aggregate unread total
    expect()(row(page, "newer")).to_have_count(0)  # the renamed room is outside this find, so its row is not painted
    expect()(row(page, "older")).to_have_count(0)
    find.fill("Renamed freshly")
    expect()(row(page, "newer").locator('.nav-row-label')).to_have_text("Renamed freshly")
    expect()(status).to_have_text("1 project found")
    find.fill("Old project")
    expect()(status).to_have_text('No project names contain “Old project”.')
    expect()(row(page, "older")).to_have_count(0)
    # The other order: the next search starts before a rename and lands after the newer state read.
    follow_route, follow_body = control["held"].pop(0)
    control["hold"] = False
    with page.expect_response(lambda response: is_state(response.request)):
        follow_route.fulfill(content_type="application/json", body=follow_body)
    find.fill("renamed")
    expect()(status).to_have_text("1 project found")
    expect()(row(page, "newer").locator('.nav-row-label')).to_have_text("Renamed freshly")
    ui["client"].post('/api/projects/archive-200/update', json={"name": "Archive renamed for the list"}).raise_for_status()
    control["hold_lists"] = True
    with page.expect_request(is_page):
        changed(control, "archive-200")
    until(page, lambda: len(control["held_lists"]) == 1)
    ui["client"].post('/api/projects/newer/update', json={"name": "Renamed again"}).raise_for_status()
    with page.expect_response(is_state):
        read_state(ui, page)
    expect()(row(page, "newer").locator('.nav-row-label')).to_have_text("Renamed again")
    list_route, list_body = control["held_lists"].pop()
    control["hold_lists"] = False
    list_route.fulfill(content_type="application/json", body=list_body)
    expect()(row(page, "archive-200").locator('.nav-row-label')).to_have_text("Archive renamed for the list")  # applied
    expect()(row(page, "newer").locator('.nav-row-label')).to_have_text("Renamed again")
    find.fill("")
    expect()(row(page, "newer")).to_have_count(1)
    expect()(row(page, "older")).to_have_count(0)


def test_reads_in_one_millisecond_keep_their_request_order(pins_ui):
    """With Date.now() standing still, the reads and a confirmed pin are told apart by their request order alone: a
    state read after a list read speaks for the names it carries, that older list cannot take them back, and an
    older list cannot undo a confirmed pin."""
    ui, page, root, control = pins_ui, pins_ui["page"], pins_ui["root"], pins_ui["control"]
    label = lambda pid: row(page, pid).locator('.nav-row-label')  # noqa: E731
    seed_archive(root)
    registry.update_project(root, "archive-000", name="Name for the pin")
    refresh(page)
    page.locator('.nav-find-input').fill("name")
    expect()(label("archive-000")).to_have_text("Name for the pin")
    page.clock.set_fixed_time(page.evaluate("Date.now()"))  # every read from here starts in the same millisecond
    ui["client"].post('/api/projects/newer/update', json={"name": "Name one"}).raise_for_status()
    with page.expect_response(is_page):
        changed(control, "newer")
    expect()(label("newer")).to_have_text("Name one")
    # A list read waits; a state read requested after it carries a newer name; the list then lands, older.
    control["hold_lists"] = True
    ui["client"].post('/api/projects/archive-300/update', json={"name": "Archive renamed for the list"}).raise_for_status()
    with page.expect_request(is_page):
        changed(control, "archive-300")
    until(page, lambda: len(control["held_lists"]) == 1)
    ui["client"].post('/api/projects/newer/update', json={"name": "Name two"}).raise_for_status()
    with page.expect_response(is_state):
        read_state(ui, page)
    expect()(label("newer")).to_have_text("Name two")
    list_route, list_body = control["held_lists"].pop()
    list_route.fulfill(content_type="application/json", body=list_body)
    expect()(label("archive-300")).to_have_text("Archive renamed for the list")  # that list is applied
    expect()(label("newer")).to_have_text("Name two")
    # A list read requested before a confirmed pin lands after it: the pin stands.
    ui["client"].post('/api/projects/archive-301/update', json={"name": "Archive renamed before the pin"}).raise_for_status()
    with page.expect_request(is_page):
        changed(control, "archive-301")
    until(page, lambda: len(control["held_lists"]) == 1)
    # Pin by the row's own menu, opened and pressed from the keyboard.
    target = row(page, "archive-000").locator('.nav-project-row')
    target.focus()
    target.press("Shift+F10")
    pin = page.locator('body > .project-row-menu:not([data-leaving]) [data-prm="pin"]')
    expect()(pin).to_have_text("Pin")
    pin.press("Enter")
    expect()(row(page, "archive-000")).to_have_attribute("data-pinned", "")
    list_route, list_body = control["held_lists"].pop()
    control["hold_lists"] = False
    list_route.fulfill(content_type="application/json", body=list_body)
    expect()(label("archive-301")).to_have_text("Archive renamed before the pin")  # that list is applied
    expect()(row(page, "archive-000")).to_have_attribute("data-pinned", "")
    ui["client"].post('/api/projects/newer/update', json={"name": "Name three"}).raise_for_status()
    with page.expect_response(is_page):
        changed(control, "newer")
    expect()(label("newer")).to_have_text("Name three")


def test_browse_keeps_the_row_in_view_when_rooms_above_it_come_or_go_and_says_a_failed_read(pins_ui):
    page, root, control = pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    refresh(page)
    show_all(pins_ui)
    items = page.locator('#nav-projects-list > .nav-project-item')
    page.locator('#nav-projects-list').evaluate("list => { list.scrollTop = list.scrollHeight / 2; }")
    first_visible = """() => {
        const list = document.getElementById('nav-projects-list'), top = list.getBoundingClientRect().top;
        const item = [...list.children].find((el) => el.dataset.navProjectId && el.getBoundingClientRect().bottom > top);
        return [item.dataset.navProjectId, item.getBoundingClientRect().top];
    }"""
    pid, y = page.evaluate(first_visible)
    # A room above the view is deleted; a new room arrives with the next state read and joins after the leading pin.
    above = shown_ids(page)[5]
    registry.begin_project_deletion(root, above)
    registry.complete_project_deletion(root, above)
    with expect_full(pins_ui):
        changed(control, above)
    expect()(row(page, above)).to_have_count(0)
    registry.create_project(root, "brand-new-room", name="Brand new room", origin="owner_ui")
    read_state(pins_ui, page)
    expect()(row(page, "brand-new-room")).to_have_count(1)
    assert shown_ids(page).index("brand-new-room") == 1
    current, top = page.evaluate(first_visible)
    assert current == pid and top == pytest.approx(y, abs=1)
    # A failed read again keeps the rows and says so, with the time of the list shown and a way to try again.
    control["fail_list"] = True
    with expect_full(pins_ui):
        changed(control, "newer")
    note = page.locator('#nav-projects-list > .nav-projects-note')
    expect()(note).to_contain_text("Could not read all projects again: Synthetic list outage. Older rows are as read at")
    expect()(items).to_have_count(499)
    control["fail_list"] = False
    with expect_full(pins_ui):
        page.locator('#nav-projects-list > .nav-projects-more', has_text="Try again").click()
    expect()(note).to_have_count(0)
    expect()(items).to_have_count(499)


def test_slow_find_fails_explicitly_and_retry_keeps_the_feed(pins_ui):
    page, root, control = pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    control["hold_lists"] = True
    with page.expect_request(is_page):
        page.locator('.nav-find-input').fill("archive 000")
    until(page, lambda: len(control["held_lists"]) == 1)
    assert control["page_reads"][0]["query"] == "archive 000"
    control["sockets"][-1].send(json.dumps({"type": "heartbeat"}))
    page.clock.fast_forward(30_001)
    note = page.locator('#nav-projects-list > .nav-projects-note')
    expect()(note).to_contain_text("Project list did not arrive within 30 seconds")
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(0)
    control["hold_lists"] = False
    with page.expect_response(is_page):
        page.locator('#nav-projects-list > .nav-projects-more', has_text="Try again").click()
    expect()(row(page, "archive-000")).to_be_visible()
    page.locator('.nav-find-input').fill("")
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(51)


def test_unknown_listable_count_uses_reserved_room_fallback(pins_ui):
    page, root, control = pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    control["null_project_count"] = True
    refresh(page)
    expect()(page.locator('#nav-projects-list > .nav-projects-more')).to_have_text("Show more")


@pytest.mark.parametrize("status,mode", [(404, "find"), (405, "browse")])
def test_an_older_core_without_the_page_route_still_reaches_older_rooms(pins_ui, status, mode):
    page = pins_ui["page"]
    seed_archive(pins_ui["root"])
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    # Only this route is absent. The full GET still goes through the gateway.
    reason = "Not Found" if status == 404 else "Method Not Allowed"
    page.route("**/api/projects/page", lambda route: route.fulfill(status=status, body=reason))
    with expect_full(pins_ui), page.expect_response(is_page) as missing:
        if mode == "find":
            page.locator('.nav-find-input').fill("archive 000")
        else:
            page.locator('.nav-projects-more', has_text="Show 50 more").click()
    assert missing.value.status == status and missing.value.request.method == "POST"
    assert missing.value.request.post_data_json["mode"] == mode
    if mode == "find":
        expect()(row(page, "archive-000")).to_be_visible()
        assert shown_ids(page) == ["archive-000"]
    else:
        expect()(page.locator('.nav-project-item')).to_have_count(101)
        assert "archive-400" in shown_ids(page)
    assert no_read_acknowledged(pins_ui)


def test_open_room_closes_when_registry_deletes_it_on_projects_changed(pins_ui):
    page, root, control = pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    refresh(page)
    row(page, "newer").locator('.nav-project-row').click()
    expect()(page.locator('#project-panel-title')).to_have_text("Recent project")
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    registry.begin_project_deletion(root, "newer")
    registry.complete_project_deletion(root, "newer")
    control["sockets"][-1].send(json.dumps({"type": "projects_changed", "project_id": "newer"}))
    expect()(page.locator('#project-panel')).to_be_hidden()
    assert reads_of(reads, "/api/projects", id="newer")


def test_show_more_reaches_every_room_once_read_and_keeps_its_rows(pins_ui, tmp_path):
    ui, page, root, control = pins_ui, pins_ui["page"], pins_ui["root"], pins_ui["control"]
    evidence = producer_evidence_dir(tmp_path, "project-find", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    eligible = seed_archive(root)
    assert len(eligible) == 499
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)  # the pin and the 50 most recent others
    pages = control["page_reads"]
    assert not pages
    more = page.locator('#nav-projects-list > .nav-projects-more')
    expect()(more).to_have_text("Show 50 more")
    page.locator('#primary-sidebar').screenshot(path=str(evidence / f"resting-{ui['tag']}.png"), animations="disabled")
    ordered = ["archive-100"] + [pid for pid in eligible if pid != "archive-100"]
    shown, cursor = 51, None
    while shown < len(eligible):
        before = len(pages)
        expect()(more).to_have_text(f"Show {min(50, len(eligible) - shown)} more")
        with page.expect_response(is_page) as response:
            more.click()
        shown = min(shown + 50, len(eligible))
        expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(shown)
        assert shown_ids(page) == ordered[:shown]
        assert len(pages) == before + 1
        request, answer = pages[-1], response.value.json()
        assert request["mode"] == "browse" and request["after"] == cursor
        assert answer["complete"] and answer["total"] == len(eligible)
        cursor = answer["next_key"]
        assert bool(cursor) == (shown < len(eligible))
        assert answer["remaining"] == len(eligible) - shown
    expect()(more).to_have_count(0)
    ids = shown_ids(page)
    assert sorted(ids) == sorted(eligible) and len(set(ids)) == len(ids)  # every id, once, the oldest included
    assert "archive-000" in ids and "archive-004" not in ids  # a tombstone is never listed
    assert row(page, "archive-003").locator('.nav-project-row').is_disabled()  # deleting: shown, not openable
    # State polls go on; the list is not read again on a timer, and nothing is read or acknowledged by browsing.
    asked = len(pages)
    for _ in range(2):
        with page.expect_response(is_state):
            read_state(ui, page)
    assert len(pages) == asked and not control["writes"]
    assert not reads_of(reads, "/api/chat/history", chat_id="40200") and no_read_acknowledged(ui)
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(499)  # a snapshot keeps the browse
    # A registry change announced on the socket re-reads the list; a row takes its new name in its own node.
    page.evaluate("window.savedRow = document.querySelector('[data-nav-project-id=archive-200]')")
    client = ui["client"]
    assert client.post("/api/projects/archive-200/update", json={"name": "Archive 200 · renamed elsewhere"}).status_code == 200
    control["sockets"][-1].send(json.dumps({"type": "projects_changed", "project_id": "archive-200", "chat_id": 40200}))
    expect()(row(page, "archive-200").locator('.nav-row-label')).to_have_text("Archive 200 · renamed elsewhere")
    assert page.evaluate("savedRow.isConnected && savedRow === document.querySelector('[data-nav-project-id=archive-200]')")
    assert len(pages) == asked + 1 and 40200 in pages[-1]["keep"]
    # The browse keeps its scroll through a snapshot that repaints the rows (a feed row turns unread).
    page.locator('#nav-projects-list').evaluate("list => { list.scrollTop = 2400; }")
    before = page.locator('#nav-projects-list').evaluate("list => list.scrollTop")
    control["unread"].add("older")
    read_state(ui, page)
    expect()(row(page, "older").locator('.nav-project-row')).to_have_attribute("data-unread", "")
    assert abs(page.locator('#nav-projects-list').evaluate("list => list.scrollTop") - before) <= 1
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(499)
    page.locator('#primary-sidebar').screenshot(path=str(evidence / f"browse-{ui['tag']}.png"), animations="disabled")
    # The approved list stays browsable; there is no collapse step to discard the snapshot.
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(499)


def test_escape_rechecks_the_browse_and_show_more_adds_fifty_past_the_overlap(pins_ui):
    page, root = pins_ui["page"], pins_ui["root"]
    seed_archive(root)
    refresh(page)
    show_more(page)
    before = shown_ids(page)
    rows = registry.projects_summary(root, limit=100, include_pinned=True, by_message=True)
    assert [p["id"] for p in rows] == before
    chats = [p["chat_id"] for p in rows]
    row(page, "archive-430").evaluate("el => el.scrollIntoView({block: 'start'})")
    first, y = page.evaluate(FIRST_IN_VIEW)
    find = page.locator('.nav-find-input')
    with page.expect_response(is_page) as search:
        find.fill("archive 000")
    expect()(row(page, "archive-000")).to_be_visible()
    assert shown_ids(page) == ["archive-000"]
    # Only the feed travels with a new search. Escape rechecks the entire parked browse.
    assert sorted(search.value.request.post_data_json["keep"]) == sorted(chats[:51])
    with page.expect_response(is_page) as resumed:
        find.press("Escape")
    fresh = resumed.value.request.post_data_json
    assert (fresh["mode"], fresh["after"], fresh["limit"]) == ("browse", None, 50)
    assert sorted(fresh["keep"]) == sorted(chats)
    more = page.locator('.nav-projects-more', has_text="Show 50 more")
    expect()(more).to_be_visible()
    assert shown_ids(page) == before
    expect()(find).to_be_focused()
    assert page.evaluate(FIRST_IN_VIEW) == [first, pytest.approx(y, abs=1)]
    with page.expect_response(is_page) as following:
        more.click()
    step = following.value.request.post_data_json
    assert step["after"] and step["after"] == resumed.value.json()["next_key"]
    assert step["limit"] == 100 and "keep" not in step  # skip the fifty already shown in this slice
    expect()(page.locator('.nav-project-item')).to_have_count(151)
    assert shown_ids(page) == before + [f"archive-{i:03}" for i in range(399, 349, -1)]
    assert [p["mode"] for p in pins_ui["control"]["page_reads"]] == ["browse", "find", "browse", "browse"]


def test_find_matches_every_name_in_any_case_or_accent_and_never_claims_a_room_is_missing(pins_ui, tmp_path):
    ui, page, root, control = pins_ui, pins_ui["page"], pins_ui["root"], pins_ui["control"]
    evidence = producer_evidence_dir(tmp_path, "project-find", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    seed_archive(root)
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    find = page.locator('#primary-sidebar .nav-find-input')
    note = page.locator('#nav-projects-list > .nav-projects-note')
    # The first page checks saved addresses in this profile, even outside the search and the feed.
    previews = page.evaluate("""async () => {
        const { documentScope, PREVIEW_KEY, PREVIEW_RECORD, previewEntryKey } = await import('/static/modules/chat_preview.js');
        localStorage.setItem(PREVIEW_KEY, PREVIEW_RECORD);
        const here = documentScope(document), other = 'fedcba9876543210';
        return [[here, '200'], [here, '004'], [other, '004'], [other, '201']].map(([scope, id]) => {
            const key = previewEntryKey(scope, [40000 + Number(id), 'archive-' + id]);
            localStorage.setItem(key, JSON.stringify({read: 1, ...JSON.parse(PREVIEW_RECORD), rows: []}));
            return key;
        });
    }""")
    present = "keys => keys.map(key => localStorage.getItem(key) !== null)"
    # An unreadable list is said as such: never "no match", with a way to try again.
    control["fail_list"] = True
    find.fill("archive 000")
    expect()(note).to_contain_text("Could not search all projects")
    expect()(page.locator('#nav-projects-list > .nav-projects-more', has_text="Try again")).to_be_visible()
    assert "No project names contain" not in page.locator('#nav-projects-list').inner_text()
    assert page.evaluate(present, previews) == [True, True, True, True]
    control["fail_list"] = False
    with page.expect_response(is_page) as retried:
        page.locator('#nav-projects-list > .nav-projects-more', has_text="Try again").click()
    request = retried.value.request.post_data_json
    assert request["query"] == "archive 000" and {40200, 40004} <= set(request["keep"]) and 40201 not in request["keep"]
    assert retried.value.json()["complete"] is True
    # The oldest room, beyond the feed and the plain list's 200, by a fragment of its name.
    shown = page.locator('#nav-projects-list > .nav-project-item')
    expect()(shown).to_have_count(1)
    expect()(row(page, "archive-000")).to_be_visible()
    assert page.evaluate(present, previews) == [True, False, True, True]
    # Any case or accent, the words in any order; closed rooms are found, deleting ones are shown and not openable.
    for query, expected in (("café плановые", "archive-001"), ("РАБОТЫ unicode cafe", "archive-001"),
                            ("ARCHIVE 010", "archive-010"), ("archive 003", "archive-003")):
        with page.expect_response(is_page):
            find.fill(query)
        expect()(page.locator('.nav-find-status')).to_have_text("1 project found")
        expect()(shown).to_have_count(1)
        expect()(row(page, expected)).to_be_visible()
    assert row(page, "archive-003").locator('.nav-project-row').is_disabled()
    page.locator('#primary-sidebar').screenshot(path=str(evidence / f"found-{ui['tag']}.png"), animations="disabled")
    # Widening directly from 003: a provisional match cannot displace one of the first fifty.
    with page.expect_response(is_page) as first:
        find.fill("archive")
    expect()(page.locator('#nav-projects-list > .nav-projects-more')).to_have_text("Show 50 more")
    expect()(shown).to_have_count(51)
    first_ids = shown_ids(page)
    assert first_ids == ["archive-100"] + [f"archive-{i:03}" for i in range(497, 447, -1)]
    first_page = first.value.json()
    key = first_page["next_key"]
    assert key and first_page["profile_scope"] == PREVIEW_SCOPE and first_page["total"] == 496
    assert first.value.request.post_data_json["mode"] == "find"
    expect()(page.locator('.nav-find-status')).to_have_text(f"{first_page['total']} projects found")
    # A snapshot while finding keeps the query, the results and the caret where the owner left them.
    find.focus()
    find.evaluate("input => input.setSelectionRange(2, 2)")
    control["unread"].add("newer")
    read_state(ui, page)
    expect()(page.locator('#nav-projects-count')).to_have_count(0)  # a hidden room has no Projects total to speak for it
    expect()(row(page, "newer")).to_have_count(0)  # its mark appears only when this find matches the room
    assert find.evaluate("input => [document.activeElement === input, input.value, input.selectionStart]") == [True, "archive", 2]
    expect()(shown).to_have_count(51)
    with page.expect_response(is_page) as more:
        page.locator('.nav-projects-more', has_text="Show 50 more").click()
    request = more.value.request.post_data_json
    assert (request["mode"], request["query"], request["after"]) == ("find", "archive", key)
    expect()(shown).to_have_count(101)
    ids = shown_ids(page)
    assert ids[:51] == first_ids and len(set(ids)) == 101
    assert ids[51:] == [f"archive-{i:03}" for i in range(447, 397, -1)]
    # A late page of these matches cannot replace the answer to the next query.
    control["hold_lists"] = True
    page.locator('.nav-projects-more', has_text="Show 50 more").click()
    until(page, lambda: len(control["held_lists"]) == 1)
    route, body = control["held_lists"].pop()
    control["hold_lists"] = False
    assert route.request.post_data_json["after"] == more.value.json()["next_key"]
    # No match: said of the names, with Clear search and Show all projects; a tombstone is never found.
    with page.expect_response(is_page) as empty:
        find.fill("archive 004")
    assert empty.value.request.post_data_json["after"] is None
    expect()(note).to_have_text("No project names contain “archive 004”.")
    route.fulfill(content_type="application/json", body=body)
    settle(page)
    expect()(note).to_have_text("No project names contain “archive 004”.")
    expect()(shown).to_have_count(0)
    page.locator('#primary-sidebar').screenshot(path=str(evidence / f"no-match-{ui['tag']}.png"), animations="disabled")
    with expect_whole_browse(ui):
        page.locator('#nav-projects-list > .nav-projects-more', has_text="Show all projects").click()
    expect()(find).to_have_value("")
    assert page.evaluate(present, previews) == [True, False, True, True]
    # Keys: ↓ from the field to the first result, ↑ back, Escape clears and keeps the drawer or the room.
    find.fill("archive 000")
    expect()(shown).to_have_count(1)
    find.press("ArrowDown")
    expect()(row(page, "archive-000").locator('.nav-project-row')).to_be_focused()
    page.keyboard.press("ArrowUp")
    expect()(find).to_be_focused()
    with expect_whole_browse(ui):
        find.press("Escape")
    expect()(find).to_have_value("")
    if ui["width"] < 720:
        expect()(page.locator('#primary-sidebar.open')).to_have_count(1)
    # Finding read no room and acknowledged nothing; Enter opens the first result by its id, in its own room.
    assert no_read_acknowledged(ui) and not [u for u in reads_of(reads, "/api/chat/history")
                                             if parse_qs(urlparse(u).query).get("chat_id", ["1"])[0].startswith("40")]
    find.fill("archive 000")
    expect()(shown).to_have_count(1)
    find.press("Enter")
    expect()(page.locator('#project-panel-title')).to_have_text("Archive 000 · garden irrigation")
    assert reads_of(reads, "/api/projects", id="archive-000")
    until(page, lambda: bool(reads_of(reads, "/api/chat/history", chat_id="40000")))


def test_changed_catalog_restarts_the_search_without_merging_different_revisions(pins_ui):
    page, root = pins_ui["page"], pins_ui["root"]
    seed_archive(root)
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    with page.expect_response(is_page) as first:
        page.locator('.nav-find-input').fill("archive")
    more = page.locator('.nav-projects-more', has_text="Show 50 more")
    expect()(more).to_be_visible()
    assert "archive-480" in shown_ids(page)
    # No socket notice: the gateway first tells the reader of the change at the old page boundary.
    pins_ui["control"]["hold"] = True
    registry.begin_project_deletion(root, "archive-480")
    registry.complete_project_deletion(root, "archive-480")
    with page.expect_response(lambda r: is_page(r) and r.status == 409) as conflict, \
            page.expect_response(lambda r: is_page(r) and r.status == 200) as restarted:
        more.click()
    assert conflict.value.request.post_data_json["after"] == first.value.json()["next_key"]
    assert conflict.value.json()["error_code"] == "project_catalog_changed"
    request = restarted.value.request.post_data_json
    assert (request["mode"], request["query"], request.get("after")) == ("find", "archive", None)
    assert 40480 in request["keep"] and restarted.value.json()["catalog_revision"] != first.value.json()["catalog_revision"]
    expect()(page.locator('.nav-project-item')).to_have_count(101)
    assert shown_ids(page) == ["archive-100"] + [f"archive-{i:03}" for i in range(497, 396, -1) if i != 480]


def test_find_keeps_an_unreadable_match_until_a_complete_retry_answers_for_it(pins_ui):
    page, root = pins_ui["page"], pins_ui["root"]
    seed_archive(root)
    refresh(page)
    page.locator('.nav-find-input').fill("archive 200")
    expect()(row(page, "archive-200")).to_be_visible()
    path = root / "state/projects.json"
    data = json.loads(path.read_text())
    room = next(p for p in data["projects"] if p["id"] == "archive-200")
    room["chat_id"] = 0  # an unreadable registry entry, alongside healthy rows
    path.write_text(json.dumps(data))
    with page.expect_response(is_page) as partial:
        changed(pins_ui["control"], "archive-200")
    assert partial.value.json()["complete"] is False
    retry = page.locator('.nav-projects-more', has_text="Try again")
    expect()(retry).to_be_visible()
    expect()(row(page, "archive-200")).to_be_visible()
    expect()(page.locator('.nav-find-status')).not_to_contain_text("No project names contain")
    room.update(chat_id=40200, lifecycle="tombstoned")
    path.write_text(json.dumps(data))
    with page.expect_response(is_page) as retried:
        retry.click()
    assert retried.value.json()["complete"] and 40200 in retried.value.request.post_data_json["keep"]
    expect()(row(page, "archive-200")).to_have_count(0)
    expect()(page.locator('.nav-find-status')).to_have_text('No project names contain “archive 200”.')


def test_reference_beyond_both_caps_opens_its_own_room_and_a_superseded_or_failed_one_keeps_the_view(pins_ui):
    ui, page, root, control = pins_ui, pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    deep = registry.get_project(root, "archive-000")
    assert row(page, deep["id"]).count() == 0  # beyond the feed (50) and the plain list (200)
    title = page.locator('#project-panel-title')
    click_reference(page, deep)
    expect()(title).to_have_text(deep["name"])
    settle(page)
    expect()(page.locator(f'[id="panel-pchat-{deep["id"]}"]')).to_have_count(1)
    until(page, lambda: bool(reads_of(reads, "/api/chat/history", chat_id=str(deep["chat_id"]))))
    assert reads_of(reads, "/api/projects", id=deep["id"])
    # The composer of that room sends to it: its own chat id and Project, never Main.
    page.locator(f'[id="pchat-{deep["id"]}-input"]').fill("Neutral check for the old room")
    page.locator(f'[id="pchat-{deep["id"]}-send"]').dispatch_event("click")
    def frames():
        parsed = []
        for message in control["sent"]:
            try:
                frame = json.loads(message)
            except (TypeError, ValueError):
                continue
            if isinstance(frame, dict) and frame.get("type") == "chat":
                parsed.append(frame)
        return parsed
    until(page, lambda: bool(frames()))
    assert [(f.get("chat_id"), f.get("project_id")) for f in frames()] == [(deep["chat_id"], deep["id"])]
    # A slow lookup is superseded by the next press: A's late answer changes nothing, B opens.
    a, b = registry.get_project(root, "archive-001"), registry.get_project(root, "archive-002")
    control["hold_lookups"] = True
    click_reference(page, a)
    until(page, lambda: len(control["held_lookups"]) == 1)
    click_reference(page, b)
    until(page, lambda: len(control["held_lookups"]) == 2)
    expect()(title).to_have_text(deep["name"])  # the room on screen stays while both are read
    ui["forward_get"](control["held_lookups"].pop(0))
    page.evaluate("0")
    expect()(title).to_have_text(deep["name"])
    ui["forward_get"](control["held_lookups"].pop(0))
    expect()(title).to_have_text(b["name"])
    settle(page)
    assert not reads_of(reads, "/api/chat/history", chat_id=str(a["chat_id"]))
    # A close or another page while a lookup waits: the late answer opens nothing. B was reached by a jump from the
    # deep room, so its × returns there, and the deep room's × to Main (DESIGN "Layers and dismissal").
    click_reference(page, a)
    until(page, lambda: len(control["held_lookups"]) == 1)
    page.locator('#project-panel-close').click()
    expect()(title).to_have_text(deep["name"])
    ui["forward_get"](control["held_lookups"].pop(0))
    page.evaluate("0")
    settle(page)
    expect()(title).to_have_text(deep["name"])
    page.locator('#project-panel-close').click()
    expect()(page.locator('#project-panel')).to_be_hidden()
    assert not reads_of(reads, "/api/chat/history", chat_id=str(a["chat_id"]))
    control["hold_lookups"] = False
    # Deleting, tombstoned and unreadable answers keep the room on screen and say why.
    open_drawer(page, ui["width"])
    row(page, "newer").locator('.nav-project-row').click()
    expect()(title).to_have_text("Recent project")
    assert not reads_of(reads, "/api/projects", id="newer")  # a row the feed carries opens as it shows, at once
    for pid, words in (("archive-003", "is being deleted"), ("archive-004", "is no longer available")):
        click_reference(page, registry.get_reserved_project(root, pid))
        expect()(page.locator('#toast-stack')).to_contain_text(words)
        expect()(title).to_have_text("Recent project")
    control["fail_lookup"] = True
    click_reference(page, a)
    expect()(page.locator('#toast-stack')).to_contain_text("Synthetic lookup outage")
    expect()(title).to_have_text("Recent project")
    control["fail_lookup"] = False
    assert not reads_of(reads, "/api/chat/history", chat_id="40003") and not reads_of(reads, "/api/chat/history", chat_id="40004")


@pytest.mark.parametrize("fate,words", [("deleted", "is no longer available"), ("deleting", "is being deleted")])
def test_a_reference_keeps_the_room_when_a_newer_list_took_its_room_away_from_an_old_feed(pins_ui, fate, words):
    """The compact feed the page holds still calls the room active; a search requested after the change no
    longer does. A reference (its id and name only) reads the room by its id, so the room on screen, its draft and its
    history reads stay."""
    page, root, control = pins_ui["page"], pins_ui["root"], pins_ui["control"]
    title = page.locator('#project-panel-title')
    seed_archive(root)
    refresh(page)
    page.locator('.nav-find-input').fill("project")
    expect()(page.locator('.nav-find-status')).to_have_text("2 projects found")
    row(page, "newer").locator('.nav-project-row').click()
    expect()(title).to_have_text("Recent project")
    settle(page)
    composer = page.locator('[id="pchat-newer-input"]')
    composer.fill("A draft that stays")
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    control["hold"] = True
    with page.expect_request(is_state):
        read_state(pins_ui, page)  # requested before the change and never answered: the feed stays the old one
    until(page, lambda: bool(control["held"]))
    registry.begin_project_deletion(root, "older")
    if fate == "deleted":
        registry.complete_project_deletion(root, "older")
    with page.expect_response(is_page):
        changed(control, "older")
    if fate == "deleted":
        expect()(row(page, "older")).to_have_count(0)  # that list is applied
    else:
        expect()(row(page, "older").locator('.nav-project-row')).to_be_disabled()
    room_chat, gone_chat = (str(registry.get_reserved_project(root, pid)["chat_id"]) for pid in ("newer", "older"))
    room_reads = len(reads_of(reads, "/api/chat/history", chat_id=room_chat))
    click_reference(page, {"id": "older", "name": LONG})
    expect()(page.locator('#toast-stack')).to_contain_text(words)
    assert reads_of(reads, "/api/projects", id="older")
    expect()(title).to_have_text("Recent project")
    expect()(composer).to_have_value("A draft that stays")
    expect()(page.locator('[id="panel-pchat-older"]')).to_have_count(0)
    assert not reads_of(reads, "/api/chat/history", chat_id=gone_chat)
    assert len(reads_of(reads, "/api/chat/history", chat_id=room_chat)) == room_reads


def test_a_reference_opens_what_its_read_answers_over_an_older_feed_row_and_a_closed_room_too(pins_ui):
    ui, page, root, control = pins_ui, pins_ui["page"], pins_ui["root"], pins_ui["control"]
    title = page.locator('#project-panel-title')
    seed_archive(root)
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    control["hold"] = True
    with page.expect_request(is_state):
        read_state(ui, page)  # the feed stays the one that still has the old name
    until(page, lambda: bool(control["held"]))
    ui["client"].post('/api/projects/older/update', json={"name": "Renamed after that read"}).raise_for_status()
    click_reference(page, {"id": "older", "name": LONG})
    expect()(title).to_have_text("Renamed after that read")
    assert reads_of(reads, "/api/projects", id="older")
    settle(page)
    until(page, lambda: bool(reads_of(reads, "/api/chat/history", chat_id=str(registry.get_project(root, "older")["chat_id"]))))
    closed = registry.get_project(root, "archive-010")  # closed by the owner (seed_archive), beyond the feed
    click_reference(page, closed)
    expect()(title).to_have_text(closed["name"])
    expect()(page.locator('[id="panel-pchat-archive-010"]')).to_have_count(1)
    until(page, lambda: bool(reads_of(reads, "/api/chat/history", chat_id=str(closed["chat_id"]))))


def test_an_unread_room_beyond_the_feed_counts_while_a_find_shows_it_and_another_clients_read_clears_it(pins_ui):
    """Main and every recent room are read and one old room holds a stored message past the shared cursor: nothing in
    the compact feed says so. While a find shows the room, the Projects number and ☰ count it. Another client reads the
    room: the next ordinary state read asks after the shared cursors, since a row shown here is unread, and clears its
    mark, the number and ☰ while the find still shows it. No read here was acknowledged."""
    ui, page, root, control = pins_ui, pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    # The stored row is older than the room's own activity, so the room stays far beyond the feed.
    dialogue_store.append(root, "chat", {"ts": "2025-01-02T00:00:00Z", "direction": "out", "chat_id": 40200,
                                         "text": "An old reply nobody here has read"})
    revision = advance_room_revision(root, project_id="archive-200")["visible_revision"]
    assert revision > 0
    control["shared_cursors"] = True
    posts = []
    page.on("request", lambda request: posts.append(request.post_data or "")
            if request.method == "POST" and urlparse(request.url).path == "/api/ui/preferences" else None)
    count, nav = page.locator('#nav-projects-count'), page.locator('#page-chat [data-mobile-nav-toggle]')
    find, mark = page.locator('.nav-find-input'), row(page, "archive-200").locator('.nav-project-row')
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    assert "archive-200" not in shown_ids(page)
    expect()(count).to_have_count(0)
    expect()(nav).to_have_attribute("aria-label", "Open navigation")
    with page.expect_response(is_cursors):  # a list that shows an unread room asks after its cursor at once
        find.fill("archive 200")
    expect()(mark).to_have_attribute("data-unread", "")
    expect()(count).to_have_count(0)
    expect()(nav).to_have_attribute("aria-label", "Open navigation · new messages")
    assert nav.get_attribute("aria-label") == "Open navigation · new messages"
    assert page.locator('#nav-projects-list [data-unread]').count() == 1  # the old room alone
    ui["client"].post('/api/ui/preferences', json={"project_seen_revision": {"archive-200": revision}}).raise_for_status()
    with page.expect_response(is_cursors):
        read_state(ui, page)  # only the older room shown here is unread
    expect()(mark).not_to_have_attribute("data-unread", "")
    expect()(count).to_have_count(0)
    expect()(nav).to_have_attribute("aria-label", "Open navigation")
    assert nav.get_attribute("aria-label") == "Open navigation"
    find.fill("")
    expect()(row(page, "archive-200")).to_have_count(0)
    expect()(count).to_have_count(0)
    assert not [body for body in posts if "project_seen_revision" in body]


def test_an_old_unread_room_no_find_shows_counts_nowhere_and_no_complete_list_is_read_for_it(pins_ui):
    """Only a shown room's mark contributes to navigation's unread dot; Projects has no total. Finding another old
    room must not leak an unseen room's unread fact. A registry change refreshes an open find, while ending the find
    stops page reads until the next find or browse. A reconnect respects that same boundary. No room is read."""
    page, root, control = pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    dialogue_store.append(root, "chat", {"ts": "2025-01-03T00:00:00Z", "direction": "out", "chat_id": 40200,
                                         "text": "An old reply this sidebar does not show"})
    advance_room_revision(root, project_id="archive-200")
    control["shared_cursors"] = True
    pages, posts = control["page_reads"], []
    page.on("request", lambda request: posts.append(request.post_data or "")
            if request.method == "POST" and urlparse(request.url).path == "/api/ui/preferences" else None)
    count, nav = page.locator('#nav-projects-count'), page.locator('#page-chat [data-mobile-nav-toggle]')
    find, status = page.locator('.nav-find-input'), page.locator('.nav-find-status')
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    # A find that does not match the unread room.
    find.fill("archive 201")
    expect()(status).to_have_text("1 project found")  # that list is applied, and the number said after it
    expect()(row(page, "archive-201")).to_be_visible()
    expect()(count).to_have_count(0)
    expect()(nav).to_have_attribute("aria-label", "Open navigation")
    with page.expect_response(is_page):  # while a find is open, a registry change reads its list again
        changed(control, "archive-201")
    find.fill("archive 200")
    expect()(row(page, "archive-200").locator('.nav-project-row')).to_have_attribute("data-unread", "")
    expect()(count).to_have_count(0)
    expect()(nav).to_have_attribute("aria-label", "Open navigation · new messages")
    # Clear ends a find; the approved feed stays expanded and has no unread total in either state.
    page.locator('.nav-find-clear').click()
    expect()(count).to_have_count(0)
    expect()(nav).to_have_attribute("aria-label", "Open navigation")
    expect()(page.locator('#nav-projects-toggle')).to_have_count(0)
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(51)
    expect()(find).to_have_value("")
    with page.expect_response(is_page):  # the next find reads the list as it starts
        find.fill("archive 200")
    expect()(count).to_have_count(0)
    find.fill("")  # clearing it ends it the same way
    expect()(row(page, "archive-200")).to_have_count(0)
    expect()(count).to_have_count(0)
    expect()(nav).to_have_attribute("aria-label", "Open navigation")
    before = len(pages)
    with page.expect_response(lambda response: is_state(response.request)):
        changed(control, "archive-200")
    with page.expect_response(lambda response: is_state(response.request)):
        reopen(page, control)
    settle(page)
    assert len(pages) == before, "a list was read again for unread no row shows"
    expect()(count).to_have_count(0)
    more = page.locator('#nav-projects-list > .nav-projects-more')
    expect()(more).to_have_text("Show 50 more")
    with page.expect_request(is_page):  # the next browse reads the list as it starts
        more.click()
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(101)
    with page.expect_response(is_page):  # and a socket reopened while it is open reads it again
        reopen(page, control)
    expect()(row(page, "archive-200")).to_have_count(0)
    expect()(count).to_have_count(0)
    assert not [body for body in posts if "project_seen_revision" in body]


def test_a_no_match_is_not_repeated_while_its_list_is_read_again(pins_ui):
    """A registry change restarts the search under a shown no-match: the answer that may be out of date is no
    longer said, both ways on stay with the keyboard, a failed read says so, and a failure stands with its Try again
    until the next read answers."""
    ui, page, root, control = pins_ui, pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    refresh(page)
    status, note = page.locator('.nav-find-status'), page.locator('#nav-projects-list > .nav-projects-note')
    page.locator('.nav-find-input').fill("Later name")
    expect()(note).to_have_text('No project names contain “Later name”.')
    command = page.locator('.nav-projects-more', has_text="Show all projects")
    command.focus()
    page.evaluate("window.savedCommand = document.activeElement")
    ui["client"].post('/api/projects/archive-200/update', json={"name": "Later name"}).raise_for_status()
    control["hold_lists"] = True
    with page.expect_request(is_page):
        changed(control, "archive-200")
    expect()(note).to_have_text("Searching all projects…")
    expect()(status).to_have_text("Searching all projects…")
    expect()(command).to_be_focused()
    assert page.evaluate("savedCommand === document.activeElement && savedCommand.isConnected")
    until(page, lambda: len(control["held_lists"]) == 1)
    route, _ = control["held_lists"].pop()
    route.fulfill(status=503, content_type="application/json", body='{"error":"Synthetic list outage"}')
    expect()(note).to_have_text("Could not search all projects again: Synthetic list outage.")
    retry = page.locator('.nav-projects-more', has_text="Try again")
    retry.focus()
    with page.expect_request(is_page):
        changed(control, "archive-200")
    expect()(note).to_have_text("Could not search all projects again: Synthetic list outage.")
    expect()(retry).to_be_focused()
    until(page, lambda: len(control["held_lists"]) == 1)
    route, body = control["held_lists"].pop()
    control["hold_lists"] = False
    route.fulfill(content_type="application/json", body=body)
    expect()(row(page, "archive-200")).to_be_visible()
    expect()(status).to_have_text("1 project found")
    expect()(note).to_have_count(0)


@pytest.mark.parametrize("press", [".nav-find-clear", ".nav-find-input"], ids=["header-facts", "toggle"])
def test_a_pointer_collapse_of_a_browse_leaves_the_keyboard_on_the_toggle(pins_ui, press):
    """The retired header/collapse has no target. Clear (or the field's Escape) returns from a find to the kept
    browse and leaves the keyboard on Find, with every browsed room still reachable."""
    page, root, control = pins_ui["page"], pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    control["unread"].add("newer")
    refresh(page)
    expect()(page.locator('#nav-projects-count, #nav-projects-toggle')).to_have_count(0)
    expect()(row(page, "newer").locator('.nav-project-row')).to_have_attribute("data-unread", "")
    find = page.locator('.nav-find-input')
    show_all(pins_ui)
    find.fill("archive 000")
    deep = row(page, "archive-000").locator('.nav-project-row')
    expect()(deep).to_be_visible()
    deep.focus()
    with expect_whole_browse(pins_ui):
        page.locator(press).click()
        if press == ".nav-find-input":
            page.keyboard.press("Escape")
    expect()(find).to_have_value("")
    expect()(find).to_be_focused()


def test_a_collapse_leaves_the_keyboard_on_a_pinned_row_and_takes_it_from_any_other(pins_ui):
    """The approved Projects feed has no collapse control: pinned and ordinary rows stay in one keyboard list."""
    page, root = pins_ui["page"], pins_ui["root"]
    seed_archive(root)
    refresh(page)

    show_all(pins_ui)
    pinned = row(page, "archive-100").locator('.nav-project-row')
    pinned.focus()
    expect()(page.locator('#nav-projects-toggle')).to_have_count(0)
    expect()(pinned).to_be_visible()
    expect()(pinned).to_be_focused()
    page.locator('.nav-find-input').fill("")
    # The new search parks the whole list. Show all reads it again.
    show_all(pins_ui, initial=499)
    row(page, "archive-000").locator('.nav-project-row').focus()
    expect()(row(page, "archive-000")).to_be_visible()
    assert page.evaluate("document.activeElement.dataset.projectId") == "archive-000"


def test_find_field_is_a_row_high_capsule_on_the_rows_columns(pins_ui, tmp_path):
    ui, page = pins_ui, pins_ui["page"]
    evidence = producer_evidence_dir(tmp_path, "project-find", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    geometry = page.evaluate("""() => {
        const box = (el) => el.getBoundingClientRect();
        const find = document.querySelector('#primary-sidebar .nav-projects-find');
        const input = find.querySelector('.nav-find-input');
        const row = document.querySelector('#nav-projects-list .nav-project-row');
        const style = getComputedStyle(find);
        return {
            height: box(find).height, rowHeight: box(row).height, radius: parseFloat(style.borderTopLeftRadius),
            glyphX: box(find.querySelector('.nav-find-glyph')).left,
            textX: box(input).left + parseFloat(getComputedStyle(input).paddingLeft),
            labelX: box(row.querySelector('.nav-row-label')).left,
            above: box(find).top - box(document.querySelector('.nav-projects-header')).top,
            leads: document.querySelector('#primary-sidebar .sidebar-head').firstElementChild
                === document.querySelector('.nav-projects-header'),
            below: box(row).top - box(find).bottom,
            shadow: style.boxShadow, inputBorder: getComputedStyle(input).borderTopWidth,
            fontSize: parseFloat(getComputedStyle(input).fontSize), placeholder: input.placeholder,
            clearHidden: find.querySelector('.nav-find-clear').hidden,
        };
    }""")
    touch = coarse(page)
    assert geometry["height"] == pytest.approx(44 if touch else 32, abs=0.5), geometry
    # The find capsule keeps the compact control height; Project rows now spend their second line on the newest fact.
    assert geometry["rowHeight"] >= geometry["height"], geometry
    assert geometry["radius"] >= geometry["height"] / 2, geometry  # a capsule, as every one-line control
    # The magnifier leads on the line where the names of the Projects it finds start (a row's 1px border, then
    # --space-3); the foot's cards keep their own inset (owner 21.11), so their glyphs are not this field's line.
    assert geometry["glyphX"] == pytest.approx(geometry["labelX"], abs=1), geometry
    # The field's words follow its magnifier; Project names have no leading glyph in the approved two-line rows.
    assert geometry["textX"] == pytest.approx(geometry["glyphX"] + 30, abs=1), geometry
    assert geometry["shadow"] != "none" and geometry["inputBorder"] == "0px", geometry
    assert geometry["fontSize"] >= (16 if touch else 14), geometry
    assert geometry["above"] >= 0 and geometry["below"] > 0, geometry
    assert geometry["leads"] is True, "Find a project and + are the column's first row, the card under them (owner 27.11)"
    assert geometry["placeholder"] == "Find a project" and geometry["clearHidden"] is True
    find = page.locator('#primary-sidebar .nav-find-input')
    find.fill("Recent")
    expect()(page.locator('#primary-sidebar .nav-find-clear')).to_be_visible()
    find.focus()
    page.locator('#primary-sidebar').screenshot(path=str(evidence / f"field-focused-{ui['tag']}.png"), animations="disabled")
    page.locator('#primary-sidebar .nav-find-clear').click()
    expect()(find).to_have_value("")
    expect()(find).to_be_focused()
    expect()(page.locator('#primary-sidebar .nav-find-clear')).to_be_hidden()
    # The field is permanent; clearing it returns to the resting feed without a collapse control.
    assert page.locator('#nav-projects-toggle').count() == 0
    expect()(page.locator('#primary-sidebar .nav-projects-find')).to_be_visible()
    assert order(page) == ["newer", "older"]


@pytest.mark.parametrize("case", ["fresh-name", "failed-refresh"])
def test_find_refresh_is_not_hidden_by_a_stale_feed(pins_ui, case, tmp_path):
    ui, page, control = pins_ui, pins_ui["page"], pins_ui["control"]
    seed_archive(ui["root"])
    refresh(page)
    find = page.locator('.nav-find-input')
    find.fill("Recent project")
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(1)
    status = page.locator('.nav-find-status')
    expect()(status).to_have_text("1 project found")
    control["hold"] = True  # Keep the compact feed older than the following search.
    if case == "fresh-name":
        ui["client"].post('/api/projects/newer/update', json={"name": "Renamed freshly"}).raise_for_status()
    else:
        control["fail_list"] = True
    with page.expect_response(is_page):
        changed(control, "newer")
    if case == "fresh-name":
        expect()(status).to_have_text('No project names contain “Recent project”.')
    else:
        expect()(status).to_contain_text("Could not search all projects")
    with page.expect_response(is_page):
        find.fill("Renamed freshly" if case == "fresh-name" else "not in the old list")
    if case == "fresh-name":
        expect()(row(page, "newer").locator('.nav-row-label')).to_have_text("Renamed freshly")
    else:
        expect()(page.locator('.nav-projects-more', has_text="Try again")).to_be_visible()
        text = page.locator('#nav-projects-list').inner_text()
        assert "Could not" in text and "No project names contain" not in text, text
    evidence = producer_evidence_dir(tmp_path, 'project-freshness', env='OUROBOROS_BROWSER_EVIDENCE_OUT')
    page.locator('#primary-sidebar').screenshot(path=str(evidence / f'{case}-{ui["tag"]}.png'))


def test_the_list_follows_the_newest_message_and_a_closure_or_unread_never_lifts_a_room(pins_ui):
    """The screenshot's case (owner 2026-11-07, option 1): a cleanup's closure notices leave their rooms where their
    last message put them, unread only as a mark; a pinned room with only such a notice stays under a pin with a newer
    message, read or not."""
    ui, page, root, control = pins_ui, pins_ui["page"], pins_ui["root"], pins_ui["control"]
    for pid in ("jeff", "audit", "redline", "live", "issues"):
        registry.create_project(root, pid, name=pid.title(), origin="owner_ui")
    date_history(root)
    say(root, room_of(root, "issues"), "Fifty issues triaged", ts=LATER(1))
    say(root, room_of(root, "live"), "A fresh result", ts=LATER(2))
    for pid in ("jeff", "audit", "redline", "issues"):  # today's memory cleanup closes them, after every message
        say(root, room_of(root, pid), "Ouroboros closed this project.", ts=LATER(3), direction="system", role="system",
            type="project_closure", system_type="project_closure")
    for pid in ("issues", "live"):
        assert ui["client"].post(f"/api/projects/{pid}/update", json={"pinned": True}).status_code == 200
    control["unread"].update({"jeff", "audit", "redline", "issues"})
    refresh(page)
    expect()(row(page, "jeff").locator('.nav-project-row')).to_have_attribute("data-unread", "")
    ids = shown_ids(page)
    assert ids[:2] == ["live", "issues"]  # pins: the newer message first, the unread closure no lift
    assert ids[2:] == ["redline", "audit", "jeff", "newer", "older"]  # no message since: their creation
    expect()(row(page, "issues").locator('.nav-project-row')).to_have_attribute("data-unread", "")


def test_a_focused_row_a_message_moves_keeps_the_keyboard_and_the_place_being_read_stays(pins_ui):
    ui, page, root = pins_ui, pins_ui["page"], pins_ui["root"]
    seed_archive(root)
    spread(root)
    refresh(page)
    show_more(page)
    page.mouse.move(ui["width"] - 1, 1)  # No hover hold: the keyboard owns this place.
    row(page, "archive-430").evaluate("el => el.scrollIntoView({block: 'start'})")
    first, y = page.evaluate(FIRST_IN_VIEW)
    target = row(page, "archive-428").locator('.nav-project-row')
    target.focus()
    # Delete a browsed row above the reader, outside the feed. Only the page can confirm its absence.
    registry.begin_project_deletion(root, "archive-440")
    registry.complete_project_deletion(root, "archive-440")
    with page.expect_response(is_page) as deleted:
        read_state(ui, page)
    assert 40440 in deleted.value.request.post_data_json["keep"]
    expect()(row(page, "archive-440")).to_have_count(0)
    expect()(target).to_be_focused()
    assert page.evaluate(FIRST_IN_VIEW) == [first, pytest.approx(y, abs=1)]
    say(root, 40428, "News for the focused room", ts=LATER(1))
    with page.expect_response(is_page):
        read_state(ui, page)
    until(page, lambda: shown_ids(page)[1] == "archive-428", rounds=3000)  # after the pin: the newest message
    expect()(target).to_be_focused()
    assert page.evaluate(FIRST_IN_VIEW) == [first, pytest.approx(y, abs=1)]
    assert len(ui["control"]["page_reads"]) == 3


def test_show_more_keeps_sorting_and_holds_the_place_and_reads_again_when_an_older_room_moves(pins_ui):
    """Owner 2026-11-07, Show more option 1: the browse keeps every row it showed and keeps sorting; the first row in
    view whose place holds keeps the place being read, also when the row in view is the one a message moves; and a
    loaded room beyond the feed that a late message moves among the older rows is placed by the page read
    again on the moved revision (Astra), never on a timer."""
    ui, page, root = pins_ui, pins_ui["page"], pins_ui["root"]
    seed_archive(root)
    spread(root)
    pages = ui["control"]["page_reads"]
    read_state(ui, page)
    items = page.locator('#nav-projects-list > .nav-project-item')
    show_more(page)
    assert shown_ids(page)[:3] == ["archive-100", "archive-497", "archive-496"]
    page.mouse.move(ui["width"] - 1, 1)
    row(page, "archive-430").evaluate("el => el.scrollIntoView({block: 'start'})")
    first, y = page.evaluate(FIRST_IN_VIEW)
    assert first.startswith("archive-4") and first != "archive-420", (first, shown_ids(page)[:4])
    # A room further down gets a message and goes to the top; the place being read stays.
    say(root, 40420, "News further down", ts=LATER(1))
    with page.expect_response(is_page):
        read_state(ui, page)
    until(page, lambda: shown_ids(page)[1] == "archive-420", rounds=3000)
    assert page.evaluate(FIRST_IN_VIEW) == [first, pytest.approx(y, abs=1)]
    # The row holding the place moves itself: the next one keeps the place, the view does not follow it up.
    after = shown_ids(page)[shown_ids(page).index(first) + 1]
    after_y = row(page, after).bounding_box()["y"]
    say(root, 40000 + int(first.split("-")[1]), "News in view", ts=LATER(2))
    with page.expect_response(is_page):
        read_state(ui, page)
    until(page, lambda: shown_ids(page)[1] == first, rounds=3000)
    assert row(page, after).bounding_box()["y"] == pytest.approx(after_y, abs=1)
    assert len(shown_ids(page)) == 101  # every row the browse showed stays
    # A loaded room's late message, older than the feed's fifty: a moved revision, never progress or a timer.
    say(root, 40410, "A late answer", ts=SPREAD(415.5))
    with page.expect_response(is_page):
        read_state(ui, page)
    until(page, lambda: shown_ids(page).index("archive-416") < shown_ids(page).index("archive-410")
          < shown_ids(page).index("archive-415"), rounds=5000)
    lists = len(pages)
    for _ in range(2):  # an unchanged revision reads nothing more on a healthy connection
        with page.expect_response(is_state) as refreshed:
            read_state(ui, page)
        refreshed.value.finished()
        page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
    assert len(pages) == lists
    # Acceptance of the replacement socket precedes the client's open handler and its list request. Wait for
    # that request's answer, then require exactly one read, preserving the reconnect assertion on slower engines.
    sockets = len(ui["control"]["sockets"])
    with page.expect_response(is_page) as reconnected:
        reopen(page, ui["control"])
    reconnected.value.finished()
    assert len(ui["control"]["sockets"]) == sockets + 1
    assert len(pages) == lists + 1
    expect()(items).to_have_count(101)
    assert shown_ids(page)[:3] == ["archive-100", first, "archive-420"]


@pytest.mark.parametrize("action", ["show-all", "failed-more"])
def test_keyboard_browse_handoff_finishes_and_never_steals_later_composer_focus(pins_ui, action):
    ui, page, control = pins_ui, pins_ui["page"], pins_ui["control"]
    find = page.locator('.nav-find-input')
    if action == "show-all":
        find.fill("no such name")
        expect()(page.locator('.nav-find-status')).to_have_text('No project names contain “no such name”.')
        command = page.locator('.nav-projects-more', has_text="Show all projects")
        command.focus()
        with expect_full(ui):
            page.keyboard.press("Enter")
        expect()(find).to_be_focused()  # No extra rows exist: the hand-off still ends.
    else:
        seed_archive(ui["root"])
        refresh(page)
        expect()(page.locator('.nav-project-item')).to_have_count(51)
        control["fail_list"] = True
        page.locator('.nav-projects-more', has_text="Show 50 more").focus()
        page.keyboard.press("Enter")
        expect()(page.locator('.nav-projects-more', has_text="Try again")).to_be_focused()
    if ui["width"] < 720:
        page.locator('#nav-drawer-close').click()
        settle(page)
    composer = page.locator('#page-chat textarea').first
    composer.fill("Keep writing here")
    control["fail_list"] = False
    registry.create_project(ui["root"], "later-room", name="Later room", origin="owner_ui")
    with expect_full(ui) if action == "show-all" else page.expect_response(is_page):
        changed(control, "later-room")
    expect()(row(page, "later-room")).to_have_count(1)
    expect()(composer).to_be_focused()
    expect()(composer).to_have_value("Keep writing here")


def test_a_delayed_browse_read_does_not_reclaim_keyboard_after_owner_moves_it(pins_ui):
    ui, page, control = pins_ui, pins_ui["page"], pins_ui["control"]
    seed_archive(ui["root"])
    refresh(page)
    expect()(page.locator('.nav-project-item')).to_have_count(51)
    control["hold_lists"] = True
    page.locator('.nav-projects-more', has_text="Show 50 more").focus()
    page.keyboard.press("Enter")
    until(page, lambda: len(control["held_lists"]) == 1)
    if ui["width"] < 720:
        page.locator('#nav-drawer-close').click()
        settle(page)
    composer = page.locator('#page-chat textarea').first
    composer.fill("Do not move my keyboard")
    route, body = control["held_lists"].pop()
    control["hold_lists"] = False
    route.fulfill(content_type="application/json", body=body)
    expect()(page.locator('.nav-project-item')).to_have_count(101)
    expect()(composer).to_be_focused()


def test_newer_feed_metadata_survives_leaving_the_recent_subset(pins_ui):
    ui, page, control = pins_ui, pins_ui["page"], pins_ui["control"]
    seed_archive(ui["root"])
    refresh(page)
    show_more(page)
    registry.update_project(ui["root"], "newer", name="New name from the feed")
    read_state(ui, page)
    expect()(row(page, "newer").locator('.nav-row-label')).to_have_text("New name from the feed")
    registry.update_project(ui["root"], "newer", last_active_at="1900-01-01T00:00:00Z")
    control["unread"].add("archive-497")
    with page.expect_response(lambda response: urlparse(response.url).path == '/api/state'
            and any(p['id'] == 'archive-497' and p.get('visible_revision') == 2
                    for p in response.json().get('projects', []))):
        read_state(ui, page)
    expect()(row(page, "archive-497").locator('.nav-project-row')).to_have_attribute("data-unread", "")
    assert "newer" not in {p["id"] for p in registry.projects_summary(ui["root"], include_pinned=True)}
    expect()(row(page, "newer").locator('.nav-row-label')).to_have_text("New name from the feed")


def test_pin_outside_recent_feed_survives_an_older_full_read_and_unpins_in_place(pins_ui):
    ui, page, control = pins_ui, pins_ui["page"], pins_ui["control"]
    seed_archive(ui["root"])
    refresh(page)
    show_all(ui)
    control["hold_lists"] = True
    with expect_full(ui):
        changed(control, "archive-000")
    until(page, lambda: len(control["held_lists"]) == 1)
    choose(page, "archive-000", "Pin")
    expect()(row(page, "archive-000")).to_have_attribute("data-pinned", "")
    assert "archive-000" in shown_ids(page)[:2]
    route, body = control["held_lists"].pop()
    control["hold_lists"] = False
    route.fulfill(content_type="application/json", body=body)
    expect()(page.locator('.nav-projects-note')).to_have_count(0)
    expect()(row(page, "archive-000")).to_have_attribute("data-pinned", "")
    choose(page, "archive-000", "Unpin")
    expect()(row(page, "archive-000")).not_to_have_attribute("data-pinned", "")
    assert shown_ids(page)[0] == "archive-100"


FIRST_IN_VIEW = """() => {
    const list = document.getElementById('nav-projects-list'), top = Math.max(list.getBoundingClientRect().top, 0);
    const item = [...list.children].find((el) => el.dataset.navProjectId && el.getBoundingClientRect().bottom > top);
    return [item.dataset.navProjectId, item.getBoundingClientRect().top];
}"""
SHOWS = """(el) => {
    const r = el.getBoundingClientRect(), hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    return el === hit || el.contains(hit);
}"""


FIRST_MATCH = """() => {
    const side = document.getElementById('primary-sidebar'), head = side.querySelector('.sidebar-head').getBoundingClientRect();
    const first = document.querySelector('#nav-projects-list > .nav-project-item'), r = first.getBoundingClientRect();
    return {id: first.dataset.navProjectId, top: r.top, bottom: r.bottom, headBottom: head.bottom, height: innerHeight};
}"""


@pytest.mark.parametrize("height", [480, 900])  # the whole column scrolls / the list scrolls
def test_a_new_find_starts_at_its_first_match_in_view_and_enter_opens_that_one(pins_ui, height):
    """Starting a find deep in a browse shows its first match where the owner can see it, under the pinned head, in
    whatever scrolls (a short window scrolls the whole column, a tall one the list), even when the row being read is
    a match too; Enter then opens the match on screen."""
    ui, page = pins_ui, pins_ui["page"]
    page.set_viewport_size({"width": ui["width"], "height": height})
    seed_archive(ui["root"])
    refresh(page)
    find = page.locator('#primary-sidebar .nav-find-input')
    show_all(ui)
    row(page, "archive-250").scroll_into_view_if_needed()  # the owner reads deep in the browse, a future match
    find.click()
    page.keyboard.type("archive")
    expect()(page.locator('.nav-find-status')).to_have_text("496 projects found")
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(51)
    first = page.evaluate(FIRST_MATCH)
    assert first["top"] >= first["headBottom"] - 1 and first["bottom"] <= first["height"], first
    page.evaluate("""() => document.addEventListener('click', (event) => {
        const item = event.target.closest('.nav-project-item'); if (item) window.__opened = item.dataset.navProjectId;
    }, {capture: true})""")
    page.keyboard.press("Enter")
    assert page.evaluate("window.__opened") == first["id"]


def test_escape_with_the_field_scrolled_away_in_a_crowded_column_returns_to_the_browse_row(pins_ui):
    """In a window so short that the head scrolls away with the list (data-bars-crowd), the owner can keep the
    keyboard in the field while reading far down: Escape empties it, puts the row first in view back at its place, and
    gives the keyboard to that row, because the field is out of view there."""
    ui, page = pins_ui, pins_ui["page"]
    page.set_viewport_size({"width": ui["width"], "height": 170})
    seed_archive(ui["root"])
    refresh(page)
    find = page.locator('#primary-sidebar .nav-find-input')
    show_all(ui)
    items = page.locator('#nav-projects-list > .nav-project-item')
    sidebar = page.locator('#primary-sidebar')
    assert sidebar.evaluate("el => el.hasAttribute('data-bars-crowd')"), "the head scrolls with the list here"
    find.click()
    row(page, "archive-250").evaluate("el => el.scrollIntoView({block: 'start'})")  # the keyboard stays in the field
    expect()(find).to_be_focused()
    assert not find.evaluate(SHOWS), "the unpinned head left the view with the field"
    saved = page.evaluate(FIRST_IN_VIEW)
    page.keyboard.type("archive")
    expect()(page.locator('.nav-find-status')).to_have_text("496 projects found")
    expect()(items).to_have_count(51)
    sidebar.evaluate("el => { el.scrollTop += 600; }")  # the owner reads on through the matches
    assert not find.evaluate(SHOWS)
    expect()(find).to_be_focused()
    with expect_whole_browse(ui):
        page.keyboard.press("Escape")
    expect()(find).to_have_value("")
    current, top = page.evaluate(FIRST_IN_VIEW)
    assert current == saved[0] and top == pytest.approx(saved[1], abs=1), (saved, current, top)
    assert not find.evaluate(SHOWS)
    focused = page.evaluate("document.activeElement?.closest('.nav-project-item')?.dataset.navProjectId || null")
    assert focused == saved[0], focused


@pytest.mark.parametrize("how", ["escape", "clear-button", "clear-command"])
def test_short_window_clear_and_escape_return_to_the_browse_row_with_visible_focus(pins_ui, how):
    """Real presses in a short window, where the whole column scrolls (480 px: a desk's zones fit from 500). The find
    begins with the field in view (a click brings it there), so Escape, the field's × and Clear search put the row
    that was first in view back at its place, and the keyboard stays in the field, which shows; nothing scrolls after
    that. Escape is pressed after the owner scrolled the column on through the matches; the field leads the pinned head
    (owner 27.11), so it stays in view."""
    ui, page = pins_ui, pins_ui["page"]
    page.set_viewport_size({"width": ui["width"], "height": 480})
    seed_archive(ui["root"])
    refresh(page)
    find = page.locator('#primary-sidebar .nav-find-input')
    show_all(ui)
    items = page.locator('#nav-projects-list > .nav-project-item')
    sidebar = page.locator('#primary-sidebar')
    assert sidebar.evaluate("el => el.scrollHeight > el.clientHeight")  # the whole column scrolls here
    row(page, "archive-250").scroll_into_view_if_needed()  # the owner reads deep in the browse
    find.click()
    saved = page.evaluate(FIRST_IN_VIEW)
    page.keyboard.type("zzz no such" if how == "clear-command" else "archive")
    expect()(page.locator('.nav-find-status')).to_have_text(
        'No project names contain “zzz no such”.' if how == "clear-command" else "496 projects found")
    expect()(items).to_have_count(0 if how == "clear-command" else 51)
    if how == "escape":
        sidebar.evaluate("el => { el.scrollTop += 600; }")
        assert find.evaluate(SHOWS)  # the column's first row stays pinned while the matches scroll under it
    with expect_whole_browse(ui):
        if how == "escape":
            page.keyboard.press("Escape")
        elif how == "clear-button":
            page.locator('#primary-sidebar .nav-find-clear').click()
        else:
            page.locator('#nav-projects-list > .nav-projects-more', has_text="Clear search").click()
    expect()(find).to_have_value("")
    current, top = page.evaluate(FIRST_IN_VIEW)
    assert current == saved[0] and top == pytest.approx(saved[1], abs=1), (saved, current, top)
    expect()(find).to_be_focused()
    assert find.evaluate(SHOWS)
    page.evaluate("new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))")
    assert page.evaluate(FIRST_IN_VIEW)[1] == pytest.approx(saved[1], abs=1)  # nothing moved it afterwards


def read_state(ui, page):
    """Advance the poll clock after a heartbeat, so a reconnect cannot trigger a list read."""
    ui["control"]["sockets"][-1].send(json.dumps({"type": "heartbeat"}))
    refresh(page)


# The words the page says for a moment in a menu or a name (utils.js dayTime), in the page's own zone.
DAY_TIME = """async (at) => (await import('/static/modules/utils.js')).dayTime(at)"""


def test_a_first_message_in_its_rooms_creation_second_says_last_message_in_an_open_browse(pins_ui):
    """T3 beyond the feed (owner 28.11; the implementation council's finding): a room an open browse lists past the
    feed says its time is its creation while it has none. Its first message, stamped in its creation's very second,
    keeps that time and so its place, yet moves the revision the browse reads by: its page is read again and
    the row's name and menu say Last message, with no history read, its node, the keyboard on it and the place being
    read kept."""
    ui, page, root = pins_ui, pins_ui["page"], pins_ui["root"]
    seed_archive(root)
    spread(root, count=60)  # the older rooms keep no message: their rows say when they were made
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    read_state(ui, page)
    show_more(page)
    pid, chat = "archive-490", 40490
    assert pid in shown_ids(page)[51:], shown_ids(page)  # beyond the feed
    created = registry.get_project(root, pid)["created_at"]
    words = page.evaluate(DAY_TIME, created)
    item, button = row(page, pid), row(page, pid).locator('.nav-project-row')
    page.mouse.move(ui["width"] - 1, 1)  # no hover: the keyboard owns this place
    item.evaluate("el => { el.scrollIntoView({block: 'center'}); el.kept = true; }")
    button.focus()
    first, y = page.evaluate(FIRST_IN_VIEW)
    time, place = item.locator('.nav-project-time').text_content(), shown_ids(page).index(pid)
    assert time, "a room with no message shows when it was made"
    expect()(button).to_have_attribute("title", re.compile(re.escape(f" · Created {words}") + "$"))
    sockets = len(ui["control"]["sockets"])
    say(root, chat, "First words", ts=created)  # in the very second its room was made
    assert room_messages.read(root)[0][chat] == created, "the same time: only what it is changes"
    with page.expect_response(is_page):
        read_state(ui, page)
    for name in ("title", "aria-label"):
        expect()(button).to_have_attribute(name, re.compile(re.escape(f" · Last message {words}") + "$"))
    assert len(ui["control"]["sockets"]) == sockets, "read for the moved revision, not a reconnect"
    assert item.evaluate("el => el.kept === true"), "the row keeps its node"
    assert item.locator('.nav-project-time').text_content() == time and shown_ids(page).index(pid) == place
    expect()(button).to_be_focused()
    assert page.evaluate(FIRST_IN_VIEW) == [first, pytest.approx(y, abs=1)]
    assert not reads_of(reads, "/api/chat/history"), "no history is read to say it"
    page.keyboard.press("Shift+F10")
    expect()(menu(page).locator('.project-row-menu-when')).to_have_text(f"Last message {words}")
    page.keyboard.press("Escape")
    expect()(menu(page)).to_have_count(0)


MOSCOW = ZoneInfo("Europe/Moscow")
TIMES = """(ids) => ids.map((id) => document.querySelector(
    `.nav-project-item[data-nav-project-id="${id}"] .nav-project-time`)?.textContent)"""


def said(at, now):
    """What a row says for a message at ``at`` read at ``now`` in Moscow (DESIGN §10 "Navigation"), in English."""
    at, now = at.astimezone(MOSCOW), now.astimezone(MOSCOW)
    days = (now.date() - at.date()).days
    return at.strftime("%H:%M") if days <= 0 else "Yesterday" if days == 1 else at.strftime("%a")


def test_midnight_under_an_open_window_turns_the_times_in_place(pins_ui):
    """T1 on the mounted list (owner 28.11): the times the calendar says (today's clock, Yesterday, a weekday) follow a
    day that changes under an open window at its next state read, with no read of history or of the complete list and
    no timer of their own; every row keeps its node and its place, the keyboard stays on its row and the place being
    read stays where it was."""
    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    seed_archive(root, count=80)
    # Saturday 28 November 2026, 23:40 in Moscow, then every two hours back to Wednesday, one feed row each.
    last = datetime(2026, 11, 28, 20, 40, tzinfo=timezone.utc)
    stamps = {f"archive-{79 - i:03}": last - timedelta(hours=2 * i) for i in range(48)}
    control["message_times"].update({pid: at.strftime("%Y-%m-%dT%H:%M:%SZ") for pid, at in stamps.items()})
    before, after = datetime(2026, 11, 28, 20, 50, tzinfo=timezone.utc), datetime(2026, 11, 28, 21, 0, 30, tzinfo=timezone.utc)
    page = ui["make_page"](timezone_id="Europe/Moscow", now=before.isoformat())
    reads, histories = [], {"sent": 0, "done": 0}
    page.on("request", lambda request: reads.append(request.url))
    for event, key in (("request", "sent"), ("requestfinished", "done"), ("requestfailed", "done")):
        page.on(event, lambda request, key=key: urlparse(request.url).path == '/api/chat/history'
                and histories.update({key: histories[key] + 1}))
    # Main's own opening read waits for a moment the page is idle (chat_preview.js waitForHydrationWindow): it comes
    # and is answered before the count below starts, so what the count sees is the day's change alone.
    read_state(ui, page)
    page.clock.run_for(5000)
    until(page, lambda: histories["done"] >= histories["sent"], rounds=400)
    times = lambda: page.evaluate(TIMES, list(stamps))  # noqa: E731
    until(page, lambda: times() == [said(at, before) for at in stamps.values()], rounds=400)
    assert {"23:40", "Yesterday", "Thu", "Wed"} <= set(times()), times()
    page.mouse.move(ui["width"] - 1, 1)  # no hover: the keyboard owns this place
    page.evaluate("() => { for (const el of document.querySelectorAll('#nav-projects-list > *')) el.kept = true; }")
    row(page, "archive-066").evaluate("el => el.scrollIntoView({block: 'start'})")
    focused = row(page, "archive-064").locator('.nav-project-row')
    focused.focus()
    ids, (first, y) = shown_ids(page), page.evaluate(FIRST_IN_VIEW)
    assert first not in ids[:3], (first, ids)  # the owner reads further down the list
    already = len(reads)
    page.clock.set_system_time(after)  # 00:00:30 on Sunday: the computer's clock passed midnight
    read_state(ui, page)
    until(page, lambda: times() == [said(at, after) for at in stamps.values()], rounds=400)
    assert "23:40" not in times() and {"Yesterday", "Fri", "Thu", "Wed"} <= set(times()), times()
    assert page.evaluate("() => [...document.querySelectorAll('#nav-projects-list > *')].every((el) => el.kept)")
    assert shown_ids(page) == ids
    expect()(focused).to_be_focused()
    assert page.evaluate(FIRST_IN_VIEW) == [first, pytest.approx(y, abs=1)]
    later = reads[already:]
    assert not reads_of(later, "/api/chat/history") and not reads_of(later, "/api/projects/page"), later


HEIGHTS = """() => Object.fromEntries([...document.querySelectorAll('#nav-projects-list > .nav-project-item')]
    .map((el) => [el.dataset.navProjectId, el.getBoundingClientRect().height]))"""
WORDS = "household budget and the plans for the winter garden with its shelves"


def test_midnight_under_an_open_find_keeps_the_place_being_read_while_found_rows_change_height(pins_ui, tmp_path):
    """A found name may take three lines (DESIGN §10), so a time that changes its width at midnight (23:40 becomes
    Yesterday, Yesterday a weekday) gives some names above the view a line more or less: the next state read rewrites
    the times in place and the first row in view stays where it was, with no read of history or of the complete list,
    the find's rows where they stand."""
    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    seed_archive(root, count=80)
    last = datetime(2026, 11, 28, 20, 40, tzinfo=timezone.utc)  # Saturday 23:40 in Moscow, then every two hours back
    stamps = {f"archive-{79 - i:03}": last - timedelta(hours=2 * i) for i in range(48)}
    # Names a letter longer row by row, from a short line to three: whatever the column's width, names of the rows
    # whose times change cross a line as their time grows or shrinks.
    path = root / "state/projects.json"
    data = json.loads(path.read_text())
    lengths = {pid: 20 + index for index, pid in enumerate(stamps)}
    for project in data["projects"]:
        if project["id"] in stamps:
            project["name"] = f"Found {project['id'][-3:]} · {WORDS}"[:lengths[project["id"]]].rstrip()
    path.write_text(json.dumps(data))
    # Each room's message through the one writer seam: the feed and the search say the same times. Its work
    # runs, so its line stands under its name and a name of one line more takes the row a line taller.
    date_history(root)
    for pid, at in stamps.items():
        say(root, room_of(root, pid), f"Message in {pid}", ts=at.isoformat())
    control["activities"] = [{"activity_id": f"work-{pid}", "project_id": pid, "chat_id": room_of(root, pid),
                              "kind": "managed_task", "phase": "working"} for pid in stamps]
    before, after = datetime(2026, 11, 28, 20, 50, tzinfo=timezone.utc), datetime(2026, 11, 28, 21, 0, 30, tzinfo=timezone.utc)
    page = ui["make_page"](timezone_id="Europe/Moscow", now=before.isoformat())
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    read_state(ui, page)
    page.locator('#primary-sidebar .nav-find-input').fill("found")
    expect()(page.locator('.nav-find-status')).to_have_text("48 projects found")
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(48)
    times = lambda: page.evaluate(TIMES, list(stamps))  # noqa: E731
    until(page, lambda: times() == [said(at, before) for at in stamps.values()], rounds=400)
    page.mouse.move(ui["width"] - 1, 1)  # no hover
    ids = shown_ids(page)
    row(page, ids[31]).evaluate("el => el.scrollIntoView({block: 'start'})")
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    first, y = page.evaluate(FIRST_IN_VIEW)
    tall = page.evaluate(HEIGHTS)
    evidence = producer_evidence_dir(tmp_path, "project-find-midnight", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    page.locator('#primary-sidebar').screenshot(path=str(evidence / f"before-{ui['tag']}.png"), animations="disabled")
    already = len(reads)
    page.clock.set_system_time(after)  # 00:00:30 on Sunday: the computer's clock passed midnight
    read_state(ui, page)
    until(page, lambda: times() == [said(at, after) for at in stamps.values()], rounds=400)
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    page.locator('#primary-sidebar').screenshot(path=str(evidence / f"after-{ui['tag']}.png"), animations="disabled")
    moved = [pid for pid, height in page.evaluate(HEIGHTS).items() if abs(height - tall[pid]) > 0.5]
    above = [pid for pid in moved if ids.index(pid) < ids.index(first)]
    assert above, ("the case needs a row above the view that took a line more or less", moved, first)
    assert shown_ids(page) == ids, "the find's rows stand where they were"
    assert page.evaluate(FIRST_IN_VIEW) == [first, pytest.approx(y, abs=1)], (above, first, y)
    later = reads[already:]
    assert not reads_of(later, "/api/chat/history") and not reads_of(later, "/api/projects/page"), later


# An artificial language for the menu's own words (no real translation, no generator): a memory that holds some
# templates and not others, so what the page asks it for is seen.
PSEUDO = {"language": "art-x-test", "english": False, "revision": 1, "entries": {
    "Actions for {name}": {"text": "Ačtïöñš fõr {name}"}, "Created {time}": {"text": "Çrëåtëð {time}"},
    "Last message {time}": {"text": "Läšt mëššåǧë {time}"}, "Rename…": {"text": "Rëñåmë…"}}}
MISSES = """async () => (await import('/static/modules/i18n.js')).pendingMisses()"""
MENU_FACTS = """() => { const menu = document.querySelector('body > .project-row-menu:not([data-leaving])');
    const body = menu?.querySelector(':scope > .ui-popup-body');
    // Its name as assistive technology reads it: the line it is labelled by.
    const name = menu && (document.getElementById(menu.getAttribute('aria-labelledby'))?.textContent
        ?? menu.getAttribute('aria-label'));
    return menu && {name, head: [...body.children].slice(0, 2).map((el) => el.textContent),
        when: [...menu.querySelectorAll('.project-row-menu-when')].map((el) => el.textContent).join(' | '),
        rename: menu.querySelector('[data-prm="rename"]').textContent, kept: menu.kept === true,
        focus: document.activeElement?.dataset.prm || ''}; }"""


def test_a_menu_open_in_a_find_says_a_first_message_in_place_in_the_interface_language(pins_ui, tmp_path):
    """A find shows a room beyond the feed that has no message yet: its name for readers and its menu, opened from the
    keyboard, say its time is its creation, in the interface language's words, the room's name and the day as they
    are. Its first message, stamped in its creation's very second, moves the revision the find reads by: the search
    runs again once, and the open menu says Last message in place, the keyboard still on its item, with no
    history read; work that starts then says its state at the menu's top, in place too. The page never asks its memory
    for a string holding the room's name or a day."""
    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    seed_archive(root)
    spread(root, count=60)  # the older rooms keep no message: their rows say when they were made
    control["i18n"] = PSEUDO
    page = ui["make_page"]()
    reads, asked = [], []
    page.on("request", lambda request: reads.append(request.url))
    page.on("request", lambda request: urlparse(request.url).path == "/api/ui/i18n/missing"
            and asked.extend(item["key"] for item in (request.post_data_json or {}).get("items", [])))
    pid, chat = "archive-490", 40490
    name = registry.get_project(root, pid)["name"]
    created = registry.get_project(root, pid)["created_at"]
    words = page.evaluate(DAY_TIME, created)  # English day words: this engine holds no calendar for the language
    pages = control["page_reads"]
    lists = len(pages)
    page.locator('#primary-sidebar .nav-find-input').fill("archive 490")
    item, button = row(page, pid), row(page, pid).locator('.nav-project-row')
    expect()(item).to_have_count(1)
    assert len(pages) == lists + 1 and pages[-1]["query"] == "archive 490"
    expect()(button).to_have_attribute("title", f"{name} · Çrëåtëð {words}")
    page.mouse.move(ui["width"] - 1, 1)  # no hover: the keyboard owns this place
    button.focus()
    settle(page)  # the column has brought the focused row into view: the menu opens where the row then stands
    page.keyboard.press("Shift+F10")
    expect()(menu(page)).to_have_count(1)
    menu(page).evaluate("el => { el.kept = true; }")
    assert page.evaluate(MENU_FACTS) == {"name": f"Ačtïöñš fõr {name} · Çrëåtëð {words}", "when": f"Çrëåtëð {words}",
                                         "head": [f"Çrëåtëð {words}", "Pin"], "rename": "Rëñåmë…", "kept": True,
                                         "focus": "pin"}
    evidence = producer_evidence_dir(tmp_path, "project-row-menu-first-message", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    page.screenshot(path=str(evidence / f"created-{ui['tag']}.png"), animations="disabled")
    say(root, chat, "First words", ts=created)  # in the very second its room was made
    with page.expect_response(is_page):
        read_state(ui, page)
    until(page, lambda: (page.evaluate(MENU_FACTS) or {}).get("when") == f"Läšt mëššåǧë {words}", rounds=3000)
    assert page.evaluate(MENU_FACTS) == {"name": f"Ačtïöñš fõr {name} · Läšt mëššåǧë {words}",
                                         "when": f"Läšt mëššåǧë {words}", "head": [f"Läšt mëššåǧë {words}", "Pin"],
                                         "rename": "Rëñåmë…", "kept": True, "focus": "pin"}, \
        "the same menu says it in place, its one line, the keyboard where it was"
    page.screenshot(path=str(evidence / f"last-message-{ui['tag']}.png"), animations="disabled")
    expect()(button).to_have_attribute("aria-label", f"{name} · Läšt mëššåǧë {words}")
    # Its work starts while the menu is open: an ordinary read (the revision stands, the list is not read again), and
    # the state's line comes at the menu's top in place.
    control["activities"] = [{"activity_id": "work-490", "project_id": pid, "chat_id": chat, "kind": "managed_task",
                              "phase": "working"}]
    read_state(ui, page)
    until(page, lambda: (page.evaluate(MENU_FACTS) or {}).get("head", [""])[0] == "Working", rounds=3000)
    assert page.evaluate(MENU_FACTS) == {"name": f"Ačtïöñš fõr {name} · Working · Läšt mëššåǧë {words}",
                                         "when": f"Läšt mëššåǧë {words}", "head": ["Working", f"Läšt mëššåǧë {words}"],
                                         "rename": "Rëñåmë…", "kept": True, "focus": "pin"}
    assert len(pages) == lists + 2
    assert not reads_of(reads, "/api/chat/history", chat_id=str(chat)), "no history is read to say it"
    page.keyboard.press("Escape")
    expect()(menu(page)).to_have_count(0)
    expect()(button).to_be_focused()
    asked += page.evaluate(MISSES)
    assert "Working folder…" in asked and "Actions for {name}" not in asked, sorted(set(asked))[:40]
    leaked = [key for key in asked if "490" in key or words in key]
    assert not leaked, ("the memory is asked for templates and chrome, never a room's name or a day", leaked)


# Where the list shows (under the column's pinned head in a short window): the row a reader sees first there, found by
# hit testing just below that edge, the first row shown whole and its top, and the edge.
SHOWN_FIRST = """() => {
    const head = document.querySelector('#primary-sidebar .sidebar-head').getBoundingClientRect();
    const list = document.getElementById('nav-projects-list').getBoundingClientRect();
    const edge = Math.max(head.bottom, list.top, 0);
    let row = null;
    for (let y = edge + 1; !row && y < edge + 16; y += 1) {
        row = document.elementFromPoint(list.left + list.width / 2, y)?.closest('#nav-projects-list > .nav-project-item');
    }
    const whole = [...document.querySelectorAll('#nav-projects-list > .nav-project-item')]
        .find((el) => el.getBoundingClientRect().top >= edge - 0.5);
    return {first: row?.dataset.navProjectId, whole: whole && [whole.dataset.navProjectId, whole.getBoundingClientRect().top],
            edge};
}"""
# Each found row's height with its time as ``words`` names it, measured and put back in one task (nothing paints it).
HEIGHT_WITH = """(words) => Object.fromEntries(Object.entries(words).map(([id, word]) => {
    const item = document.querySelector(`#nav-projects-list > .nav-project-item[data-nav-project-id="${id}"]`);
    const time = item.querySelector('.nav-project-time'), was = time.textContent;
    time.textContent = word;
    const height = item.getBoundingClientRect().height;
    time.textContent = was;
    return [id, height];
}))"""


# Where the head cuts the row whose time turns: its top a pixel above the window, the row under the head (round 2), or
# its foot alone shown under the head, 3 px of air and no words (round 3).
CUTS = {"hidden": "el => { document.getElementById('primary-sidebar').scrollTop += el.getBoundingClientRect().top + 1; }",
        "foot": """el => { const edge = document.querySelector('#primary-sidebar .sidebar-head').getBoundingClientRect().bottom;
            document.getElementById('primary-sidebar').scrollTop += el.getBoundingClientRect().bottom - edge - 3; }"""}
# What of a row shows under the edge, and where its words end, from the edge.
FOOT = """(el, edge) => ({shown: el.getBoundingClientRect().bottom - edge, words: Math.max(...[...el.querySelectorAll(
    '.nav-project-line1, .nav-project-line2')].map((line) => line.getBoundingClientRect().bottom)) - edge})"""


@pytest.mark.parametrize("cut", list(CUTS))
def test_midnight_in_a_short_windows_find_keeps_the_row_shown_under_the_pinned_head(pins_ui, tmp_path, cut):
    """A short window scrolls the whole column under its pinned head (style.css), so a row there may be hidden by the
    head while it is still inside the window. At midnight found rows above the first one shown whole take a line more
    or less, under the head or cut by it: the next state read keeps the row shown first at the head's foot, found by hit
    testing, and the first row shown whole where it was (round 2 at 1172×480: a hidden row held the place at y=-1 and
    the row being read moved 18 px; round 3: a row cut to the 3 px of air at its foot held it by its hidden top), with
    no read of history or of the complete list."""
    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    seed_archive(root, count=80)
    last = datetime(2026, 11, 28, 20, 40, tzinfo=timezone.utc)  # Saturday 23:40 in Moscow, then every two hours back
    stamps = {f"archive-{79 - i:03}": last - timedelta(hours=2 * i) for i in range(48)}
    path = root / "state/projects.json"
    data = json.loads(path.read_text())
    for index, project in enumerate(p for p in data["projects"] if p["id"] in stamps):
        project["name"] = f"Found {project['id'][-3:]} · {WORDS}"[:20 + index].rstrip()
    path.write_text(json.dumps(data))
    date_history(root)
    for pid, at in stamps.items():
        say(root, room_of(root, pid), f"Message in {pid}", ts=at.isoformat())
    control["activities"] = [{"activity_id": f"work-{pid}", "project_id": pid, "chat_id": room_of(root, pid),
                              "kind": "managed_task", "phase": "working"} for pid in stamps]
    before, after = datetime(2026, 11, 28, 20, 50, tzinfo=timezone.utc), datetime(2026, 11, 28, 21, 0, 30, tzinfo=timezone.utc)
    page = ui["make_page"](height=480, timezone_id="Europe/Moscow", now=before.isoformat())
    if ui["width"] >= 720:
        page.set_viewport_size({"width": 1172, "height": 480})
    reads = []
    page.on("request", lambda request: reads.append(request.url))
    read_state(ui, page)
    page.locator('#primary-sidebar .nav-find-input').fill("found")
    expect()(page.locator('.nav-find-status')).to_have_text("48 projects found")
    expect()(page.locator('#nav-projects-list > .nav-project-item')).to_have_count(48)
    times = lambda: page.evaluate(TIMES, list(stamps))  # noqa: E731
    until(page, lambda: times() == [said(at, before) for at in stamps.values()], rounds=400)
    page.mouse.move(ui["width"] - 1 if ui["width"] < 720 else 1171, 1)  # no hover
    assert page.evaluate("() => getComputedStyle(document.querySelector('#primary-sidebar .sidebar-head')).position") == "sticky"
    # A found row whose time turns at midnight and that takes a line more or less with it, hidden under the head: the
    # whole column scrolls until its top stands a pixel above the window, as the round's case had it.
    ids = shown_ids(page)
    tall = page.evaluate(HEIGHTS)
    turned = page.evaluate(HEIGHT_WITH, {pid: said(stamps[pid], after) for pid in ids})
    hidden = next(pid for pid in ids if abs(turned[pid] - tall[pid]) > 0.5)
    row(page, hidden).evaluate(CUTS[cut])
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    top_of = lambda pid: row(page, pid).evaluate("el => el.getBoundingClientRect().top")  # noqa: E731
    shown = page.evaluate(SHOWN_FIRST)
    if cut == "hidden":
        assert top_of(hidden) == pytest.approx(-1, abs=1) and shown["first"] != hidden and shown["edge"] > 40, (hidden, shown)
    else:  # the row hit first under the head shows only air: the next one holds the first words shown whole
        foot = row(page, hidden).evaluate(FOOT, shown["edge"])
        assert foot["shown"] == pytest.approx(3, abs=0.5) and foot["words"] <= 0 and shown["first"] == hidden, (foot, shown)
        assert shown["whole"][0] == ids[ids.index(hidden) + 1], (hidden, shown)
    above = ids[:ids.index(shown["whole"][0])]  # the rows over the first one shown whole: under the head or cut by it
    evidence = producer_evidence_dir(tmp_path, "project-find-midnight-short", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    page.screenshot(path=str(evidence / f"before-{ui['tag']}-{cut}.png"), animations="disabled")
    already = len(reads)
    page.clock.set_system_time(after)  # 00:00:30 on Sunday: the computer's clock passed midnight
    read_state(ui, page)
    until(page, lambda: times() == [said(at, after) for at in stamps.values()], rounds=400)
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    page.screenshot(path=str(evidence / f"after-{ui['tag']}-{cut}.png"), animations="disabled")
    heights = page.evaluate(HEIGHTS)
    now = page.evaluate(SHOWN_FIRST)
    (evidence / f"place-{ui['tag']}-{cut}.json").write_text(json.dumps({"row": hidden, "before": shown, "after": now,
        "height": [tall[hidden], heights[hidden]]}))
    assert abs(heights[hidden] - tall[hidden]) > 0.5, "the hidden row took a line more or less"
    moved = [pid for pid in above if abs(heights[pid] - tall[pid]) > 0.5]
    assert now["first"] == shown["first"], ("no other row comes first under the head", shown, now, moved)
    assert now["whole"][0] == shown["whole"][0] and now["whole"][1] == pytest.approx(shown["whole"][1], abs=1), \
        ("the first row shown whole stays where it was", shown, now, moved)
    assert shown_ids(page) == ids, "the find's rows stand where they were"
    later = reads[already:]
    assert not reads_of(later, "/api/chat/history") and not reads_of(later, "/api/projects/page"), later


# Two artificial languages and English for the menu's words (no real translation, no generator); the room is named
# with words one of them translates, so a name translated anywhere shows.
FIRST = {"language": "art-x-test", "english": False, "revision": 1, "entries": {
    "Pin": {"text": "Ṗïñ"}, "Rename…": {"text": "Rëñåmë…"}, "Working folder…": {"text": "Ẅöřķïñǧ ƒöłðëř…"},
    "Delete project…": {"text": "Ðëłëţë ṗřöĵëčţ…"}, "Actions for {name}": {"text": "Ačtïöñš fõr {name}"},
    "Last message {time}": {"text": "Läšt mëššåǧë {time}"}, "code:time.yesterday": {"text": "Ÿëšţëřðåÿ"},
    "New name for “{name}”:": {"text": "Ñëẅ ñåṁë ƒöř «{name}»:"}}}
SECOND = {"language": "art-x-other", "english": False, "revision": 2, "entries": {
    "Pin": {"text": "Ṕíń"}, "Rename…": {"text": "Ŕéńáḿé…"}, "Working folder…": {"text": "Ẃóŕḱíńǵ ƒóĺdéŕ…"},
    "Delete project…": {"text": "Déĺété ṕŕójéćt…"}, "Actions for {name}": {"text": "Áćtíóńś ƒóŕ {name}"},
    "Last message {time}": {"text": "Ĺáśt ḿéśśáǵé {time}"}, "code:time.yesterday": {"text": "Ýéśtéŕdáý"}}}
APPLY = """async (payload) => (await import('/static/modules/i18n.js')).applyPayload(payload)"""
OPEN_MENU = """() => { const menu = document.querySelector('body > .project-row-menu:not([data-leaving])');
    const row = document.querySelector('[data-project-id="newer"]');
    const item = (key) => menu.querySelector(`[data-prm="${key}"]`).textContent;
    const box = menu.getBoundingClientRect(), anchor = row.getBoundingClientRect();
    return {items: ['pin', 'rename', 'folder', 'delete'].map(item),
            when: menu.querySelector('.project-row-menu-when')?.textContent,
            name: document.getElementById(menu.getAttribute('aria-labelledby'))?.textContent ?? menu.getAttribute('aria-label'),
            kept: menu.kept === true, focus: document.activeElement === menu.focusedItem,
            inside: box.right <= innerWidth && box.bottom <= innerHeight, below: box.top >= anchor.bottom - 1,
            label: row.querySelector('.nav-row-label').textContent, time: row.querySelector('.nav-project-time').textContent,
            row: row.getAttribute('aria-label')}; }"""


def test_an_open_row_menu_and_its_row_say_a_new_interface_language_in_place(pins_ui, tmp_path):
    """Another interface language or dictionary (i18n.js applyPayload, where the gateway's frames end) arrives while a
    row's menu is open from the keyboard: its four actions, what its time is and its name are said again in place, the
    menu where its row is and the keyboard on the same item, and so are the row's time and name for readers; English
    again brings the English back. The room's name, here words the memory translates, is never translated, and the
    memory is asked for no string holding it."""
    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    registry.update_project(root, "newer", name="Pin")
    date_history(root)
    say(root, room_of(root, "newer"), "Words in the room", ts="2026-11-28T08:40:00+00:00")  # Saturday 11:40 in Moscow
    control["i18n"] = FIRST
    page = ui["make_page"](timezone_id="Europe/Moscow", now="2026-11-29T09:00:00+00:00")
    asked = []
    page.on("request", lambda request: urlparse(request.url).path == "/api/ui/i18n/missing"
            and asked.extend(item["key"] for item in (request.post_data_json or {}).get("items", [])))
    read_state(ui, page)
    button = row(page, "newer").locator('.nav-project-row')
    expect()(button).to_have_attribute("aria-label", "Pin · Läšt mëššåǧë Sat, Nov 28, 11:40")
    page.mouse.move(ui["width"] - 1, 1)  # no hover: the keyboard owns this place
    button.focus()
    settle(page)
    page.keyboard.press("Shift+F10")
    expect()(menu(page)).to_have_count(1)
    page.keyboard.press("ArrowDown")  # onto Rename…
    menu(page).evaluate("m => { m.kept = true; m.focusedItem = document.activeElement; }")
    words = page.evaluate(OPEN_MENU)
    assert words == {"items": ["Ṗïñ", "Rëñåmë…", "Ẅöřķïñǧ ƒöłðëř…", "Ðëłëţë ṗřöĵëčţ…"],
                     "when": "Läšt mëššåǧë Sat, Nov 28, 11:40", "name": "Ačtïöñš fõr Pin · Läšt mëššåǧë Sat, Nov 28, 11:40",
                     "kept": True, "focus": True, "inside": True, "below": True, "label": "Pin", "time": "Ÿëšţëřðåÿ",
                     "row": "Pin · Läšt mëššåǧë Sat, Nov 28, 11:40"}, words
    expect()(menu(page)).to_have_accessible_name("Ačtïöñš fõr Pin · Läšt mëššåǧë Sat, Nov 28, 11:40")
    evidence = producer_evidence_dir(tmp_path, "project-row-menu-language", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    page.screenshot(path=str(evidence / f"first-{ui['tag']}.png"), animations="disabled")
    page.evaluate(APPLY, SECOND)
    assert page.evaluate(OPEN_MENU) == {**words, "items": ["Ṕíń", "Ŕéńáḿé…", "Ẃóŕḱíńǵ ƒóĺdéŕ…", "Déĺété ṕŕójéćt…"],
                                        "when": "Ĺáśt ḿéśśáǵé Sat, Nov 28, 11:40", "time": "Ýéśtéŕdáý",
                                        "name": "Áćtíóńś ƒóŕ Pin · Ĺáśt ḿéśśáǵé Sat, Nov 28, 11:40",
                                        "row": "Pin · Ĺáśt ḿéśśáǵé Sat, Nov 28, 11:40"}, "in place, the keyboard where it was"
    page.screenshot(path=str(evidence / f"second-{ui['tag']}.png"), animations="disabled")
    page.evaluate(APPLY, {"language": "", "english": True, "revision": 3, "entries": {}})
    assert page.evaluate(OPEN_MENU) == {**words, "items": ["Pin", "Rename…", "Working folder…", "Delete project…"],
                                        "when": "Last message Sat, Nov 28, 11:40", "time": "Yesterday",
                                        "name": "Actions for Pin · Last message Sat, Nov 28, 11:40",
                                        "row": "Pin · Last message Sat, Nov 28, 11:40"}
    page.keyboard.press("Escape")
    expect()(menu(page)).to_have_count(0)
    expect()(button).to_be_focused()
    asked += page.evaluate(MISSES)
    assert not [key for key in asked if "Pin" in key and key not in ("Pin", "Unpin {name}", "Pin {name}")], asked


# The words a working row, its open menu and Ouroboros's card say for their state, in one interface language and
# another revision of its dictionary (the same room revision: nothing new is read), then English.
WORKING_FIRST = {"language": "art-x-test", "english": False, "revision": 1, "entries": {
    "code:task.chip.working": {"text": "Ẅöřķïñǧ"}, "code:project.kebab_title": {"text": "Ṗřöĵëčţ åčţïöñš"},
    "Actions for {name}": {"text": "Ačtïöñš fõr {name}"}, "Last message {time}": {"text": "Läšt mëššåǧë {time}"},
    "code:time.yesterday": {"text": "Ÿëšţëřðåÿ"}, "Rename…": {"text": "Rëñåmë…"}}}
WORKING_NEXT = {**WORKING_FIRST, "revision": 2, "entries": {**WORKING_FIRST["entries"],
    "code:task.chip.working": {"text": "Ẃóŕḱíńǵ"}, "code:project.kebab_title": {"text": "Ṕŕójéćt áćtíóńś"},
    "Rename…": {"text": "Ŕéńáḿé…"}, "Working folder…": {"text": "Ẃóŕḱíńǵ ƒóĺdéŕ…"}}}
STATE_WORDS = """() => { const menu = document.querySelector('body > .project-row-menu:not([data-leaving])');
    const row = document.querySelector('[data-project-id="newer"]'), main = document.querySelector('.nav-row-main');
    return {status: menu?.querySelector('.project-row-menu-status')?.textContent,
            name: menu && document.getElementById(menu.getAttribute('aria-labelledby'))?.textContent,
            item: document.activeElement?.dataset.prm || '', text: document.activeElement?.textContent || '',
            kept: menu?.kept === true, says: row.querySelector('.nav-project-says').textContent,
            row: row.getAttribute('aria-label'), title: row.title,
            kebab: row.parentElement.querySelector('.nav-project-kebab').title,
            main: main.querySelector('.nav-row-words').textContent}; }"""


def test_a_working_row_its_open_menu_and_mains_card_say_their_state_again_in_a_new_dictionary(pins_ui, tmp_path):
    """The state words a row, its open menu and Ouroboros's card compose (Working, from the server's census of the
    rooms) are said again in another dictionary of the same language and back in English with no state read: from the
    facts the page last read, in place, the menu still navigated by its keys and the ⋯ named anew."""
    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    registry.update_project(root, "newer", name="Pin")
    date_history(root)
    say(root, room_of(root, "newer"), "Words in the room", ts="2026-11-28T08:40:00+00:00")  # Saturday 11:40 in Moscow
    control["activities"] = [
        {"activity_id": "work-newer", "project_id": "newer", "chat_id": room_of(root, "newer"),
         "kind": "managed_task", "phase": "working"},
        {"activity_id": "main-work", "root_task_id": "main-work", "chat_id": 1, "kind": "direct_chat", "phase": "working"}]
    control["i18n"] = WORKING_FIRST
    page = ui["make_page"](timezone_id="Europe/Moscow", now="2026-11-29T09:00:00+00:00")
    states = []
    page.on("request", lambda request: urlparse(request.url).path == "/api/state" and states.append(request.url))
    read_state(ui, page)
    button = row(page, "newer").locator('.nav-project-row')
    expect()(button).to_have_attribute("aria-label", "Pin · Ẅöřķïñǧ · Läšt mëššåǧë Sat, Nov 28, 11:40")
    page.mouse.move(ui["width"] - 1, 1)  # no hover: the keyboard owns this place
    button.focus()
    settle(page)
    page.keyboard.press("Shift+F10")
    expect()(menu(page)).to_have_count(1)
    page.keyboard.press("ArrowDown")  # onto Rename…
    menu(page).evaluate("m => { m.kept = true; }")
    first = page.evaluate(STATE_WORDS)
    assert first == {"status": "Ẅöřķïñǧ", "name": "Ačtïöñš fõr Pin · Ẅöřķïñǧ · Läšt mëššåǧë Sat, Nov 28, 11:40",
                     "item": "rename", "text": "Rëñåmë…", "kept": True, "says": "Ẅöřķïñǧ",
                     "row": "Pin · Ẅöřķïñǧ · Läšt mëššåǧë Sat, Nov 28, 11:40",
                     "title": "Pin · Ẅöřķïñǧ · Läšt mëššåǧë Sat, Nov 28, 11:40", "kebab": "Ṗřöĵëčţ åčţïöñš",
                     "main": " · Ẅöřķïñǧ"}, first
    evidence = producer_evidence_dir(tmp_path, "project-row-state-words", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    page.screenshot(path=str(evidence / f"state-first-{ui['tag']}.png"), animations="disabled")
    read = len(states)
    page.evaluate(APPLY, WORKING_NEXT)  # the same language, its dictionary's next revision
    page.keyboard.press("ArrowDown")  # the menu's keys still move through it
    page.screenshot(path=str(evidence / f"state-next-{ui['tag']}.png"), animations="disabled")
    assert page.evaluate(STATE_WORDS) == {**first, "status": "Ẃóŕḱíńǵ", "item": "folder", "text": "Ẃóŕḱíńǵ ƒóĺdéŕ…",
                                          "name": "Ačtïöñš fõr Pin · Ẃóŕḱíńǵ · Läšt mëššåǧë Sat, Nov 28, 11:40",
                                          "says": "Ẃóŕḱíńǵ", "row": "Pin · Ẃóŕḱíńǵ · Läšt mëššåǧë Sat, Nov 28, 11:40",
                                          "title": "Pin · Ẃóŕḱíńǵ · Läšt mëššåǧë Sat, Nov 28, 11:40",
                                          "kebab": "Ṕŕójéćt áćtíóńś", "main": " · Ẃóŕḱíńǵ"}
    expect()(page.locator('.nav-row-main')).to_have_accessible_name(re.compile(r"Ẃóŕḱíńǵ$"))
    page.evaluate(APPLY, {"language": "", "english": True, "revision": 3, "entries": {}})
    page.keyboard.press("ArrowUp")
    assert page.evaluate(STATE_WORDS) == {"status": "Working", "name": "Actions for Pin · Working · Last message Sat, Nov 28, 11:40",
                                          "item": "rename", "text": "Rename…", "kept": True, "says": "Working",
                                          "row": "Pin · Working · Last message Sat, Nov 28, 11:40",
                                          "title": "Pin · Working · Last message Sat, Nov 28, 11:40",
                                          "kebab": "Project actions", "main": " · Working"}
    assert len(states) == read, ("said from what the page read, with no state read", states[read:])
    page.keyboard.press("Escape")
    expect()(menu(page)).to_have_count(0)
    expect()(button).to_be_focused()


DIALOG = """() => { const body = document.querySelector('.confirm-dialog .ui-modal-body > p');
    return body && {text: body.textContent, template: body.dataset.i18nFmt || '',
                    input: document.querySelector('.confirm-dialog [data-confirm-input]')?.value ?? null}; }"""


def test_a_rows_rename_and_delete_ask_the_memory_for_their_templates_never_the_rooms_name(pins_ui):
    """Rename… and Delete project… from a row's menu say the room's name inside their sentence: the memory is asked for
    the template, which it may translate, and the name stands in it as given; both are cancelled, so nothing is renamed
    or deleted."""
    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    registry.update_project(root, "newer", name="Garden notes 2026")
    control["i18n"] = FIRST
    page = ui["make_page"]()
    asked = []
    page.on("request", lambda request: urlparse(request.url).path == "/api/ui/i18n/missing"
            and asked.extend(item["key"] for item in (request.post_data_json or {}).get("items", [])))
    read_state(ui, page)
    button = row(page, "newer").locator('.nav-project-row')
    seen = {}
    for action in ("rename", "delete"):
        page.mouse.move(ui["width"] - 1, 1)
        button.focus()
        settle(page)
        page.keyboard.press("Shift+F10")
        expect()(menu(page)).to_have_count(1)
        menu(page).locator(f'[data-prm="{action}"]').click()
        expect()(page.locator('.confirm-dialog')).to_have_count(1)
        seen[action] = page.evaluate(DIALOG)
        page.keyboard.press("Escape")
        expect()(page.locator('.confirm-dialog')).to_have_count(0)
    assert seen["rename"] == {"text": "Ñëẅ ñåṁë ƒöř «Garden notes 2026»:", "template": "New name for “{name}”:",
                              "input": "Garden notes 2026"}, seen
    delete = "Delete “{name}”? Running work will be cancelled. The Project will be removed from the active UI; its id, " \
             "chat history, task bindings, memory, and working folder are preserved."
    assert seen["delete"] == {"text": delete.replace("{name}", "Garden notes 2026"), "template": delete, "input": None}, seen
    assert not [body for body in control["writes"] if body], ("cancelled: nothing renamed or deleted", control["writes"])
    asked += page.evaluate(MISSES)
    assert delete in asked, sorted(set(asked))[:40]
    assert not [key for key in asked if "Garden" in key], ("templates only, never the room's name", asked)


# The words of a row's Rename and Delete dialogs in the two artificial languages: titles the overlay says, and their
# sentences, whose templates the page fills with the room's name on the device.
DELETE_BODY = ("Delete “{name}”? Running work will be cancelled. The Project will be removed from the active UI; its id, "
               "chat history, task bindings, memory, and working folder are preserved.")
DIALOG_FIRST = {**FIRST, "entries": {**FIRST["entries"], "Rename project": {"text": "Rëñåmë ṗřöĵëčţ"},
                                     "Delete project": {"text": "Ðëłëţë ṗřöĵëčţ"}, DELETE_BODY: {"text": "Ðëłëţë «{name}»?"}}}
DIALOG_SECOND = {**SECOND, "entries": {**SECOND["entries"], "New name for “{name}”:": {"text": "Ńéẃ ńáḿé ƒóŕ «{name}»:"},
                                       "Rename project": {"text": "Ŕéńáḿé ṕŕójéćt"},
                                       "Delete project": {"text": "Déĺété ṕŕójéćt"}, DELETE_BODY: {"text": "Déĺété «{name}»?"}}}
KEEP_DIALOG = """() => { const dialog = document.querySelector('.confirm-dialog');
    dialog.kept = true; dialog.focused = document.activeElement; }"""
OPEN_DIALOG = """() => { const dialog = document.querySelector('.confirm-dialog');
    const body = dialog?.querySelector('[data-confirm-body]'), field = dialog?.querySelector('[data-confirm-input]');
    return dialog && {title: dialog.querySelector('#confirm-dialog-title').textContent, body: body.textContent,
                      template: body.dataset.i18nFmt || '', field: field && [field.value, field.selectionStart, field.selectionEnd],
                      kept: dialog.kept === true, focus: document.activeElement === dialog.focused}; }"""


def test_an_open_rename_or_delete_says_a_new_dictionary_in_place_keeping_what_was_typed_and_the_keyboard(pins_ui, tmp_path):
    """A row's Rename… and Delete project… are open from the keyboard when another interface language or dictionary
    arrives (i18n.js applyPayload, where the gateway's frame ends): the same dialog says its title and the sentence that
    names the room again in place, the sentence from its template filled on the device with the name as given, though
    the dictionaries translate those words; the field keeps what was typed, its selection and the keyboard, and so does
    Delete its focused button; English brings the English back. Both are cancelled: nothing is renamed or deleted, and
    the memory is asked for no string that holds the room's name."""
    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    registry.update_project(root, "newer", name="Pin")  # words both dictionaries translate: a translated name shows
    control["i18n"] = DIALOG_FIRST
    page = ui["make_page"]()
    asked = []
    page.on("request", lambda request: urlparse(request.url).path == "/api/ui/i18n/missing"
            and asked.extend(item["key"] for item in (request.post_data_json or {}).get("items", [])))
    read_state(ui, page)
    button = row(page, "newer").locator('.nav-project-row')
    evidence = producer_evidence_dir(tmp_path, "project-dialog-language", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    seen = {}
    for action, key in (("rename", "ArrowDown"), ("delete", "End")):
        page.mouse.move(ui["width"] - 1, 1)  # no hover: the keyboard owns this place
        button.focus()
        settle(page)
        page.keyboard.press("Shift+F10")
        expect()(menu(page)).to_have_count(1)
        page.keyboard.press(key)  # onto Rename… or Delete project…
        page.keyboard.press("Enter")
        expect()(page.locator('.confirm-dialog')).to_have_count(1)
        settle(page)  # the overlay says a new dialog's chrome at its first frame
        if action == "rename":
            field = page.locator('.confirm-dialog [data-confirm-input]')
            expect()(field).to_be_focused()
            field.evaluate("f => f.setSelectionRange(f.value.length, f.value.length)")  # after the name it selected
            page.keyboard.type(", renamed")
            field.evaluate("f => f.setSelectionRange(3, 11)")
        page.evaluate(KEEP_DIALOG)
        said = [page.evaluate(OPEN_DIALOG)]
        page.evaluate(APPLY, DIALOG_SECOND)
        said.append(page.evaluate(OPEN_DIALOG))
        page.screenshot(path=str(evidence / f"{action}-second-{ui['tag']}.png"), animations="disabled")
        page.evaluate(APPLY, {"language": "", "english": True, "revision": 3, "entries": {}})
        said.append(page.evaluate(OPEN_DIALOG))
        seen[action] = said
        page.keyboard.press("Escape")
        expect()(page.locator('.confirm-dialog')).to_have_count(0)
        page.evaluate(APPLY, DIALOG_FIRST)  # the next dialog opens in the first language, as this one did
    kept = {"kept": True, "focus": True}
    typed = {**kept, "field": ["Pin, renamed", 3, 11], "template": "New name for “{name}”:"}
    assert seen["rename"] == [{**typed, "title": "Rëñåmë ṗřöĵëčţ", "body": "Ñëẅ ñåṁë ƒöř «Pin»:"},
                              {**typed, "title": "Ŕéńáḿé ṕŕójéćt", "body": "Ńéẃ ńáḿé ƒóŕ «Pin»:"},
                              {**typed, "title": "Rename project", "body": "New name for “Pin”:"}], seen["rename"]
    asked_for = {**kept, "field": None, "template": DELETE_BODY}
    assert seen["delete"] == [{**asked_for, "title": "Ðëłëţë ṗřöĵëčţ", "body": "Ðëłëţë «Pin»?"},
                              {**asked_for, "title": "Déĺété ṕŕójéćt", "body": "Déĺété «Pin»?"},
                              {**asked_for, "title": "Delete project", "body": DELETE_BODY.replace("{name}", "Pin")}], \
        seen["delete"]
    assert not [body for body in control["writes"] if body], ("cancelled: nothing renamed or deleted", control["writes"])
    asked += page.evaluate(MISSES)
    assert not [key for key in asked if "Pin" in key and key not in ("Pin", "Unpin {name}", "Pin {name}")], asked
    (evidence / f"dialogs-{ui['tag']}.json").write_text(json.dumps(seen, ensure_ascii=False))


# What an open row menu says of its row and where its keyboard is.
MENU_NOW = """() => { const menu = document.querySelector('body > .project-row-menu:not([data-leaving])');
    return menu && {name: document.getElementById(menu.getAttribute('aria-labelledby'))?.textContent.split(' · ')[0],
                    kept: menu.kept === true, focus: document.activeElement === menu.focusedItem,
                    item: document.activeElement?.dataset.prm || '', text: document.activeElement?.textContent || ''}; }"""


def test_an_open_row_menu_says_a_name_another_window_gave_and_its_shown_command_acts_on_the_same_room(pins_ui, tmp_path):
    """A row's menu is open from the keyboard on Rename… when another window renames that room through its own menu:
    this window's next state read says the new name in the open menu's name and on the row, in place, the keyboard on
    the same item. Pressed, that item is the command it showed, for the same id: its dialog names the room as it is
    now and the name typed there is written to that room."""
    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    registry.update_project(root, "newer", name="Garden notes")
    page = ui["make_page"]()
    writes = []
    page.on("request", lambda request: request.method == "POST" and urlparse(request.url).path.startswith("/api/projects/")
            and not is_page(request) and writes.append([urlparse(request.url).path, request.post_data_json]))
    read_state(ui, page)

    def rename_from_menu(at, words):
        """Open the row's menu from the keyboard, onto Rename…; with ``words``, press it and rename the room so."""
        at.mouse.move(ui["width"] - 1, 1)
        row(at, "newer").locator('.nav-project-row').focus()
        settle(at)
        at.keyboard.press("Shift+F10")
        expect()(menu(at)).to_have_count(1)
        at.keyboard.press("ArrowDown")  # onto Rename…
        if words:
            at.keyboard.press("Enter")
            field = at.locator('.confirm-dialog [data-confirm-input]')
            expect()(field).to_be_focused()
            field.fill(words)
            at.keyboard.press("Enter")

    rename_from_menu(page, None)
    menu(page).evaluate("m => { m.kept = true; m.focusedItem = document.activeElement; }")
    assert page.evaluate(MENU_NOW) == {"name": "Actions for Garden notes", "kept": True, "focus": True,
                                       "item": "rename", "text": "Rename…"}
    other = ui["make_page"]()
    rename_from_menu(other, "Garden notes, winter")
    until(other, lambda: registry.get_project(root, "newer")["name"] == "Garden notes, winter")
    for socket in control["sockets"]:  # every page's socket stays alive while the clock jumps to the next poll
        socket.send(json.dumps({"type": "heartbeat"}))
    refresh(page)
    expect()(row(page, "newer").locator('.nav-row-label')).to_have_text("Garden notes, winter")
    assert page.evaluate(MENU_NOW) == {"name": "Actions for Garden notes, winter", "kept": True, "focus": True,
                                       "item": "rename", "text": "Rename…"}, "the same menu, the same item, its row's name"
    evidence = producer_evidence_dir(tmp_path, "project-menu-renamed-elsewhere", env="OUROBOROS_BROWSER_EVIDENCE_OUT")
    page.screenshot(path=str(evidence / f"menu-{ui['tag']}.png"), animations="disabled")
    page.keyboard.press("Enter")
    expect()(page.locator('.confirm-dialog')).to_have_count(1)
    assert page.evaluate(DIALOG) == {"text": "New name for “Garden notes, winter”:", "template": "New name for “{name}”:",
                                     "input": "Garden notes, winter"}
    page.locator('.confirm-dialog [data-confirm-input]').fill("Garden notes, spring")
    page.keyboard.press("Enter")
    until(page, lambda: registry.get_project(root, "newer")["name"] == "Garden notes, spring")
    assert writes == [["/api/projects/newer/update", {"name": "Garden notes, spring"}]], writes


def test_rename_can_adopt_the_shown_fallback_without_resending_an_ordinary_name(pins_ui):
    from ouroboros.project_admission import named_project_view

    ui, root, control = pins_ui, pins_ui["root"], pins_ui["control"]
    title = ("Планы для сада и яблоневого участка " * 3).strip()
    pid = named_project_view(root, title)["project_id"]
    registry.create_project(root, pid, name=title, chosen_from=title, origin="owner_ui")
    display = title[:79].rstrip() + "…"
    page = ui["make_page"]()
    read_state(ui, page)
    expect()(row(page, pid).locator('.nav-row-label')).to_have_text(display)

    def confirm_display():
        row(page, pid).locator('.nav-project-row').focus()
        settle(page)
        page.keyboard.press("Shift+F10")
        expect()(menu(page)).to_have_count(1)
        page.keyboard.press("ArrowDown")
        page.keyboard.press("Enter")
        expect()(page.locator('.confirm-dialog [data-confirm-input]')).to_have_value(display)
        page.keyboard.press("Enter")
        expect()(page.locator('.confirm-dialog')).to_have_count(0)

    confirm_display()
    until(page, lambda: not registry.get_project(root, pid)["name_is_fallback"])
    assert "name_key" not in registry.get_project(root, pid)
    assert named_project_view(root, title)["project"] is None
    read_state(ui, page)
    confirm_display()
    settle(page)
    assert control["writes"] == [{"name": display}]
