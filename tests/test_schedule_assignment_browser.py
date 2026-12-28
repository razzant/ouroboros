"""A real Activity journey over disposable future schedules; no occurrence is due."""
from __future__ import annotations

import datetime
import json
import os

import pytest

from ouroboros.test_evidence import diagnostic_directory
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data


@pytest.mark.ui_browser
@pytest.mark.parametrize(("engine", "width", "height"), [("chromium", 1050, 679), ("webkit", 390, 844)])
def test_activity_assigns_future_runs_only_after_separate_confirmation(direct_server_with_data, engine, width, height):
    from playwright.sync_api import expect, sync_playwright

    from ouroboros.dialogue_provenance import LINK_KEY, recorded_author

    fixture = direct_server_with_data
    root, url = fixture["data_dir"], fixture["url"]
    fixture["stop_server"]()
    state_path = root / "state" / "state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    future = datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=1)
    state.update(bg_consciousness_enabled=False, consciousness_next_wake_at=future.timestamp())
    state_path.write_text(json.dumps(state), encoding="utf-8")
    trigger = {"type": "once", "run_at": future.isoformat()}
    origin = {"work_kind": "consciousness", "initiator": "consciousness"}
    demo = {"name": "My weekly review of unresolved work and notes for the next handoff", "id": "review-demo",
            "kind": "task", "enabled": True, "trigger": trigger,
            "task": {"text": "Read the completed reviews and note the next question to investigate."},
            "writer_kind": "consciousness", "assignment_writer_recorded": True, "writer_origin": origin}
    older = {"name": "Water the plants", "id": "older-note", "kind": "notify", "enabled": True,
             "trigger": trigger, "notification": {"text": "Water the plants before noon."},
             "writer_kind": "consciousness", "writer_origin": origin}
    own = {**demo, "id": "index-demo", "name": "Index the archived reviews"}
    related = {**demo, "id": "related-review", "name": "Continue the weekly review",
               "relation": "related", "continuation_of": "previous-review"}
    peer = {"id": "linked-index", "name": "Prepare the index for the linked review", "kind": "task",
            "enabled": True, "trigger": trigger, "task": {"text": "Prepare a figure index"}, "writer_kind": "owner",
            "writer_origin": {"work_kind": "owner", "peer_letter": {"place_id": "place-1", "letter_id": "letter-1"},
                              "letter_author": recorded_author("Linked reviewer", basis=LINK_KEY, key_id="link-1")}}
    # Old letter writers recorded the link before assignment_writer_recorded existed.
    (state_path.parent / "scheduled_tasks.json").write_text(
        json.dumps({"schema_version": 1, "tasks": [demo, older, own, related, peer]}), encoding="utf-8")
    fixture["start_server"]()
    shots = diagnostic_directory(root.parent, "schedule-assignment", publish=True)
    with sync_playwright() as pw:
        chrome = (os.environ.get("OUROBOROS_TEST_CHROME") or None) if engine == "chromium" else None
        browser = getattr(pw, engine).launch(executable_path=chrome)
        try:
            phone = width < 400
            page = browser.new_page(viewport={"width": width, "height": height}, has_touch=phone)
            page.goto(url, wait_until="domcontentloaded")
            if phone:
                page.click('[data-mobile-nav-toggle]')
            page.click('[data-nav-page="dashboard"]')
            page.click('[data-dashboard-tab="activity"]')
            row = page.locator('.activity-schedule').filter(has_text=demo["name"])
            take = row.get_by_role("button", name="Make it my assignment", exact=True)
            expect(row).to_contain_text("until Consciousness is on")
            row.get_by_role("button", name="Disable", exact=True).click()
            row.get_by_role("button", name="Enable", exact=True).click()
            expect(row).to_contain_text("until Consciousness is on")
            take.click()
            dialog = page.locator('[role="dialog"]:not(#place-window):visible')
            expect(dialog).to_contain_text(f'Future runs of “{demo["name"]}” become your assignment.')
            expect(dialog).to_contain_text("no longer wait for Consciousness to be on or use its autonomy setting and daily allowance")
            expect(dialog).to_contain_text("Other holds, saved work limits and runs already admitted stay as they are.")
            page.screenshot(path=str(shots / f"{engine}-confirm.png"), animations="disabled")
            dialog.get_by_role("button", name="Cancel", exact=True).click()
            expect(row).to_contain_text("until Consciousness is on")

            related_row = page.locator('.activity-schedule').filter(has_text=related["name"])
            related_row.get_by_role("button", name="Make it my assignment", exact=True).click()
            expect(dialog).to_contain_text(f'Future runs of “{related["name"]}” become your assignment.')
            expect(dialog).to_contain_text("Other holds, saved work limits and runs already admitted stay as they are.")
            expect(dialog).not_to_contain_text("limit on concurrent own tasks")
            page.screenshot(path=shots / f"{engine}-confirm-related.png", animations="disabled")
            dialog.get_by_role("button", name="Cancel", exact=True).click()

            older_row = page.locator('.activity-schedule').filter(has_text=older["name"])
            older_row.get_by_role("button", name="Make it my assignment", exact=True).click()
            expect(dialog).to_contain_text(f'Future reminders from “{older["name"]}” become your assignment.')
            expect(dialog).to_contain_text("It stays a reminder and starts no task.")
            expect(dialog).not_to_contain_text("wait for Consciousness")
            page.screenshot(path=str(shots / f"{engine}-confirm-older-note.png"), animations="disabled")
            dialog.get_by_role("button", name="Cancel", exact=True).click()

            take.click()
            with page.expect_response(lambda r: r.url.endswith("/api/schedules/review-demo/action")
                                      and r.request.method == "POST") as changed:
                dialog.get_by_role("button", name="Make it my assignment", exact=True).click()
            assert changed.value.json()["ok"] is True
            expect(take).to_have_count(0)
            expect(row).not_to_contain_text("until Consciousness is on")
            row.get_by_text("Details", exact=True).click()
            expect(row.get_by_text("Your assignment", exact=False)).to_be_visible()
            expect(row.locator(".activity-sub").first).to_contain_text(" · active")
            row.screenshot(path=shots / f"{engine}-owner-off.png", animations="disabled")

            peer_row = page.locator('.activity-schedule').filter(has_text=peer["name"])
            peer_row.get_by_text("Details", exact=True).click()
            expect(peer_row.get_by_text("Assignment from a linked Ouroboros", exact=False)).to_be_visible()
            expect(peer_row.locator(".activity-sub").first).to_contain_text(" · active")
            expect(peer_row).not_to_contain_text("until Consciousness is on")
            peer_row.screenshot(path=shots / f"{engine}-linked-off.png", animations="disabled")
            peer_row.get_by_role("button", name="Make it my assignment", exact=True).click()
            expect(dialog).to_contain_text(f'Future runs of “{peer["name"]}” become your assignment.')
            expect(dialog).to_contain_text("The linked letter, its limits and the existing Safety checks for Ouroboros’s own life stay in place.")
            expect(dialog).to_contain_text("Other holds and runs already admitted stay as they are.")
            expect(dialog).not_to_contain_text("your Safety settings for assigned work")
            page.screenshot(path=shots / f"{engine}-confirm-linked.png", animations="disabled")
            dialog.get_by_role("button", name="Cancel", exact=True).click()
            expect(peer_row.get_by_role("button", name="Make it my assignment", exact=True)).to_be_visible()

            switch = page.locator('[data-act="bg-toggle"]')
            card = page.locator(".activity-schedule").filter(has=page.locator('[data-id="index-demo"]'))
            line = card.locator(".activity-sub").first
            for mode, status, wait in (("off", "waiting", "off"), ("on", "active", None)):
                if mode == "on":
                    switch.click()
                expect(switch).to_have_attribute("data-enabled", "1" if mode == "on" else "0")
                expect(line).to_contain_text("Ouroboros's task")
                expect(line).to_contain_text(" · " + status)
                if wait:
                    expect(line).to_contain_text("until Consciousness is on")
                else:
                    expect(line).not_to_contain_text("until Consciousness is on")

                response = page.request.get(url + "/api/schedules")
                assert response.ok
                tasks = {task["id"]: task for task in response.json()["tasks"]}
                own_view, owner_view = tasks[own["id"]], tasks[demo["id"]]
                assert (own_view["author"], own_view["status"], own_view.get("own_time_wait")) == ("own", status, wait)
                assert (owner_view["author"], owner_view["status"]) == ("owner", "active")
                assert owner_view.get("own_time_wait") is None
                card.screenshot(path=shots / f"{engine}-own-{mode}.png", animations="disabled")

            print(f"SCHEDULE_ASSIGNMENT_SCREENSHOTS {shots}")
        finally:
            browser.close()
