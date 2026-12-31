"""Activity labels the schedule's clock and keeps the exact instants (#1320).

A browser in Asia/Tokyo sends its IANA zone in the chat frame. Activity shows instants
in the named schedule zone, or in Tokyo time when no zone is named. An end keeps the
server's exact text in its datetime and title. Screenshots are evidence for inspection.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

_CAPTURE_FRAMES = """() => {
    window.__sentFrames = [];
    const nativeSend = WebSocket.prototype.send;
    WebSocket.prototype.send = function (data) {
        try { window.__sentFrames.push(JSON.parse(data)); } catch (_error) { /* not JSON */ }
        return nativeSend.call(this, data);
    };
}"""


@pytest.mark.ui_browser
def test_activity_schedules_render_in_the_viewer_zone_with_utc_beside(direct_server_with_data):
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", direct_server_with_data["data_dir"].parent))
    evidence.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            context = browser.new_context(timezone_id="Asia/Tokyo", locale="en-GB",
                                          viewport={"width": 1440, "height": 900})
            page = context.new_page()
            page.add_init_script(f"({_CAPTURE_FRAMES})()")
            for body in (
                {"id": "tz-once", "name": "Release reminder", "trigger": {"type": "once",
                 "run_at": "2027-01-15T09:00:00Z"}, "task": {"type": "task", "text": "remind"}},
                {"id": "tz-cron", "name": "Morning digest", "timezone": "Europe/Moscow", "until": "2099-01-15T06:30:00Z",
                 "trigger": {"type": "cron", "expr": "0 9 * * *"}, "task": {"type": "task", "text": "digest"}},
            ):
                response = page.request.post(url + "/api/schedules", data=json.dumps(body),
                                             headers={"Content-Type": "application/json"})
                assert response.ok, response.text()
            page.goto(url, wait_until="domcontentloaded")
            page.fill("#chat-input", "Respond with exactly OK")
            page.click("#chat-send")
            page.wait_for_function("() => window.__sentFrames.some(f => f.type === 'chat')")
            frame = page.evaluate("() => window.__sentFrames.find(f => f.type === 'chat')")
            assert frame["client_surface"]["timezone"] == "Asia/Tokyo"
            page.click('[data-nav-page="dashboard"]')
            page.click('[data-dashboard-tab="activity"]')
            section = page.locator('[data-activity-section="schedules"]')
            section.locator("time").first.wait_for(state="visible")
            text = section.inner_text()
            once = section.locator('time[datetime="2027-01-15T09:00:00Z"]').first
            assert once.get_attribute("title") == "2027-01-15T09:00:00Z"
            # 09:00 UTC is 18:00 in Tokyo, the viewer's own zone, so the row names none.
            assert "Task · Once on 15 Jan at 18:00 · active" in text, text
            # A cron row says its cadence, end and next run in its own zone, named; 09:00 in Moscow is 06:00 UTC. The
            # cron code and the zone are the row's Details.
            assert re.search(r"Task · Daily at 09:00 \(Europe/Moscow\) · until 15 Jan 2099 at 09:30 · next \d{1,2} \w{3} at 09:00"
                             " · active", text), text
            digest = section.locator(".activity-schedule", has_text="Morning digest")
            # The end keeps the server's own normalized text (not a re-rounded Date) in its attributes.
            ended = digest.locator(".activity-sub time").first
            listed = page.request.get(url + "/api/schedules").json()["tasks"]
            assert ended.get_attribute("datetime") == next(r for r in listed if r["id"] == "tz-cron")["until"] \
                == "2099-01-15T06:30:00+00:00"
            assert ended.get_attribute("title") == ended.get_attribute("datetime")
            following = digest.locator(".activity-sub time").nth(1)
            assert re.fullmatch(r"\d{4}-\d\d-\d\dT06:00:00Z", following.get_attribute("datetime") or ""), text
            assert following.get_attribute("title") == following.get_attribute("datetime")
            digest.locator("details.activity-details > summary").click()
            facts = digest.locator(".activity-facts").inner_text()
            assert "cron 0 9 * * *" in facts and "time zone Europe/Moscow" in facts, facts
            shot = evidence / "activity-timezone-tokyo.png"
            section.scroll_into_view_if_needed()
            page.screenshot(path=str(shot), full_page=True)
            print(f"ACTIVITY_TIMEZONE_SCREENSHOT {shot}")
        finally:
            browser.close()


_FRAME_METRICS = """() => [...document.querySelectorAll('[data-activity-section="schedules"] .activity-schedule')].map(row => {
    const r = row.getBoundingClientRect(), sub = row.querySelector('.activity-sub');
    return {id: row.dataset.rowKey, right: r.right, viewport: innerWidth, overflow: sub.scrollWidth > sub.clientWidth + 1,
            text: sub.innerText};
})"""


def _seed_bounded_schedule_history(root):
    # The owner API creates tasks, so seed a host-authored note and already-expired task states before the fake server boots.
    # Keep this fixture inside ordinary retention: the live supervisor prunes older finished rows.
    from ouroboros.task_results import write_task_result
    from supervisor.followup_policy import _hold_id

    just_ended = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=20)).replace(microsecond=0).isoformat()
    expired = {"timezone": "Europe/Moscow", "enabled": False, "until": just_ended,
               "trigger": {"type": "cron", "expr": "0 * * * *"}, "task": {"type": "task", "text": "Fictional check"}}
    # A saved Stop and its observed control coexist with an ended schedule. The live list projects both.
    origin = "fictional-report-root"
    billing = {"billing_group_id": origin, "billing_group_limit_usd": 10.0,
               "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "fictional"}
    stop = {"control_id": "fictional-stop", "source": "http_single", "requested_at": just_ended}
    write_task_result(root, origin, "cancelled", root_task_id=origin, followup_stop=stop, billing_group=billing)
    held = {**expired, "id": "end-held", "name": "Finished check with a hold", "kind": "task", "source": "task_followup",
            "followup_origin": {"task_id": origin, "root_task_id": origin},
            "followup_relation": {"kind": "related", "billing_group": billing, "revision": "fictional"}}
    controls = {f"stop:{origin}": stop["control_id"]}
    withdrawn = {**expired, "id": "end-withdrawn", "name": "Withdrawn hourly check",
                 "delete_requested_at": dt.datetime.now(dt.timezone.utc).isoformat(), "delete_requested_by": "owner:test",
                 "delete_reason": "Fictional withdrawal"}
    held_stale = {**held, "id": "end-held-stale", "name": "Finished held check edited in a second window"}
    for row in (held, held_stale):
        row["followup_hold"] = {"hold_id": _hold_id(row, controls), "reason": "origin_stopped", "controls": controls}
    rows = [
        {"id": "end-note", "name": "Fictional water break", "kind": "notify", "enabled": True,  # the persisted spelling
         "trigger": {"type": "cron", "expr": "*/5 * * * *"},
         "notification": {"text": "Take a water break", "chat_id": 1},
         "until": "2099-01-15T06:30:30.250000+00:00", "next_run_at": "2099-01-15T06:25:00+00:00"},
        {**expired, "id": "end-over", "name": "Finished hourly check"},
        withdrawn, {**withdrawn, "id": "end-withdrawn-stale", "name": "Withdrawn check edited in a second window"},
        held, held_stale,
    ]
    state = root / "state"
    state.mkdir(exist_ok=True)
    (state / "scheduled_tasks.json").write_text(json.dumps({"schema_version": 1, "tasks": rows}), encoding="utf-8")


@pytest.mark.ui_browser
@pytest.mark.parametrize("direct_server_with_data", [_seed_bounded_schedule_history], indirect=True)
def test_activity_schedule_ends_keep_the_exact_boundary_in_the_schedule_zone(direct_server_with_data):
    """Bounded, endless and ended recurring rows over the real server and the real SPA (fictional fixtures).

    The end is an exclusive boundary, so a row says its seconds and the server's fractional digits, keeps the server's
    exact text in `datetime`/`title`, and names the year it has in the zone it is displayed in (Moscow), whatever zone
    the viewer is in (Tokyo). A seeded server-time note labels which clock supplies each time. Finished and withdrawn
    rows come from the real API, including a saved Stop on an ended row. Berlin's repeated autumn hour names its
    offset. The last frame restores an expired withdrawal into history. Frames at desk and phone widths in both themes.
    """
    from playwright.sync_api import expect, sync_playwright

    url = direct_server_with_data["url"]
    evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", direct_server_with_data["data_dir"].parent)) / "schedule-ends"
    evidence.mkdir(parents=True, exist_ok=True)
    engine_name = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    now = dt.datetime.now(dt.timezone.utc)
    year = now.astimezone(ZoneInfo("Europe/Moscow")).year
    this_year_end = dt.datetime(year, 12, 31, 20, 59, 59, 750000, tzinfo=dt.timezone.utc)
    # (id, name, cron, until, what the row says after "until", what the end's time element carries when it differs)
    rows = [
        ("end-minute", "Status report to the team", "*/5 * * * *", "2099-01-15T06:30:00Z", "15 Jan 2099 at 09:30"),
        ("end-seconds", "Probe of the staging page", "* * * * *", "2099-01-15T06:30:30Z", "15 Jan 2099 at 09:30:30"),
        ("end-fraction", "Refresh the demo counters", "*/5 * * * *", "2099-01-15T06:30:00.250000Z",
         "15 Jan 2099 at 09:30:00.25"),
        ("end-new-year", "Late night summary", "0 * * * *", "2099-12-31T21:30:00.500000Z", "1 Jan 2100 at 00:30:00.5"),
    ]
    if now < this_year_end - dt.timedelta(days=1):  # the end after the next run; else this row cannot be created
        rows.append(("end-this-year", "Year end reminder run", "0 * * * *", this_year_end.isoformat().replace("+00:00", "Z"),
                     "31 Dec at 23:59:59.75"))
    endless = ("end-none", "Hourly check without an end", "0 * * * *")
    # Berlin puts its clock back on 25 Oct 2099: both ends read 02:30 there and only the offset tells them apart.
    zones = {"end-first-0230": "Europe/Berlin", "end-second-0230": "Europe/Berlin"}
    rows += [("end-first-0230", "Night check before the change", "0 * * * *", "2099-10-25T00:30:00Z",
              "25 Oct 2099 at 02:30 (UTC+2)"),
             ("end-second-0230", "Night check after the change", "0 * * * *", "2099-10-25T01:30:00Z",
              "25 Oct 2099 at 02:30 (UTC+1)")]
    with sync_playwright() as pw:
        browser = getattr(pw, engine_name).launch()
        try:
            setup = browser.new_context(timezone_id="Asia/Tokyo", locale="en-GB")
            for schedule_id, name, expr, *rest in [*rows, endless]:
                body = {"id": schedule_id, "name": name, "timezone": zones.get(schedule_id, "Europe/Moscow"),
                        "trigger": {"type": "cron", "expr": expr}, "task": {"type": "task", "text": f"{name}, fictional"}}
                if rest:
                    body["until"] = rest[0]
                response = setup.request.post(url + "/api/schedules", data=json.dumps(body),
                                              headers={"Content-Type": "application/json"})
                assert response.ok, response.text()
            listed = {r["id"]: r for r in setup.request.get(url + "/api/schedules").json()["tasks"]}
            setup.close()
            assert "until" not in listed["end-none"], listed["end-none"]
            # The scheduler keeps fractions of a second in its normalized text; the row can only show what it is given.
            assert listed["end-fraction"]["until"] == "2099-01-15T06:30:00.250000+00:00", listed["end-fraction"]
            assert listed["end-note"]["kind"] == "note" and listed["end-note"]["timezone"] == ""  # stored «notify»
            assert listed.get("end-over", {}).get("status") == "consumed", listed.get("end-over")
            assert listed["end-withdrawn"]["withdrawal"]["restorable"] is True
            assert listed["end-withdrawn"]["withdrawal"]["ended"] is True
            held_state = listed["end-held"]
            assert held_state["status"] == "consumed" and held_state["hold_persisted"] is True, held_state
            hold_id = held_state["followup_hold"]["hold_id"]

            for theme in ("dark", "light"):
                for width, height in ((1100, 750), (390, 844)):
                    context = browser.new_context(timezone_id="Asia/Tokyo", locale="en-GB", color_scheme=theme,
                                                  viewport={"width": width, "height": height}, device_scale_factor=2)
                    page = context.new_page()
                    page.goto(url, wait_until="domcontentloaded")
                    if width < 980:
                        page.locator(".page.active [data-mobile-nav-toggle]").click()
                        page.wait_for_selector("#primary-sidebar.open")
                    page.click('#primary-sidebar [data-nav-page="dashboard"]')
                    page.click('[data-dashboard-tab="activity"]')
                    section = page.locator('[data-activity-section="schedules"]')
                    section.locator(".activity-schedule").first.wait_for(state="visible")
                    for schedule_id, _name, _expr, _until, words in rows:
                        row = section.locator(f'[data-row-key="schedule:{schedule_id}"]')
                        sub = row.locator(".activity-sub").first.inner_text()
                        assert re.search(rf"until {re.escape(words)} · next ", sub), (schedule_id, sub)
                        stamp = row.locator(".activity-sub time").first
                        assert stamp.get_attribute("datetime") == listed[schedule_id]["until"], schedule_id
                        assert stamp.get_attribute("title") == stamp.get_attribute("datetime")
                    assert section.locator('[data-row-key="schedule:end-none"] .activity-sub').first.inner_text().count(" · no end · next ") == 1
                    note = section.locator('[data-row-key="schedule:end-note"]')
                    expect(note.locator(".activity-sub").first).to_have_text(
                        "Reminder · Every 5 minutes (server time) · until 15 Jan 2099 at 15:30:30.25 (your time)"
                        " · next 15 Jan at 15:25 (your time) · active")
                    note_times = ("2099-01-15T06:30:30.250000+00:00", "2099-01-15T06:25:00Z")
                    for index, exact in enumerate(note_times):
                        stamp = note.locator(".activity-sub time").nth(index)
                        assert stamp.get_attribute("datetime") == exact == stamp.get_attribute("title")
                    expect(note.get_by_role("button", name="Disable", exact=True)).to_be_visible()
                    history = section.locator("[data-activity-history]")
                    history.locator(":scope > summary").click()
                    over = history.locator('[data-row-key="schedule:end-over"]')
                    over.wait_for(state="visible")
                    expect(over.locator(".activity-sub")).to_contain_text(" · until ")
                    stamp = over.locator(".activity-sub time")
                    expect(stamp).to_have_count(1)
                    assert stamp.get_attribute("datetime") == listed["end-over"]["until"] == stamp.get_attribute("title")
                    assert over.inner_text().count("ended") == 1
                    expect(over.locator(".activity-tag")).to_have_text("ended · history")
                    assert over.locator('[data-act="schedule-toggle"]').count() == 0, "a finished series has nothing to press back"
                    held_row = history.locator('[data-row-key="schedule:end-held"]')
                    expect(held_row.locator(".activity-sub").first).to_contain_text(  # said before any press
                        "· ended · Original work stopped or restarted · releasing the hold starts no new runs")
                    assert held_row.inner_text().count("ended") == 1
                    hold_button = held_row.get_by_role("button", name="Restore hold", exact=True)
                    expect(hold_button).to_have_attribute("data-hold-id", hold_id)
                    expect(held_row.locator('[data-act="schedule-toggle"]')).to_have_count(1)
                    expect(hold_button).to_be_visible()
                    withdrawn = history.locator('[data-row-key="schedule:end-withdrawn"]')
                    restore = withdrawn.get_by_role("button", name="Restore to Finished", exact=True)
                    expect(restore).to_be_visible()
                    expect(withdrawn.locator(".activity-sub").first).to_contain_text("withdrawn · ended")
                    frame = page.evaluate(_FRAME_METRICS)
                    for item in frame:
                        assert item["right"] <= item["viewport"] + 0.5 and not item["overflow"], item
                    section.scroll_into_view_if_needed()
                    shot = evidence / f"{engine_name}-{theme}-{width}x{height}-schedules.png"
                    page.screenshot(path=str(shot))
                    section.screenshot(path=str(evidence / f"{engine_name}-{theme}-{width}-schedules-section@2x.png"))
                    (evidence / f"{engine_name}-{theme}-{width}-frame.json").write_text(json.dumps(frame, indent=2), encoding="utf-8")
                    print(f"ACTIVITY_SCHEDULE_ENDS_SCREENSHOT {shot}")
                    if (theme, width) == ("light", 390):  # mutate only after all four frames recorded the Restore offer
                        with page.expect_response(lambda response: response.url.endswith("/api/schedules/end-withdrawn/action")
                                                  and response.request.method == "POST") as restored:
                            restore.click()
                        result = restored.value.json()
                        assert restored.value.request.post_data_json["history_only"] is True
                        assert result["ok"] is True and result["changed"] is True, result
                        expect(withdrawn.locator(".activity-tag")).to_have_text("ended · history")
                        expect(withdrawn.locator('[data-act="schedule-toggle"]')).to_have_count(0)
                        after = next(r for r in page.request.get(url + "/api/schedules").json()["tasks"]
                                     if r["id"] == "end-withdrawn")
                        assert after["status"] == "consumed" and after["enabled"] is False and not after.get("next_run_at"), after
                        # This row is back in history; the separate second-window withdrawal is still there.
                        expect(history.locator(":scope > summary")).to_contain_text("Finished and withdrawn (")
                        expect(hold_button).to_be_visible()
                        history.screenshot(path=str(evidence / f"{engine_name}-{theme}-{width}-history-after-restore@2x.png"))
                        _check_history_restore_offers(browser, page, section, url, listed, evidence, engine_name)
                    context.close()
        finally:
            browser.close()


def _check_history_restore_offers(browser, page, section, url, listed, evidence, engine_name):
    from playwright.sync_api import expect

    def row(schedule_id):
        return section.locator(f'[data-row-key="schedule:{schedule_id}"]')

    def readback(schedule_id):
        return next(r for r in page.request.get(url + "/api/schedules").json()["tasks"] if r["id"] == schedule_id)

    def press(schedule_id, label, history_only, hold_id=""):
        with page.expect_response(lambda r: r.request.method == "POST" and
                                  r.url.endswith(f"/api/schedules/{schedule_id}/action")) as receipt:
            row(schedule_id).get_by_role("button", name=label, exact=True).click()
        response = receipt.value
        assert response.status == 200
        sent = response.request.post_data_json
        assert sent.get("history_only") is history_only and sent["expected_hold_id"] == hold_id, sent
        return response.json()

    hold = listed["end-held"]["followup_hold"]["hold_id"]
    result = press("end-held", "Restore hold", True, hold)
    assert result["ok"] and result["status"] == "hold_released", result
    finished = readback("end-held")
    assert finished["status"] == "consumed" and not finished.get("followup_hold") and not finished.get("next_run_at"), finished
    expect(row("end-held").locator(".activity-tag")).to_have_text("ended · history")
    row("end-held").screenshot(path=str(evidence / f"{engine_name}-light-390-after-hold-release.png"), scale="css")
    second = browser.new_context()
    try:
        end = "2099-01-15T06:30:00+00:00"
        for schedule_id, has_hold in (("end-withdrawn-stale", False), ("end-held-stale", True)):
            old = listed[schedule_id]
            hold = old["followup_hold"]["hold_id"] if has_hold else ""
            old_label, new_label = ("Restore hold", "Restore hold") if has_hold else ("Restore to Finished", "Restore")
            expect(row(schedule_id).get_by_role("button", name=old_label, exact=True)).to_have_attribute("data-history-only", "1")
            changed = second.request.post(url + "/api/schedules", data={"id": schedule_id, "name": old["display_name"],
                "timezone": old["timezone"], "trigger": old["trigger"], "until": end, "enabled": True,
                "task": {"type": "task", "text": "Fictional check"}})
            assert changed.ok and changed.json()["ok"], changed.text()
            refused = press(schedule_id, old_label, True, hold)
            assert (refused["ok"], refused["changed"], refused["status"], refused["audit"]) == (
                False, False, "restore_offer_changed", "not_written"), refused
            expect(page.get_by_text("This schedule changed since it was shown.", exact=False).last).to_be_visible()
            after = readback(schedule_id)
            assert after["until"] == end
            if has_hold:
                assert after["status"] == "held" and after["followup_hold"]["hold_id"] == hold, after
            else:
                assert after["status"] == "delete_pending" and after["withdrawal"].get("ended") is not True, after
            fresh = row(schedule_id).get_by_role("button", name=new_label, exact=True)
            expect(fresh).to_be_visible()
            expect(fresh).not_to_have_attribute("data-history-only", "1")
            fresh.scroll_into_view_if_needed()
            page.screenshot(path=str(evidence / f"{engine_name}-light-390-{schedule_id}.png"), scale="css")
            applied = press(schedule_id, new_label, None, hold)
            assert applied["ok"] and applied["status"] == ("hold_released" if has_hold else "updated"), applied
            active = readback(schedule_id)
            assert active["status"] == "active" and active["enabled"] and active["next_run_at"], active
    finally:
        second.close()
