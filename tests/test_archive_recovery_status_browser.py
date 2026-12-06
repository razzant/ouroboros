"""Both recovery paths in one Main work list: a frozen archive after a crash, and a root's own pause.

Real ASGI state and the real work-list client over synthetic queue rows; no task action is sent.
The frozen case uses the current consumer's own recovery shapes (``_working_recovery`` with the
rolling digest marker and, for the refusal, the refusal inside that same point); the pause case
installs a real owner fence on the root and shows its two stages beside an ordinary queued row.
"""

import pytest

from tests._queue_state import gateway, make_queue_ready, read_state  # noqa: F401
from tests.test_room_work_browser import (
    Transport,
    capture,
    evidence,
    open_app,
    reading,
    room_ui,  # noqa: F401
    settle_unfold,
    subscription_ui,  # noqa: F401
    trigger,
)

pytestmark = pytest.mark.ui_browser
DIGEST = "a" * 64
# The consumer's own words for these codes (ouroboros/work_stop.py::STOP_TEXT).
FROZEN_WAIT = "Waiting for the saved work to be read from its archive"
FROZEN_HELD = "The saved work could not be verified for this attempt"
PAUSE_WAIT = "The pause is still being saved; Ouroboros finishes it by itself"
PAUSE_HELD = "The work saved at the pause could not be read"
FROZEN_ROWS = ("frozen-archive-wait", "frozen-archive-held", "frozen-ordinary-queued")
PAUSE_ROWS = ("root-pause-wait", "root-pause-held", "root-pause-queued")


def _open_work_list(room_ui, gateway, monkeypatch, state):
    """The real client over the real state; the trigger opens the room's work list."""
    transport = Transport(room_ui["page"], history={1: reading(2)})
    monkeypatch.setattr(transport, "body", lambda: state)
    page = open_app(room_ui, transport, theme="system", viewport={"width": 1100, "height": 722})
    trigger(page).click()
    return page, transport


def test_frozen_archive_recovery_in_main(room_ui, gateway, monkeypatch):  # noqa: F811
    """A crash left a frozen archive: one row waits for the source read, one is refused, one is ordinary."""
    from playwright.sync_api import expect

    from ouroboros.work_stop import STOP_TEXT, stop_presentation
    from supervisor.events_budget import hold_budget_row

    def job(task_id, title, attempt=1, recovery=None):
        row = {"id": task_id, "root_task_id": task_id, "type": "task", "chat_id": 1,
               "suggested_name": title, "queued_at": 100.0, "_attempt": attempt}
        if recovery is not None:
            row["_working_recovery"] = recovery
        return row

    wait = job("frozen-archive-wait", "Recover the saved field notes", attempt=2,
               recovery={"source_task_id": "frozen-archive-wait", "from_attempt": 1,
                         "pending_rolling_sha256": DIGEST})
    held = job("frozen-archive-held", "Recover the earlier draft", attempt=2,
               recovery={"source_task_id": "frozen-archive-held", "from_attempt": 1,
                         "unavailable_rolling_sha256": DIGEST})
    # The normal archive duty writes its decision through this queue producer.
    hold_budget_row(held, reason="dispatch_outcome_unknown", extra={"refusal_basis": "saved_work_unverified"})
    assert held["_working_recovery"]["refusal"]["refusal_basis"] == "saved_work_unverified"
    normal = job("frozen-ordinary-queued", "Summarize the new notes")

    # The current consumer's own contract for these two shapes, as the product's own reader test states it.
    waiting_view = stop_presentation(wait)
    assert (waiting_view["reason"]["code"], waiting_view["waiting"],
            waiting_view["release"], waiting_view["resumable"]) == (
                "archive_recovery", True, "none", False), waiting_view
    refusal_view = stop_presentation(held)
    assert (refusal_view["reason"]["code"], refusal_view["waiting"], refusal_view["release"]) == (
        "saved_work_unverified", False, "resume"), refusal_view
    assert STOP_TEXT["archive_recovery"] == FROZEN_WAIT
    assert STOP_TEXT["saved_work_unverified"] == FROZEN_HELD

    gateway.pending.extend([wait, held, normal])
    make_queue_ready(gateway, monkeypatch)
    state = read_state(gateway)
    assert state["supervisor_ready"] and state["works_complete"], state.get("works_gaps")
    assert state["active_chat_activities_complete"] and not gateway.running
    works = {work["episode"]["task_id"]: work for work in state["works"]}
    census = {row["activity_id"]: row for row in state["active_chat_activities"]}
    assert set(state["rooms"]["1"]["works"]) == set(works) == set(FROZEN_ROWS)

    specs = [
        (wait, "waiting", "archive_recovery", "Waiting", FROZEN_WAIT),
        (held, "paused", "saved_work_unverified", "Paused", FROZEN_HELD),
        (normal, "queued", "queued", "Queued", ""),
    ]
    for task, activity, code, word, reason in specs:
        tid = task["id"]
        work = works[tid]
        assert work["confirmed"] and work["activity"] == activity and not work["live"], work
        assert work["because"][0]["code"] == code, work
        actions = {control["action"] for control in work["controls"]}
        assert actions, work
        if code == "archive_recovery":
            # The source is owed: nothing is resumed before the archive answers.
            assert "resume" not in actions, work
            assert census[tid]["can_resume"] is False
        elif code == "saved_work_unverified":
            assert "resume" in actions, work
        else:
            assert "resume" not in actions and "pause" in actions, work

    assert not works[wait["id"]]["stop"] and not works[wait["id"]]["turn"]
    assert works[wait["id"]]["release"] == "self"
    assert works[held["id"]]["refusal"]["refusal_basis"] == "saved_work_unverified"
    expected_controls = {wait["id"]: {"stop"}, held["id"]: {"resume", "stop"}, normal["id"]: {"pause", "stop"}}
    for tid, actions in expected_controls.items():
        assert {(c["action"], c["target"]) for c in works[tid]["controls"]} == {(a, tid) for a in actions}

    page, transport = _open_work_list(room_ui, gateway, monkeypatch, state)
    observations = {}
    for theme in ("light", "dark"):
        page.emulate_media(color_scheme=theme)
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        settle_unfold(page, "main")
        rows = page.locator("#page-chat .rw-shade .rw-row")
        expect(rows).to_have_count(len(specs))
        observed = {}
        for task, _, code, word, reason in specs:
            tid = task["id"]
            row = page.locator(f'#page-chat .rw-shade .rw-row[data-id="{tid}"]')
            expect(row).to_have_count(1)
            name, status, secondary = (row.locator(selector) for selector in
                                       (".rw-name", ".rw-word", ".rw-secondary"))
            expect(name).to_have_text(task["suggested_name"])
            expect(status).to_have_text(word)
            expect(name).to_be_in_viewport(ratio=1)
            expect(status).to_be_in_viewport(ratio=1)
            resume = row.locator(".rw-pill-resume")
            expect(resume).to_have_count(int("resume" in {control["action"]
                                                           for control in works[tid]["controls"]}))
            if reason:
                expect(secondary).to_have_text(reason)
                expect(secondary).to_be_visible()
                expect(secondary).to_be_in_viewport(ratio=1)
            else:
                expect(secondary).to_be_hidden()
            observed[tid] = {"name": name.inner_text(), "status": status.inner_text(),
                             "server_reason": code,
                             "reason": secondary.inner_text() if reason else None,
                             "resume": resume.count() == 1,
                             "server_controls": sorted({control["action"]
                                                       for control in works[tid]["controls"]})}
        observations[theme] = observed
        capture(page, f"3814-frozen-archive-work-list-{theme}")
    assert not transport.posts and not room_ui["posts"]
    evidence("3814-frozen-archive-projection", {"engine": room_ui["engine"],
                                                 "browser_version": page.context.browser.version,
                                                 "viewport": page.viewport_size,
                                                 "scenario": "frozen_archive",
                                                 "themes": observations})


def test_root_pause_recovery_in_main(room_ui, gateway, monkeypatch):  # noqa: F811
    """The root's own pause: one row is still settling, one is refused, one is ordinary queued."""
    from playwright.sync_api import expect

    from supervisor.events_budget import hold_budget_row
    from ouroboros.budget_pause import exact_pause_marker
    from ouroboros.owner_pause import install_fence, read_fence, set_fence_state
    from ouroboros.task_results import write_task_result

    def job(task_id, title):
        return {"id": task_id, "root_task_id": task_id, "type": "task", "chat_id": 1,
                "suggested_name": title, "queued_at": 100.0, "_attempt": 1}

    wait = job("root-pause-wait", "Recover the saved field notes")
    held = job("root-pause-held", "Recover the earlier draft")
    normal = job("root-pause-queued", "Summarize the new notes")
    # Seed authentic root fences in the fixture's fresh CURRENT store only. No live supervisor, worker, or dispatcher.
    fences = {}
    for task in (wait, held):
        tid = task["id"]
        write_task_result(gateway.root, tid, "scheduled", chat_id=1, root_task_id=tid,
                          suggested_name=task["suggested_name"])
        fence, created = install_fence(gateway.root, tid, request_id=f"fixture-pause-{tid}",
                                      by={"actor": "owner", "text": ""})
        assert created and fence["state"] == "requested" and fence["fence_id"]
        set_fence_state(gateway.root, tid, fence_id=fence["fence_id"], state="paused", expected_state="requested")
        fences[tid] = read_fence(gateway.root, tid)
        assert fences[tid]["state"] == "paused" and fences[tid]["fence_id"] == fence["fence_id"]
        point = {"scope": "root", "root_task_id": tid, "reason": "owner", "cause": "owner_pause",
                 "pause_id": f"point-{tid}", "task_attempt": task["_attempt"]}
        task["_budget_pause"] = {**exact_pause_marker(point), "fence_id": fence["fence_id"]}
        identity = {"pause_id": point["pause_id"], "task_attempt": point["task_attempt"]}
        if task is wait:
            task["_budget_pause"].update(settling={**identity}, refusal={"reason": "pause_source_settling"})
        else:
            task["_budget_pause"]["settled"] = {**identity, "outcome": "pause_source_unreadable"}
            hold_budget_row(task, reason="restore_refused:pause_source_unreadable",
                            detail="the pause could not be completed from the work saved before it",
                            extra={"pause_id": point["pause_id"], "root_task_id": tid})
            assert task["_budget_pause"]["refusal"]["reason"] == "restore_refused:pause_source_unreadable"

    gateway.pending.extend([wait, held, normal])
    make_queue_ready(gateway, monkeypatch)
    state = read_state(gateway)
    assert state["supervisor_ready"] and state["works_complete"], state.get("works_gaps")
    assert state["active_chat_activities_complete"] and not gateway.running
    works = {work["episode"]["task_id"]: work for work in state["works"]}
    census = {row["activity_id"]: row for row in state["active_chat_activities"]}
    assert set(state["rooms"]["1"]["works"]) == set(works) == set(PAUSE_ROWS)

    # Record the server's own targeted controls before comparing the independent expectations.
    evidence("3814-pause-controls", {tid: {key: works[tid].get(key) for key in
             ("activity", "because", "controls", "mark", "release", "turn")} for tid in PAUSE_ROWS})
    # Keep the actual views even if a later assertion fails.
    page, transport = _open_work_list(room_ui, gateway, monkeypatch, state)
    for theme in ("light", "dark"):
        page.emulate_media(color_scheme=theme)
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        settle_unfold(page, "main")
        capture(page, f"3814-root-pause-work-list-{theme}")

    specs = [
        (wait, "waiting", "pause_source_settling", "Waiting", PAUSE_WAIT, {"model", "stop"}, "still", "ink"),
        (held, "paused", "pause_source_unreadable", "Paused", PAUSE_HELD, {"resume", "stop"}, "pause", "ink"),
        (normal, "queued", "queued", "Queued", "", {"pause", "stop"}, "still", "ink"),
    ]
    for task, activity, code, _, reason, actions, shape, _ in specs:
        tid = task["id"]
        work = works[tid]
        assert work["confirmed"] and work["activity"] == activity and not work["live"], work
        assert work["because"][0]["code"] == code, work
        if reason:
            assert work["because"][0]["text"] == reason
            # The pause owns the tree: a real root fence, not a marker in the row's JSON.
            assert work["stop"]["state"] == "paused" and work["stop"]["scope"] == "tree", work
            assert work["stop"]["fence_id"] == fences[tid]["fence_id"] and work["stop"]["by"]["actor"] == "owner"
        else:
            assert not work["stop"] and not work["turn"]
        assert work["mark"] == shape
        assert {(control["action"], control["target"]) for control in work["controls"]} == {
            (action, tid) for action in actions
        }, work
    waiting, refusal = works[wait["id"]], works[held["id"]]
    assert waiting["release"] == "self" and waiting["stop"]["release"] == "resume" and not waiting["turn"]
    assert waiting["refusal"]["reason"] == "pause_source_settling" and census[wait["id"]]["can_resume"] is False
    assert refusal["refusal"]["reason"] == "restore_refused:pause_source_unreadable"
    # An explicit whole-tree owner Pause has its Resume control, but the attention census
    # does not ask the owner to undo their own Pause. A refusal supplies the reason, not a new turn.
    assert census[held["id"]]["can_resume"] is False
    assert (refusal["release"], refusal["turn"]) == ("mind", [])
    assert held["id"] not in {a["task_id"] for a in state["main_attention"]}
    observations = {}
    for theme in ("light", "dark"):
        page.emulate_media(color_scheme=theme)
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        settle_unfold(page, "main")
        rows = page.locator("#page-chat .rw-shade .rw-row")
        expect(rows).to_have_count(len(specs))
        observed = {}
        for task, _, code, word, reason, actions, shape, hue in specs:
            tid = task["id"]
            row = page.locator(f'#page-chat .rw-shade .rw-row[data-id="{tid}"]')
            expect(row).to_have_count(1)
            name, status, secondary = (row.locator(selector) for selector in
                                       (".rw-name", ".rw-word", ".rw-secondary"))
            expect(name).to_have_text(task["suggested_name"])
            expect(status).to_have_text(word)
            expect(name).to_be_in_viewport(ratio=1)
            expect(status).to_be_in_viewport(ratio=1)
            resume = row.locator(".rw-pill-resume")
            expect(resume).to_have_count(int("resume" in actions))
            if "resume" in actions:
                expect(resume).to_be_visible()
                expect(resume).to_be_in_viewport(ratio=1)
            if reason:
                expect(secondary).to_have_text(reason)
                expect(secondary).to_be_visible()
                expect(secondary).to_be_in_viewport(ratio=1)
            else:
                expect(secondary).to_be_hidden()
            mark = row.locator(".status-mark")
            expect(mark).to_have_attribute("data-shape", shape)
            expect(mark).to_have_attribute("data-hue", hue)
            observed[tid] = {"name": name.inner_text(), "status": status.inner_text(), "server_reason": code,
                             "reason": secondary.inner_text() if reason else None,
                             "resume": resume.count() == 1,
                             "shape": mark.get_attribute("data-shape"), "hue": mark.get_attribute("data-hue"),
                             "server_controls": sorted(actions),
                             "fence": works[tid]["stop"].get("fence_id")}
        observations[theme] = observed
    assert not transport.posts and not room_ui["posts"]
    evidence("3814-root-pause-projection", {"engine": room_ui["engine"],
                                            "browser_version": page.context.browser.version,
                                            "viewport": page.viewport_size,
                                            "scenario": "root_pause",
                                            "themes": observations})
