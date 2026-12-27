"""Option A through real promotion, restore, serving supervisor and browser UI.

The restore models a Quit: the owner's Resume comes first (owner S1), then the
Project verification hold alone keeps the same task until its authority heals."""
from __future__ import annotations

import copy
import json
import threading

import pytest

from tests._shell_navigation import close_place
from tests._shared import answer_projects, producer_evidence_dir
from tests._work_projection_shared import state_fields
from tests.test_header_question_a_browser import engine_ui as engine_ui, subscription_ui as subscription_ui
from tests.test_one_work_placement import place, runtime as runtime
from tests.test_project_admission_refusal_browser import (
    PROJECT, PROJECT_NAME, _open_project, _producers,
)
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401
from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET

pytestmark = [pytest.mark.ui_browser]
TASK = "same-id-project-wait"
WAIT = "Waiting for Project verification"


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_project_hold_reload_reconnect_and_automatic_same_id_recovery(
        direct_server_with_data, monkeypatch, tmp_path, engine):  # noqa: F811
    from playwright.sync_api import expect, sync_playwright

    from ouroboros import projects_registry as registry
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.task_results import load_task_result
    from ouroboros.utils import utc_now_iso
    from supervisor import queue
    from supervisor.events_project_routing import _handle_promote_chat_to_task
    from supervisor.message_bus import log_chat
    from tests import fixtures_mock_llm

    server = direct_server_with_data
    url, root = server["url"], server["data_dir"]
    evidence = producer_evidence_dir(tmp_path / "project-hold" / engine, "project-hold-" + engine)
    evidence.mkdir(parents=True, exist_ok=True)
    print(f"HOLD_EVIDENCE={evidence}")
    facts, calls, entered = {}, [], threading.Event()
    fixtures_mock_llm.HOLD_RELEASE.clear()
    original_handler = fixtures_mock_llm._Handler.do_POST

    def completion(handler):
        calls.append(True)
        entered.set()
        fixtures_mock_llm.HOLD_RELEASE.wait(120)
        original_handler(handler)

    monkeypatch.setattr(fixtures_mock_llm._Handler, "do_POST", completion)

    def record(label, value):
        facts[label] = value
        (evidence / "facts.json").write_text(json.dumps(facts, indent=2, default=str), encoding="utf-8")

    server["stop_server"]()
    host = _producers(monkeypatch, root, server["repo_dir"])
    folder = tmp_path / "original-folder"
    folder.mkdir()
    registry.create_project(root, PROJECT, name=PROJECT_NAME, working_dir=str(folder))
    registry.create_project(root, "neighbour-room", name="Neighbour room")
    text = "Continue my original Project assignment when it becomes readable."
    ts, client_id = utc_now_iso(), "project-hold-owner-message"
    log_chat("in", 1, 1, text, ts=ts, source="web", client_message_id=client_id, require_write=True)
    ref = build_owner_message_ref(chat_id=1, client_message_id=client_id, ts=ts, text=text)
    answer = _handle_promote_chat_to_task({
        "task_id": TASK, "routing_token": TASK + "-token", "project_id": PROJECT,
        "chat_id": 1, "objective": text, "client_message_id": client_id,
        "source_ref": ref, "source_text": text,
    }, host.ctx)
    assert answer["status"] == "scheduled", answer
    [prepared] = copy.deepcopy(host.pending)
    assert queue.persist_queue_snapshot()
    path = registry._registry_path(root)
    original = path.read_bytes()
    data = json.loads(original)
    # The room's OWN routing authority is unreadable (the display lens still lists it); a
    # malformed unrelated room would not hold this work, so the neighbour stays healthy.
    next(row for row in data["projects"] if row["id"] == PROJECT)["routing_generation"] = "0"
    path.write_text(json.dumps(data), encoding="utf-8")
    host.pending.clear()
    queue.restore_pending_from_snapshot()
    assert [task["id"] for task in host.pending] == [TASK]
    assert host.pending[0]["_project_admission_restore_hold"]
    assert queue.persist_queue_snapshot()
    record("prepared", prepared)
    server["start_server"]()
    try:
        with sync_playwright() as pw:
            browser = getattr(pw, engine).launch(headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
            try:
                # The restore above is what a Quit leaves: accepted work also waits for the
                # owner's explicit Resume (owner S1, quiz a524d73f). Project verification is
                # independent: after that Resume it still holds the task until it heals.
                held = page.request.get(url + f"/api/tasks/{TASK}").json()
                assert held["status"] == "scheduled" and held["reason_code"] == "saved_work_hold", held
                page.goto(url, wait_until="domcontentloaded")
                page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
                # The owner's own press: the held row's control offers Resume, and its answer says the whole
                # Project hold it leaves (``work_stop.resume_outcome``), promising no start and offering no action.
                close_place(page)
                page.locator('[data-nav-page="dashboard"]').click()
                page.locator('[data-dashboard-tab="activity"]').click()
                trigger = page.locator(f'[data-act="task-control"][data-id="{TASK}"]')
                expect(trigger).to_have_attribute("data-resume", "1", timeout=30_000)
                # Before the press, the same row's line: the hold's label said once beside the stop the Resume lifts,
                # framed beside the answer after it (resumed.png) for one look at both.
                before = page.locator(".activity-row").filter(has=trigger).inner_text()
                assert before.count(WAIT) == 1, before
                record("before_resume", before)
                page.screenshot(path=str(evidence / "before-resume.png"), animations="disabled")
                trigger.click()
                menu = page.locator("body > .task-control-menu")
                expect(menu).to_be_visible()
                menu.locator('[data-task-control="resume"]').click()
                toast = page.locator(".toast").filter(has_text="Resume accepted")
                expect(toast).to_have_count(1, timeout=15_000)
                said = toast.locator(".toast-words").inner_text()
                assert said == f"Resume accepted. {WAIT}. Ouroboros checks it again by itself.", said
                assert toast.locator(".toast-action").count() == 0 and "start" not in said
                assert page.request.get(url + f"/api/tasks/{TASK}").json().get("reason_code") != "saved_work_hold"
                record("resumed", said)
                page.screenshot(path=str(evidence / "resumed.png"), animations="disabled")
                close_place(page)
                for label in ("waiting", "reload", "reconnect"):
                    if label == "reload":
                        page.reload(wait_until="domcontentloaded")
                    elif label == "reconnect":
                        count = page.evaluate("() => window.__testSockets.length")
                        # A socket interruption, not SIGTERM (which intentionally Stops work).
                        page.evaluate("() => window.__testSockets.at(-1).close()")
                        page.wait_for_function("n => window.__testSockets.length > n && window.__testSockets.at(-1).readyState === 1",
                                               arg=count, timeout=60_000)
                    page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)")
                    _open_project(page)
                    panel = page.locator(f"#panel-pchat-{PROJECT}")
                    # The room's status word sits in the panel bar (host), right after its title: the room waits,
                    # and the hold's own label is said beside it on the work's row and card, never in the bar.
                    page.wait_for_function("(text) => document.querySelector('#project-panel .project-panel-bar "
                                           ".rw-trigger .status-badge')?.textContent.trim() === text",
                                           arg="Waiting", timeout=30_000)
                    detail = page.request.get(url + f"/api/tasks/{TASK}").json()
                    census = page.request.get(url + "/api/state").json()["active_chat_activities"]
                    row = next(a for a in census if a["activity_id"] == TASK)
                    assert detail["status"] == "scheduled" and row["project_admission_hold"]["label"] == WAIT
                    assert detail["project_admission_hold"]["label"] == WAIT and not calls
                    assert not any(a["phase"] == "working" for a in census)
                    # Main keeps the SAME card for the work: the handoff row is data that makes it the portal.
                    page.locator(f'#chat-messages .chat-live-card[data-portal="1"][data-task-id="{TASK}"]').filter(
                        has_text=WAIT).wait_for(state="visible", timeout=180_000)
                    record(label, {"detail": detail, "census": census, "panel": panel.inner_text(),
                                   "main": page.locator("#chat-messages").inner_text()})
                    page.screenshot(path=str(evidence / f"{label}.png"))
                # The real queue view provides the explanation and existing Stop control. Its row is titled by the run's
                # name, the one its card shows (the census row's suggested_name), never by its whole order (#2886
                # 2a1db3425, 95c39ab23, owner seed S2).
                name = row["suggested_name"]
                close_place(page)
                page.locator('[data-nav-page="dashboard"]').click()
                page.locator('[data-dashboard-tab="activity"]').click()
                held_row = page.locator(".activity-row").filter(has=page.locator(".activity-name", has_text=name))
                held_row.wait_for(state="visible")
                assert held_row.locator(".activity-name").inner_text() == name
                assert held_row.inner_text().count(WAIT) == 1  # the queue and census describe the same wait
                assert held_row.locator('[data-act="task-control"]').is_visible()
                record("activity", held_row.inner_text())
                page.screenshot(path=str(evidence / "activity.png"))
                # Synthetic authority only: atomic restoration, with no second prepare/admit call.
                restored = path.with_suffix(".restored")
                restored.write_bytes(original)
                restored.replace(path)
                assert entered.wait(60), "the same accepted task never resumed"
                detail = page.request.get(url + f"/api/tasks/{TASK}").json()
                assert detail["status"] == "running" and not detail.get("project_admission_hold")
                assert detail["workspace_root"] == prepared["workspace_root"]
                assert len(calls) == 1
                record("recovered", {"detail": detail, "calls": len(calls),
                    "result": load_task_result(root, TASK, strict=True)})
                close_place(page)
                _open_project(page)
                page.wait_for_function("([id, text]) => !document.getElementById(id)?.innerText.includes(text)",
                                       arg=["project-panel", WAIT], timeout=30_000)
                page.screenshot(path=str(evidence / "recovered.png"))
            except Exception:
                page.screenshot(path=str(evidence / "zz-failure.png"))
                record("failure", {"body": page.locator("body").inner_text(), "calls": len(calls),
                    "state": page.request.get(url + "/api/state").json()})
                raise
            finally:
                fixtures_mock_llm.HOLD_RELEASE.set()
                browser.close()
    finally:
        fixtures_mock_llm.HOLD_RELEASE.set()


def test_moved_preparing_turn_shows_folder_wait_until_its_carrier_gets_it(engine_ui, runtime, tmp_path, monkeypatch):
    """The Project work list says why its unstarted conversation turn waits and still offers Stop."""
    from types import SimpleNamespace

    from playwright.sync_api import expect

    from ouroboros import project_placement as placement, projects_registry as registry
    from supervisor import conversation_lane as lane, queue
    from tests.test_subscription_setup_browser import PROFILE_FRAME

    root, _, workers = runtime
    monkeypatch.setattr(queue, "RUNNING", workers.RUNNING)  # as in init_queue_refs
    monkeypatch.setattr(queue, "publish_queue_snapshot", queue.persist_queue_snapshot)
    folder, offline = tmp_path / "field-notes", tmp_path / "offline"
    folder.mkdir()
    project = registry.create_project(root, PROJECT, name=PROJECT_NAME, working_dir=str(folder))
    bind = registry.bind_task_to_project

    def bind_then_disconnect(*args, **kwargs):
        binding = bind(*args, **kwargs)
        folder.rename(offline)
        return binding

    monkeypatch.setattr(registry, "bind_task_to_project", bind_then_disconnect)
    turn_id = "project-folder-wait"
    with queue._queue_lock:
        meta = lane.admit_turn({"id": turn_id, "type": "task", "chat_id": 1, "_is_direct_chat": True,
                               "title": "Summarize the field notes", "text": "Summarize the field notes."}, chat_id=1)
    assert place(root, turn_id, PROJECT, workers)["status"] == "delivered"
    bindings = {turn_id: {"chat_id": project["chat_id"], "project_id": PROJECT}}

    def state():
        fields = state_fields(root, bindings, question_details=False)
        return {"sha": "", "supervisor_ready": True, "projects": [project], "task_bindings": bindings,
                "project_chat_ids": [project["chat_id"]], "active_chat_activities_complete": True, **fields}

    page = engine_ui["page"]
    engine_ui["errors"].watch(page)  # a navigation can cancel the prior page's outstanding reads
    page.route("**/api/state", lambda route: route.fulfill(json=state()))
    page.route("**/api/projects*", lambda route: answer_projects(route, [project]))
    page.route(f"**/api/tasks/{turn_id}", lambda route: route.fulfill(json={"task_id": turn_id, "status": "running"}))
    page.route_web_socket("**/ws", lambda socket: socket.send(PROFILE_FRAME))
    page.goto(engine_ui["url"] + "/")
    trigger = page.locator("#project-panel .rw-trigger")
    row = page.locator(f'.rw-row[data-id="{turn_id}"]')
    wait = "Waiting for the Project folder"
    engine = engine_ui["engine"]
    evidence = producer_evidence_dir(tmp_path / "placement-wait" / engine, f"placement-wait-{engine}")
    evidence.mkdir(parents=True, exist_ok=True)
    for name in ("before", "reload"):
        if name == "reload":
            page.reload(wait_until="domcontentloaded")
        _open_project(page)
        expect(trigger.locator(".status-badge")).to_have_text("Waiting", timeout=15_000)
        trigger.click()
        expect(row.locator(".rw-secondary")).to_have_text(wait)
        row.locator(".rw-more").click()
        menu = page.locator("body > .task-control-menu")
        expect(menu.locator('[data-task-control="stop_now"]')).to_be_visible()
        expect(menu.locator('[data-task-control="resume"]')).to_have_count(0)
        page.screenshot(path=str(evidence / f"{name}.png"), animations="disabled")
        page.keyboard.press("Escape")

    packets = []
    carrier = SimpleNamespace(wid=9, in_q=SimpleNamespace(put=packets.append))
    monkeypatch.setattr(lane, "ready_idle_carrier", lambda **_kw: carrier)
    offline.rename(folder)
    placement.retry_preparing_placement(root, workers.RUNNING, meta)
    lane.dispatch_admitted_turn(meta)
    [sent] = packets
    assert (sent["id"], sent["workspace_root"]) == (turn_id, str(folder.resolve()))
    page.evaluate("() => window.dispatchEvent(new Event('focus'))")
    expect(trigger.locator(".status-badge")).to_have_text("Working", timeout=15_000)
    if not row.is_visible():
        trigger.click()
    expect(row).to_be_visible()
    expect(row).not_to_contain_text(wait)
    page.screenshot(path=str(evidence / "recovered.png"), animations="disabled")
