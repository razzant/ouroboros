"""Batch4 owner controls through the REAL server, worker pool and SPA (browser consumers).

Each test runs the shared ``direct_server_with_data`` fixture (a copied candidate
checkout, a disposable data root, the in-process mock model) with ONE project worker
(beside the conversation lane's ready spare, #2654) and managed roots seeded as a queued snapshot, the way a previous server generation
leaves them when the application was quit. Accepted work survives that stop
under its own id and waits for the owner's explicit Resume (owner S1, quiz
a524d73f), so each test first resumes the roots it drives. The mock model is
scripted per root, so every state below is produced by the product itself,
never written as a result:

``test_pause_restart_retention_and_resume``
  ALPHA runs with its first model call held (sent work); the owner presses
  **Pause** in the chat card's menu. Pause stops waiting for that call and saves
  ALPHA at its last ready point: the tree is saved,
  BRAVO starts and CHARLIE queues behind it while the provider still holds the
  call. Released, the provider writes its late tool-call answer to the open stream.
  For the same physical attempt, the sender either settled and retained the
  abandoned reply, or reported ``task_ended`` before feeding any bytes to the
  assembler and left the attempt unresolved (``_late_outcome``). Either way the paused receiver
  is retired and the tool never runs. BOTH Restart buttons (chat header,
  Settings "Restart now") open the SAME confirmation; the owner confirms, and the
  real owner Restart re-executes the server. Restart returns active work and the
  runnable queue (owner S1, quiz d2f7532b): BRAVO continues from its saved state
  under its own id and CHARLIE is admitted as ordinary queued work, both to
  completion without a click, while ALPHA is STILL paused (not cancelled, not
  auto-resumed) until the owner's Resume runs it to completion with one new call
  that carries nothing of the abandoned answer. Its card says
  ``Paused`` once saved, including after Restart (who paused is its line), and the room says ``Paused``.

``test_owner_restart_returns_running_work_under_its_own_id``
  The owner Restart stops a running root whose working state is saved; the
  restarted generation returns it under the SAME id (no Continue, no
  successor), it finishes, and after a reload its card still says Done.

``test_continue_after_a_crash_rejoins_a_lost_answer_and_survives_reload``
  DELTA is running when the server process dies (SIGKILL): the next boot shows
  its saved work held under its own id until the owner's Resume (owner S1:
  after a crash, save and show, continue manually). Resumed, DELTA runs again
  and its worker process dies (SIGKILL) twice: after the first death it goes on
  by itself from its saved state, the second ends it as a technical
  interruption. Continue with a LOST answer (the
  admission lands, its response is dropped) says "not confirmed"; pressing
  again answers the SAME successor; after a reload the collapsed card still
  points to it (the history projection carries the offer; nothing has to be
  opened); exactly one successor exists.

``test_the_whole_tree_pause_is_offered_only_on_a_root``
  A root runs and a child of it is queued: the Activity row of the root offers
  Pause, the child's row does not (the server would refuse a child's Pause).

The fixture's server keeps its checkout across the real Restart
(``OUROBOROS_DISABLE_MANAGED_UPDATES=1``, the stand lever of ``safe_restart``),
so the relaunched generation serves the same candidate bytes. Screenshots of
every owner-visible state go to ``OUROBOROS_UI_EVIDENCE_DIR``.
"""
from __future__ import annotations

import base64
import json
import os
import pathlib
import signal
import time

import pytest

from ouroboros import dialogue_store
from ouroboros.test_evidence import keep_startup_log
from tests._shell_navigation import close_place
from tests import test_ui_smoke_playwright as smoke
from tests._owner_controls_model import _TEXT, ALPHA, BRAVO, CHARLIE, DELTA, _ScriptedModel
from tests.settings_browser_helpers import commit_row, open_settings
from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET

direct_server_with_data = smoke.direct_server_with_data

pytestmark = [pytest.mark.ui_browser]

_RESTART_SENDS = """(() => {
    const send = WebSocket.prototype.send;
    window.__restartSends = 0;
    WebSocket.prototype.send = function(data) {
        try { if (JSON.parse(data).cmd === '/restart') window.__restartSends += 1; } catch {}
        return send.call(this, data);
    };
})();"""


@pytest.fixture(autouse=True)
def _keep_checkout_across_restart(monkeypatch):
    original = smoke.isolated_environment

    def isolated_environment(root, repo, **kwargs):
        return {**original(root, repo, **kwargs), "OUROBOROS_DISABLE_MANAGED_UPDATES": "1"}

    monkeypatch.setattr(smoke, "isolated_environment", isolated_environment)


def _user_text(message):
    content = message.get("content")
    if isinstance(content, list):
        return "\n".join(str(block.get("text") or "") for block in content if isinstance(block, dict))
    return str(content or "")


def _seed_roots(data_dir, task_ids, children=None, workspace=None):
    """Queued roots in the queue snapshot (seeded while no server runs), as this
    version's queue persists them (``admitted_dispatch: none`` — never dispatched),
    each with the owner's own chat message, its scheduled result and a progress row.
    ``children`` maps a queued child id to its root (a delegated, never-started child)."""
    import datetime as _dt

    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.task_results import write_task_result

    now = _dt.datetime.now(_dt.timezone.utc)
    (data_dir / "state").mkdir(parents=True, exist_ok=True)
    pending, progress, chat = [], [], []
    for seq, task_id in enumerate(task_ids, start=1):
        text = _TEXT[task_id]
        title = task_id.replace("b4-", "Batch4 ").title()
        queued_at = (now + _dt.timedelta(seconds=seq)).isoformat()
        # The owner's message, with the identity the chat ingress mints for it.
        ref = build_owner_message_ref(chat_id=1, client_message_id=f"seed-{task_id}", ts=queued_at, text=text)
        chat.append({"ts": queued_at, "direction": "in", "chat_id": 1, "text": text,
                     "client_message_id": f"seed-{task_id}"})
        task = {"id": task_id, "type": "task", "chat_id": 1, "priority": 0, "text": text,
                "description": text, "objective": text, "title": title, "root_task_id": task_id,
                "delegation_role": "root", "origin_message_text": text, "origin_message_ref": ref,
                "admitted_dispatch": "none"}
        folder = {"workspace_root": str(workspace), "workspace_mode": "external"} if workspace else {}
        task.update(folder)
        write_task_result(data_dir, task_id, "scheduled", result="Task is queued.", description=text,
                          objective=text, chat_id=1, title=title, delegation_role="root", root_task_id=task_id,
                          origin_message_text=text, origin_message_ref=ref, **folder)
        pending.append({"id": task_id, "type": "task", "priority": 0, "attempt": 1, "queued_at": queued_at,
                        "queue_seq": seq, "task": task})
        progress.append({"ts": queued_at, "chat_id": 1, "task_id": task_id,
                         "content": f"Working on {title}", "cancelable": True})
    for seq, (child_id, root_id) in enumerate((children or {}).items(), start=len(pending) + 1):
        queued_at = (now + _dt.timedelta(seconds=seq)).isoformat()
        child = {"id": child_id, "type": "task", "chat_id": 1, "priority": 0, "text": f"{child_id}: helper step",
                 "description": "helper step", "title": "Helper step", "root_task_id": root_id,
                 "parent_task_id": root_id, "delegation_role": "subagent", "admitted_dispatch": "none"}
        write_task_result(data_dir, child_id, "scheduled", result="Task is queued.", description="helper step",
                          chat_id=1, title="Helper step", delegation_role="subagent", root_task_id=root_id,
                          parent_task_id=root_id)
        pending.append({"id": child_id, "type": "task", "priority": 0, "attempt": 1, "queued_at": queued_at,
                        "queue_seq": seq, "task": child})
    (data_dir / "state" / "queue_snapshot.json").write_text(json.dumps({
        "_schema_version": 1, "ts": now.isoformat(), "reason": "b4_browser_seed",
        "pending_count": len(pending), "running_count": 0, "reaping_count": 0,
        "acceptance_fences": [], "budget_root_fences": [], "pending": pending, "running": [],
    }), encoding="utf-8")
    for stream, rows in (("chat", chat), ("progress", progress)):
        for row in rows:
            dialogue_store.append(data_dir, stream, row)


def _http(url, method, path):
    import urllib.request

    request = urllib.request.Request(url + path, method=method, data=b"{}" if method == "POST" else None,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read() or b"{}")


def _resume_after_app_stop(url, *task_ids):
    """The seeded snapshot is what a Quit leaves: accepted roots keep their ids under
    ``saved_work_hold`` at any age, and nothing starts until the owner's explicit
    Resume (owner S1, quiz a524d73f). Each Resume admits its row as ordinary queued
    work, in the order given."""
    for task_id in task_ids:
        _wait(lambda: _http(url, "GET", f"/api/tasks/{task_id}").get("reason_code") == "saved_work_hold",
              30, f"{task_id} held after the application stop")
        answer = _http(url, "POST", f"/api/tasks/{task_id}/resume")
        assert answer.get("ok"), answer


def _get(page, url, path):
    response = page.request.get(url + path)
    assert response.ok, f"{path}: {response.status} {response.text()[:400]}"
    return response.json()


def _wait(predicate, timeout, what, interval=0.5):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            last = predicate()
        except Exception as exc:  # a server between generations answers nothing
            last = exc
        else:
            if last:
                return last
        time.sleep(interval)
    raise AssertionError(f"timed out waiting for {what}; last={last!r}")


def _phase(page, url, task_id):
    state = _get(page, url, "/api/state")
    row = next((row for row in state.get("active_chat_activities") or [] if row.get("activity_id") == task_id), {})
    return str(row.get("phase") or "")


def _task(page, url, task_id):
    return _get(page, url, f"/api/tasks/{task_id}")


def _events(data_dir, kind):
    path = data_dir / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.exists() else []
    return [row for row in rows if row.get("type") == kind]


def _tool_names(data_dir, task_id):
    path = data_dir / "logs" / "tools.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if path.exists() else []
    return [str(row.get("tool") or "") for row in rows if row.get("task_id") == task_id]


def _carriers(data_dir):
    """``[(task id, pid)]`` for every published RUNNING row a worker slot holds: the slot
    (``worker_id``) named in the supervisor's own process ledger. A pool also keeps the
    conversation lane's ready spare (#2654), so the live worker set is not the task's."""
    from ouroboros.queue_observation import load_queue_document
    from tests._shared import live_worker_slots

    slots = live_worker_slots(data_dir)
    rows = load_queue_document(data_dir, fresh=True).get("running") or []
    return [(str(row.get("id")), slots.get(int(row["worker_id"]))) for row in rows
            if isinstance(row, dict) and row.get("worker_id") is not None]


def _fence(data_dir, task_id):
    from ouroboros.owner_pause import read_fence

    return read_fence(data_dir, task_id)


def _attempts(data_dir, task_id):
    """``task_id``'s rows in the server's usage ledger, one per physical attempt; this process keeps no handle open."""
    from ouroboros import store, usage_store
    from tests._usage_store_testing import attempt_rows_in_start_order

    try:
        return [row for row in attempt_rows_in_start_order(data_dir) if row.get("task_id") == task_id]
    finally:
        usage_store.forget(data_dir)
        store.close_connections_under(data_dir)


def _late_outcome(data_dir, held, late):
    """Which of the two outcomes for ALPHA's held call this run shows,
    and the facts proving it; anything else fails. ``held`` is that call's dispatched ledger row and ``late`` its row
    once the sender ended the attempt. Both outcomes need the receiver that row names retired by the Pause.

    ``settled_retained``: the sender read the late answer, settled the attempt and kept the reply under it, unused,
    marked ``owner_pause_abandoned``: the scripted inventory tool call with its id, and its usage.
    ``empty_assembly_task_ended``: the sender reported ``task_ended`` and left the attempt unresolved. The retained
    incomplete stream records that no bytes were fed to the assembler and no model output was assembled; there is
    no retained reply. The provider's successful write does not establish what the HTTP client read."""
    from ouroboros import store
    from ouroboros.observability import call_manifest_path, read_blob_ref, read_call_payload
    from ouroboros.task_results import load_task_result

    attempt, consumer = held["attempt_id"], held["local_answer_consumer_id"]
    task_attempt = held["local_answer_task_attempt"]
    assert consumer, "the held attempt names no local answer receiver"
    assert type(task_attempt) is int and task_attempt > 0, task_attempt
    assert (late["attempt_id"], late["local_answer_consumer_id"],
            late["local_answer_task_attempt"]) == (attempt, consumer, task_attempt), late

    def retired():
        try:
            return ((load_task_result(data_dir, ALPHA) or {}).get("retired_model_consumers") or {}).get(consumer)
        finally:
            store.close_connections_under(data_dir)

    receiver = _wait(retired, 15, "the Pause retiring the held call's receiver")
    assert type(receiver["task_attempt"]) is int and receiver["task_attempt"] == task_attempt, receiver
    response = f"physical_{attempt}_response"
    kept = call_manifest_path(data_dir, ALPHA, response)
    try:
        if late.get("state") == "settled":
            _wait(kept.is_file, 15, "the late reply kept under its attempt")  # kept after the settlement is written
            manifest, payload, _ref = read_call_payload(data_dir, task_id=ALPHA, call_id=response)
            capture = payload["physical_attempt_capture"]
            assert (manifest["status"], manifest["state"], capture["state"]) == (
                "received", "settled", "settled"
            ), manifest
            reply = payload.get("response") or {}
            message = ((reply.get("choices") or [{}])[0] or {}).get("message") or {}
            usage = reply.get("usage") or {}
            facts = {"evidence": [manifest.get("call_type"), manifest.get("attempt_id"),
                                  capture["attempt_id"]],
                     "control_reason": manifest.get("control_reason"),
                     "tool_calls": [[call.get("id"), (call.get("function") or {}).get("name"),
                                     (call.get("function") or {}).get("arguments")]
                                    for call in message.get("tool_calls") or []],
                     "usage": {key: usage.get(key) for key in ("prompt_tokens", "completion_tokens")}}
            assert facts == {"evidence": ["physical_response", attempt, attempt],
                             "control_reason": "owner_pause_abandoned",
                             "tool_calls": [["call_inventory", "list_available_tools", "{}"]],
                             "usage": {"prompt_tokens": 1, "completion_tokens": 1}}, facts
            return "settled_retained", facts
        if late.get("state") == "unresolved":
            manifest, payload, _ref = read_call_payload(data_dir, task_id=ALPHA, call_id=f"physical_{attempt}_stream")
            wire = read_blob_ref(data_dir, payload["private_wire_ref"], task_id=ALPHA)
            facts = {"reason": late.get("reason"),
                     "evidence": [manifest.get("call_type"), manifest.get("attempt_id"), payload.get("attempt_id"),
                                  wire.get("attempt_id")],
                     "complete": payload.get("complete"), "model_output_received": payload.get("model_output_received"),
                     "wire_bytes": len(base64.b64decode(wire["wire_base64"], validate=True)),
                     "reply_kept": kept.is_file()}
            assert facts == {"reason": "PhysicalDispatchInterrupted: Physical dispatch interrupted: task_ended",
                             "evidence": ["physical_stream", attempt, attempt, attempt],
                             "complete": False, "model_output_received": False, "wire_bytes": 0,
                             "reply_kept": False}, facts
            return "empty_assembly_task_ended", facts
        raise AssertionError(f"the held attempt ended neither way Pause allows: {late}")
    finally:
        store.close_connections_under(data_dir)


def _card(page, task_id):
    return page.locator(f'.chat-live-card[data-task-id="{task_id}"]')


def _chip(page, task_id):
    return _card(page, task_id).locator("[data-live-phase]").first


def _menu_action(page, trigger, action, *, attempts=4):
    """Open the shared control menu, read its actions atomically and choose ``action``.

    The menu is a fixed overlay that closes when the chat scrolls (a late system
    row auto-scrolls it), so a menu closed under the click is reopened."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    trigger.wait_for(state="visible", timeout=30_000)
    for attempt in range(attempts):
        trigger.scroll_into_view_if_needed()
        trigger.click()
        menu = page.locator("body > .task-control-menu")
        try:
            menu.wait_for(state="visible", timeout=5_000)
            actions = menu.evaluate(
                "node => [...node.querySelectorAll('.task-control-item')].map(item => item.dataset.taskControl)")
            menu.locator(f'[data-task-control="{action}"]').click(timeout=5_000)
            return actions
        except PlaywrightTimeoutError:
            if attempt == attempts - 1:
                raise
            page.keyboard.press("Escape")
    raise AssertionError("unreachable")


def _menu_actions(page, trigger, screenshot):
    """Open the shared menu, read its offered actions, capture it and dismiss it (no action runs)."""
    trigger.wait_for(state="visible", timeout=30_000)
    trigger.scroll_into_view_if_needed()
    trigger.click()
    menu = page.locator("body > .task-control-menu")
    menu.wait_for(state="visible", timeout=10_000)
    actions = menu.evaluate(
        "node => [...node.querySelectorAll('.task-control-item')].map(item => item.dataset.taskControl)")
    page.screenshot(path=str(screenshot))
    page.keyboard.press("Escape")
    menu.wait_for(state="detached", timeout=10_000)
    return actions


def _restart_dialog(page, opener):
    opener.click()
    dialog = page.locator(".confirm-dialog")
    dialog.wait_for(state="visible", timeout=10_000)
    return (dialog, dialog.locator("#confirm-dialog-title").inner_text(),
            dialog.locator(".ui-modal-body p").inner_text())


def _restart_policy(dialog):
    """The policy the confirmation's one line leaves to its Details, read the way the owner opens it."""
    dialog.locator(".confirm-dialog-details > summary").click()
    return dialog.locator(".confirm-dialog-detail-list").inner_text()


def _open_chat(page, url):
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_selector("#page-chat", timeout=30_000)
    page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)", timeout=30_000)


def _open_activity(page):
    close_place(page)
    page.locator('[data-nav-page="dashboard"]').click()
    page.locator('[data-dashboard-tab="activity"]').click()
    return page.locator("#dashboard-panel-activity")


def _evidence_dir(data_dir, name):
    root = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(data_dir.parent)))
    path = root / "batch4" / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def _owner_restart(page, url, data_dir):
    """Confirm the header Restart and wait for the re-executed generation to serve.

    This wait bypasses the fixture's start_server, so on failure it keeps the server's own log itself."""
    boots = len(_events(data_dir, "startup_verification"))
    with keep_startup_log(data_dir.parent, "server-stdio.log"):
        page.locator(".confirm-dialog [data-confirm-ok]").click()
        page.wait_for_function("window.__restartSends === 1", timeout=10_000)
        _wait(lambda: len(_events(data_dir, "startup_verification")) > boots, 120, "the restarted generation")
        smoke._wait_health(url, 60)
        smoke._wait_supervisor_ready(url, 60)
        page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === 1)", timeout=60_000)


def _launch(pw):
    browser = pw.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors: list[str] = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
    page.add_init_script(_RESTART_SENDS)
    return browser, page, errors


def test_pause_restart_retention_and_resume(direct_server_with_data, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    server = direct_server_with_data
    url, data_dir = server["url"], server["data_dir"]
    evidence = _evidence_dir(data_dir, "pause-restart-resume")
    model = _ScriptedModel(monkeypatch)
    server["stop_server"]()
    _seed_roots(data_dir, (ALPHA, BRAVO, CHARLIE))
    # Pause leaves ALPHA's sent call with the provider (owner S1), and that send keeps its place on the
    # one local endpoint until the provider answers (#5130: one request at a time unless a number is chosen). BRAVO's
    # first call has to reach the endpoint while ALPHA's is still held: two places for that overlap; the one worker
    # still keeps CHARLIE queued.
    settings_path = data_dir / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings_path.write_text(json.dumps({**settings, "OUROBOROS_MODEL_MAX_CONCURRENCY": 2}), encoding="utf-8")
    server["start_server"]()
    _resume_after_app_stop(url, ALPHA, BRAVO, CHARLIE)
    record: dict = {}
    try:
        with sync_playwright() as pw:
            browser, page, errors = _launch(pw)

            def shot(name):
                page.screenshot(path=str(evidence / f"{name}.png"))

            try:
                # 1) ALPHA genuinely runs, its first model call in flight; Pause from its card.
                assert model.alpha_sent.wait(90), "ALPHA never reached its first model call"
                _open_chat(page, url)
                _wait(lambda: _phase(page, url, ALPHA) == "working", 30, "ALPHA working")
                actions = _menu_action(page, _card(page, ALPHA).locator("[data-cancel-run]"), "pause")
                assert actions == ["finalize", "hurry", "pause", "stop_now"]
                toast = page.locator(".toast").last
                expect(toast).to_contain_text("Pausing", timeout=15_000)
                # The toast does not promise that an already-sent call will finish.
                expect(toast).to_contain_text("running work stops at its last saved point")
                expect(toast).not_to_contain_text("already sent")
                shot("00-pause-toast")
                # Pause saves ALPHA at its last ready point while the provider still holds the call.
                _wait(lambda: _fence(data_dir, ALPHA).get("state") == "paused", 60, "ALPHA's tree saved")
                assert model.bravo_sent.wait(60), "BRAVO never started after ALPHA parked"
                # Both calls at the provider at once: BRAVO's first call arrived while ALPHA's was held unanswered,
                # and ALPHA's still is (only the release below or its own bound ends it).
                record["overlap"] = model.alpha_facts()
                assert record["overlap"] == {
                    "alpha_hold": "held", "bravo_met": "held", "alpha_reply": ""}, record["overlap"]
                _wait(lambda: _phase(page, url, ALPHA) == "budget_paused", 30, "ALPHA paused")
                assert _phase(page, url, CHARLIE) == "queued"
                expect(_chip(page, ALPHA)).to_have_text("Paused", timeout=30_000)
                expect(_card(page, ALPHA).locator("[data-resume-run]")).to_be_visible()
                expect(_card(page, BRAVO).locator("[data-live-phase]")).to_have_text("Working", timeout=30_000)
                shot("01-paused-while-its-call-was-sent")
                # The Pause claims nothing about that send: the server's ledger holds exactly one ALPHA attempt
                # still dispatched, the held call's.
                held = [row for row in _attempts(data_dir, ALPHA) if row.get("state") == "dispatched"]
                assert len(held) == 1, [row["attempt_id"] for row in held]
                held = held[0]
                record["held_attempt"] = held["attempt_id"]

                # 2) Released, the abandoned call's late tool-call answer is written whole to its open stream while
                # BRAVO's call is still at the provider. The run must show one of the two outcomes Pause leaves open
                # for that attempt (``_late_outcome``); either way its tool call never runs and ALPHA stays saved.
                model.alpha_release.set()
                assert model.alpha_answered.wait(10), "ALPHA's held call never answered once released"
                record["late_answer"] = model.alpha_facts()
                assert record["late_answer"] == {
                    "alpha_hold": "released", "bravo_met": "held", "alpha_reply": "SSE written"}, record["late_answer"]
                _wait(lambda: any(row["attempt_id"] == held["attempt_id"] and row.get("state") != "dispatched"
                                  for row in _attempts(data_dir, ALPHA)), 15, "ALPHA's sender ending its held attempt")
                time.sleep(5)  # room for an unwanted late tool run, settlement or kept reply
                late = next(row for row in _attempts(data_dir, ALPHA) if row["attempt_id"] == held["attempt_id"])
                record["late_settlement"] = {key: late.get(key) for key in ("state", "settle_reason", "reason")}
                record["late_outcome"], record["late_outcome_facts"] = _late_outcome(data_dir, held, late)
                assert _fence(data_dir, ALPHA)["state"] == "paused" and _phase(page, url, ALPHA) == "budget_paused"
                assert _task(page, url, ALPHA)["status"] == "scheduled"
                assert "list_available_tools" not in _tool_names(data_dir, ALPHA)

                # 3) The ONE shared Restart confirmation, from both surfaces.
                dialog, title, body = _restart_dialog(page, page.locator('[data-chat-command="restart"]'))
                assert title == "Restart agent"
                # One line says what happens; the retention policy is behind the dialog's Details.
                assert body == "Running tasks stop and continue after the restart."
                policy = _restart_policy(dialog)
                assert "Tasks already paused stay paused" in policy
                assert "Runnable ones return to the queue" in policy
                assert "still pausing" not in body and "could not be read" not in body
                shot("02-header-restart-confirm")
                dialog.locator(".ui-modal-actions [data-confirm-cancel]").click()
                expect(dialog).to_be_hidden()
                record["header_body"] = body
                close_place(page)
                page.locator('[data-nav-page="settings"]').click()
                skills = data_dir.parent / "skills-restart-fixture"  # a restart-required field (the cap is live)
                skills.mkdir(exist_ok=True)
                open_settings(page, "skill-sources", timeout=30_000)
                saved = commit_row(page, "OUROBOROS_SKILLS_REPO_PATH", str(skills), timeout=30_000)
                assert saved.startswith("Saved · applies after restart"), saved
                # The restart that waits is a line of Ouroboros's card on the Settings home, with its own Restart.
                open_settings(page, "", timeout=30_000)
                page.locator('[data-settings-overview-row]').click()
                page.locator('[data-being-count]').click()
                restart = page.locator('#page-settings [data-settings-card] [data-needs="restart"] [data-need-action]')
                expect(restart).to_be_visible(timeout=30_000)
                dialog, s_title, s_body = _restart_dialog(page, restart)
                assert (s_title, s_body, _restart_policy(dialog)) == (title, body, policy), \
                    "header and Settings must open the SAME confirmation"
                shot("03-settings-restart-confirm")
                dialog.locator(".ui-modal-actions [data-confirm-cancel]").click()
                expect(dialog).to_be_hidden()
                assert page.evaluate("window.__restartSends") == 0, "a cancelled confirmation sent /restart"
                close_place(page)
                _restart_dialog(page, page.locator('[data-chat-command="restart"]'))

                # 4) The real owner Restart; the page stays open across the new generation.
                # Restart returns active work and the runnable queue (owner S1, quiz
                # d2f7532b): BRAVO continues from its saved state under its own id and
                # CHARLIE is admitted as ordinary queued work; the owner's Pause still
                # holds ALPHA (a Restart grants no execution authority).
                _owner_restart(page, url, data_dir)
                bravo, charlie = (_wait(lambda t=t: (lambda row: row if row["status"] == "completed" else None)(
                    _task(page, url, t)), 120, f"{t} completed after the Restart") for t in (BRAVO, CHARLIE))
                time.sleep(8)  # room for an unwanted automatic resume to dispatch on the idle worker
                alpha = _task(page, url, ALPHA)
                record["after_restart"] = {name: {
                    key: t.get(key) for key in ("status", "reason_code", "cancel_origin", "continuation_offer",
                                                "root_task_id", "continued_by")}
                    for name, t in (("alpha", alpha), ("bravo", bravo), ("charlie", charlie))}
                assert alpha["status"] == "scheduled" and alpha["reason_code"] == "owner_paused", alpha["status"]
                assert _fence(data_dir, ALPHA)["state"] == "paused"
                assert _phase(page, url, ALPHA) == "budget_paused"
                assert model.main_calls("ALPHA") == 1, "a paused root was resumed without the owner"
                assert "list_available_tools" not in _tool_names(data_dir, ALPHA)
                assert bravo["root_task_id"] == BRAVO and not bravo.get("continued_by")
                assert model.main_calls("BRAVO") == 2 and model.main_calls("SUCCESSOR") == 0, \
                    "BRAVO returns under its own id, never as a Continue successor"
                assert model.main_calls("CHARLIE") == 1
                assert not _events(data_dir, "owner_continue_admitted")
                expect(_chip(page, ALPHA)).to_have_text("Paused", timeout=60_000)
                expect(_card(page, ALPHA).locator("[data-resume-run]")).to_be_visible()
                for task_id in (BRAVO, CHARLIE):
                    expect(_chip(page, task_id)).to_have_text("Done", timeout=60_000)
                # The room's word; who paused is said on its card and its row, never in the header.
                expect(page.locator("#chat-status")).to_have_text("Paused", timeout=30_000)
                shot("06-after-restart-chat")
                panel = _open_activity(page)
                expect(panel.locator(".activity-row", has_text="Batch4 Alpha")).to_contain_text("paused", timeout=30_000)
                expect(panel).not_to_contain_text("held after Restart")
                shot("07-after-restart-activity")

                # 5) The owner's Resume from ALPHA's chat card.
                close_place(page)
                shot("08-paused-card-before-resume")
                resume = _card(page, ALPHA).locator("[data-resume-run]")
                expect(resume).to_be_visible()
                actions = _menu_actions(page, _card(page, ALPHA).locator("[data-cancel-run]"),
                                        evidence / "08-paused-card-menu.png")
                assert actions == ["stop_now"], "Resume is direct on the card, not duplicated in its menu"
                resume.click()
                expect(page.locator(".toast").last).to_contain_text("Resuming", timeout=15_000)
                _wait(lambda: _task(page, url, ALPHA)["status"] == "completed", 120, "ALPHA completed")
                assert model.main_calls("ALPHA") == 2, "Resume sends ALPHA's work once, without replaying the held call"
                assert "list_available_tools" not in _tool_names(data_dir, ALPHA)
                # The abandoned answer's tool call is never adopted: no message of ALPHA's calls carries its id.
                assert "call_inventory" not in model.carried_calls("ALPHA"), model.carried_calls("ALPHA")
                close_place(page)
                expect(_card(page, ALPHA).locator("[data-live-phase]")).to_have_text("Done", timeout=60_000)
                shot("09-resumed-completed")
                assert errors == []
            except Exception:
                shot("failure")
                raise
            finally:
                record["page_errors"] = list(errors)
                browser.close()
    finally:
        model.alpha_release.set()
        model.teardown.set()
        record["model_calls"] = list(model.calls)
        (evidence / "record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


@pytest.mark.parametrize("returned_work", [False, True], ids=["text-only", "tool-work"])
def test_owner_restart_returns_running_work_under_its_own_id(direct_server_with_data, monkeypatch, returned_work):
    """Owner S1 (quiz d2f7532b): the owner's Restart returns active work. A running root
    with saved working state continues under its OWN id in the next generation,
    in its own folder and chat: no Continue is offered and no successor exists."""
    from playwright.sync_api import expect, sync_playwright

    server = direct_server_with_data
    url, data_dir = server["url"], server["data_dir"]
    evidence = _evidence_dir(data_dir, "restart-returns-running-" + ("work" if returned_work else "text"))
    model = _ScriptedModel(monkeypatch, returned_work=returned_work)
    server["stop_server"]()
    workspace = data_dir.parent / "returned-work"
    workspace.mkdir()
    _seed_roots(data_dir, (BRAVO,), workspace=workspace)
    server["start_server"]()
    _resume_after_app_stop(url, BRAVO)
    record: dict = {}
    try:
        with sync_playwright() as pw:
            browser, page, errors = _launch(pw)

            def shot(name):
                page.screenshot(path=str(evidence / f"{name}.png"))

            try:
                assert model.bravo_sent.wait(90), "BRAVO never reached its model call"
                _open_chat(page, url)
                _wait(lambda: _phase(page, url, BRAVO) == "working", 30, "BRAVO working")
                before = _task(page, url, BRAVO)
                _restart_dialog(page, page.locator('[data-chat-command="restart"]'))
                _owner_restart(page, url, data_dir)
                done = _wait(lambda: (lambda t: t if t["status"] in {"completed", "failed", "cancelled"} else None)(
                    _task(page, url, BRAVO)), 180, "BRAVO settled after the Restart")
                record["bravo"] = {key: done.get(key) for key in (
                    "status", "reason_code", "cancel_origin", "continuation_offer", "continued_by", "chat_id",
                    "root_task_id", "workspace_root", "workspace_mode")}
                assert done["status"] == "completed" and done["root_task_id"] == BRAVO, record["bravo"]
                assert not done.get("cancel_origin") and not done.get("continued_by")
                assert (done.get("continuation_offer") or {}).get("eligible") is not True
                assert model.main_calls("BRAVO") >= 2 and model.main_calls("SUCCESSOR") == 0, model.calls
                assert not _events(data_dir, "owner_continue_admitted")
                # The returned attempt does its own work: its tool runs under BRAVO's id.
                assert ("list_available_tools" in _tool_names(data_dir, BRAVO)) is returned_work
                assert done["chat_id"] == before["chat_id"] == 1
                assert done["workspace_root"] == before["workspace_root"] == str(workspace)
                assert done["workspace_mode"] == before["workspace_mode"] == "external"
                expect(_chip(page, BRAVO)).to_have_text("Done", timeout=60_000)
                expect(_card(page, BRAVO).locator("[data-continue-task]")).to_have_count(0)
                expect(page.locator(".chat-bubble").get_by_text("OK", exact=True).last).to_be_visible(timeout=60_000)
                expect(page.locator("#chat-status")).not_to_contain_text("Working", timeout=60_000)
                shot("01-returned-and-completed")

                page.reload(wait_until="domcontentloaded")
                page.wait_for_selector("#page-chat", timeout=30_000)
                expect(_chip(page, BRAVO)).to_have_text("Done", timeout=30_000)
                expect(_card(page, BRAVO).locator("[data-continue-task]")).to_have_count(0)
                expect(page.locator(".chat-bubble").get_by_text("OK", exact=True).last).to_be_visible()
                shot("02-done-after-reload")
                assert errors == []
            except Exception:
                shot("failure")
                raise
            finally:
                record["page_errors"] = list(errors)
                browser.close()
    finally:
        model.teardown.set()
        record["model_calls"] = list(model.calls)
        (evidence / "record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def test_continue_after_a_crash_rejoins_a_lost_answer_and_survives_reload(direct_server_with_data, monkeypatch):
    from playwright.sync_api import expect, sync_playwright

    from ouroboros.server_process import read_service_bindings

    server = direct_server_with_data
    url, data_dir = server["url"], server["data_dir"]
    evidence = _evidence_dir(data_dir, "continue-after-crash")
    model = _ScriptedModel(monkeypatch)
    server["stop_server"]()
    _seed_roots(data_dir, (DELTA,))
    server["start_server"]()
    _resume_after_app_stop(url, DELTA)
    record: dict = {}
    try:
        assert model.delta_sent.wait(90), "DELTA never reached its model call"
        # The server process dies with DELTA running (a crash, not a stop door).
        os.kill(int(read_service_bindings(data_dir)["main"]["pid"]), signal.SIGKILL)
        server["stop_server"]()  # reaps the orphaned worker tree
        server["start_server"]()
        with sync_playwright() as pw:
            browser, page, errors = _launch(pw)

            def shot(name):
                page.screenshot(path=str(evidence / f"{name}.png"))

            try:
                _open_chat(page, url)
                # Owner S1: after an application crash the saved work is shown and
                # waits under its own id for the owner's Resume; nothing continues by itself.
                held = _wait(lambda: (lambda t: t if t.get("reason_code") == "saved_work_hold" else None)(
                    _task(page, url, DELTA)), 60, "DELTA's saved work held after the crash")
                record["held"] = {key: held.get(key) for key in ("status", "reason_code", "cancel_origin",
                                                                 "continuation_offer")}
                assert held["status"] == "scheduled" and not held.get("cancel_origin")
                card = _card(page, DELTA)
                expect(_chip(page, DELTA)).to_contain_text("Paused", timeout=60_000)
                expect(card.locator("[data-continue-task]")).to_have_count(0)
                resume = card.locator("[data-resume-run]")
                expect(resume).to_be_visible()
                assert model.main_calls("DELTA") == 1, "an application crash never continues work by itself"
                shot("01-held-after-crash")
                # Activity names the same hold as held after the stop, never as a money pause.
                held_row = _open_activity(page).locator(".activity-row", has_text="Batch4 Delta")
                expect(held_row).to_contain_text("Paused · Saved when the app stopped", timeout=30_000)
                expect(held_row).not_to_contain_text("budget")
                shot("01b-held-after-crash-activity")
                close_place(page)
                expect(resume).to_be_visible(timeout=30_000)
                resume.click()
                expect(page.locator(".toast").last).to_contain_text("Resuming", timeout=15_000)
                _wait(lambda: model.main_calls("DELTA") == 2, 90, "DELTA resumed under its own id")
                assert _task(page, url, DELTA)["status"] == "running"

                # Its worker process dies (SIGKILL) while the application stays up, twice. The first such death takes
                # the task's one retry, from its saved state: that it once died with the application was no crash of
                # its worker (#6320). The second is terminal and Continue is its manual path.
                # The pool's other live worker is the conversation lane's ready spare (#2654):
                # the kill names DELTA's own carrier, never "the" worker of the pool.
                from tests._shared import live_worker_pids

                def kill_carrier(but=None):
                    carriers = _wait(lambda: (lambda rows: rows if any(
                        task == DELTA and pid and pid != but for task, pid in rows) else None)(_carriers(data_dir)),
                        30, "DELTA's carrier in its RUNNING row")
                    workers = live_worker_pids(data_dir)
                    record.setdefault("workers", []).append({"carriers": carriers, "live": sorted(workers)})
                    # One row, one live carrier: never a second actor for DELTA, nothing else running.
                    assert [task for task, _pid in carriers] == [DELTA], record["workers"]
                    carrier = carriers[0][1]
                    assert carrier in workers, record["workers"]
                    os.kill(carrier, signal.SIGKILL)
                    return carrier

                lost = kill_carrier()
                _wait(lambda: model.main_calls("DELTA") == 3, 90, "DELTA going on by itself after its worker's first death")
                assert _task(page, url, DELTA)["status"] == "running"
                kill_carrier(but=lost)
                delta = _wait(lambda: (lambda t: t if t["status"] == "failed" else None)(_task(page, url, DELTA)),
                              120, "DELTA settled by its worker's death")
                record["delta"] = {key: delta.get(key) for key in ("status", "reason_code", "cancel_origin",
                                                                   "continuation_offer")}
                assert delta["reason_code"] == "worker_crash_retry_exhausted", record["delta"]
                assert (delta.get("continuation_offer") or {}).get("eligible") is True
                # Opened afresh, as after a reboot: the settled card is rebuilt from its
                # history rows, which carry the offer.
                page.reload(wait_until="domcontentloaded")
                page.wait_for_selector("#page-chat", timeout=30_000)
                card = _card(page, DELTA)
                button = card.locator("[data-continue-task]")
                expect(button).to_have_text("Continue", timeout=60_000)
                shot("02-continue-offered")

                dropped: list[int] = []

                def lose_answer(route):
                    dropped.append(route.fetch().status)  # the admission lands server-side...
                    route.abort()                          # ...and its answer never arrives

                page.route(f"**/api/tasks/{DELTA}/continue", lose_answer)
                button.click()
                expect(page.locator(".toast").last).to_contain_text("Continue not confirmed", timeout=15_000)
                # A lost answer never strands the card: it offers the same Continue again, or the
                # settled card's rows have already named the successor (task_continue.js).
                page.wait_for_function("b => !b.disabled || Boolean(b.dataset.continueSuccessor)",
                                       arg=button.element_handle(), timeout=15_000)
                assert dropped == [200]
                page.unroute(f"**/api/tasks/{DELTA}/continue")
                offer = _task(page, url, DELTA).get("continuation_offer") or {}
                successor = offer.get("successor_task_id")
                assert successor and offer.get("refusal") == "already_continued", offer
                shot("03-continue-answer-lost")
                # A press on a still-offered Continue retries the very admission; a disabled
                # button ignores it, exactly as for the owner.
                retried = button.evaluate("b => { const offered = !b.disabled; b.click(); return offered; }")
                expect(button).to_have_text("Continued", timeout=15_000)
                expect(button).to_have_attribute("data-continue-successor", successor)
                if retried:
                    expect(page.locator(".toast").last).to_contain_text("Continue accepted.")
                nonce = page.evaluate(f"localStorage.getItem('ouro_continue_nonce:{DELTA}')")
                assert nonce
                shot("04-continue-retry-same-successor")

                page.reload(wait_until="domcontentloaded")
                page.wait_for_selector("#page-chat", timeout=30_000)
                card = _card(page, DELTA)
                card.wait_for(state="attached", timeout=30_000)
                button = card.locator("[data-continue-task]")
                # The replayed history rows carry the offer: the collapsed card
                # points to its successor without being opened.
                expect(button).to_have_text("Continued", timeout=30_000)
                expect(button).to_have_attribute("data-continue-successor", successor)
                expect(button).to_be_disabled()
                assert card.locator(":scope > [data-live-summary-button] [data-live-disclosure]").get_attribute("aria-expanded") != "true"
                assert page.evaluate(f"localStorage.getItem('ouro_continue_nonce:{DELTA}')") == nonce
                shot("05-continue-after-reload")
                admitted = [row["task_id"] for row in _events(data_dir, "owner_continue_admitted")
                            if row.get("predecessor_task_id") == DELTA]
                assert admitted == [successor], admitted
                succ = _task(page, url, successor)
                record["successor"] = {key: succ.get(key) for key in ("status", "chat_id", "root_task_id")}
                assert succ["chat_id"] == 1 and succ["root_task_id"] == successor
                assert errors == []
            except Exception:
                shot("failure")
                raise
            finally:
                record["page_errors"] = list(errors)
                browser.close()
    finally:
        model.teardown.set()
        record["model_calls"] = list(model.calls)
        (evidence / "record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")


def test_the_whole_tree_pause_is_offered_only_on_a_root(direct_server_with_data, monkeypatch):
    """F14: the shared menu offered Pause on a child's Activity row, which the server
    refuses (``not_a_root_task``). The root's row and card keep it; a child's row
    offers its other actions but not a Pause that would not name its own tree."""
    from playwright.sync_api import sync_playwright

    server = direct_server_with_data
    url, data_dir = server["url"], server["data_dir"]
    evidence = _evidence_dir(data_dir, "pause-root-only")
    model = _ScriptedModel(monkeypatch)
    child = "b4-delta-child"
    server["stop_server"]()
    _seed_roots(data_dir, (DELTA,), children={child: DELTA})
    server["start_server"]()
    _resume_after_app_stop(url, DELTA, child)
    record: dict = {}
    try:
        with sync_playwright() as pw:
            browser, page, errors = _launch(pw)
            try:
                assert model.delta_sent.wait(90), "DELTA never reached its model call"
                _open_chat(page, url)
                _wait(lambda: _phase(page, url, DELTA) == "working", 30, "DELTA working")
                # The root's own Stop: its helper's card stands inside the root's and has one too.
                record["card_actions"] = _menu_actions(page, _card(page, DELTA).locator(":scope > .chat-live-foot [data-cancel-run]"),
                                                       evidence / "01-root-card-menu.png")
                assert record["card_actions"] == ["finalize", "hurry", "pause", "stop_now"]
                panel = _open_activity(page)
                root_row = panel.locator(f'[data-act="task-control"][data-id="{DELTA}"]')
                child_row = panel.locator(f'[data-act="task-control"][data-id="{child}"]')
                child_row.wait_for(state="visible", timeout=30_000)
                assert root_row.get_attribute("data-root") == "1" and child_row.get_attribute("data-root") is None
                record["child_actions"] = _menu_actions(page, child_row, evidence / "02-child-row-menu.png")
                assert record["child_actions"] == ["finalize", "hurry", "stop_now"]
                record["root_actions"] = _menu_actions(page, root_row, evidence / "03-root-row-menu.png")
                assert record["root_actions"] == ["finalize", "hurry", "pause", "stop_now"]
                # The server agrees: a child's Pause is refused and nothing is fenced.
                refused = page.request.post(f"{url}/api/tasks/{child}/pause", data={"request_id": "child-pause-1"})
                record["child_pause_http"] = [refused.status, refused.json()]
                assert refused.status == 409 and refused.json().get("reason_code") == "not_a_root_task"
                assert not _fence(data_dir, DELTA)
                assert errors == []
            finally:
                record["page_errors"] = list(errors)
                browser.close()
    finally:
        model.teardown.set()
        record["model_calls"] = list(model.calls)
        (evidence / "record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
