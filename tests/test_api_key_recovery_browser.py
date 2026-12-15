"""The real server and SPA keep a refused API turn actionable across restarts."""

import json
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from typing import NamedTuple
from uuid import uuid4

import pytest

from devtools.benchmarks.common.server_runner import _api
from tests._shared import producer_evidence_dir
from tests.candidate_checkout import case_checkout
from tests.system_e2e.harness import (
    MOCK_SLUG, ArtifactOracle, ModelGate, ScriptedStubModel, StubHttpError, body_text, classify_call,
    keyless_settings, start_server, wait_durable_result, wait_until,
)
from tests.ui_console_errors import PageErrors


pytestmark = pytest.mark.ui_browser
MAIN = "FIXTURE_API_KEY_MAIN"
WORK = "FIXTURE_API_KEY_WORK"
RECOVERED = "The same work continued after the provider refused its key."
LIGHT_MODEL = "fixture-light"
AVAILABLE_MODEL = "available-model"
DESKTOP = {"width": 1000, "height": 681}
PHONE = {"width": 390, "height": 844}
# The most available editors of each wait identity this document held at a paint boundary.
EDITOR_WATCH = """(() => {
    const most = window.__waitEditors = {};
    const count = () => {
        const seen = {};
        for (const row of document.querySelectorAll('#chat-messages [data-wait-id]')) {
            if (!row.closest('[hidden], [inert]')) seen[row.dataset.waitId] = (seen[row.dataset.waitId] || 0) + 1;
        }
        for (const [key, n] of Object.entries(seen)) most[key] = Math.max(most[key] || 0, n);
    };
    new MutationObserver(count).observe(document, { subtree: true, childList: true, attributes: true, attributeFilter: ['hidden', 'inert'] });
})()"""


@pytest.fixture(params=["chromium", "webkit"])
def engine_browser(request, ui_candidate_checkout):
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    engine = request.param
    source = Path(__file__).resolve().parents[1]
    with case_checkout(source, ui_candidate_checkout) as candidate, sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        try:
            yield engine, browser, candidate
        finally:
            browser.close()


class _Post(NamedTuple):
    marker: str
    kind: str
    model: str
    status: int
    streamed: bool
    has_tools: bool


class _RefusingProvider(ScriptedStubModel):
    def __init__(self, *, gate=None):
        super().__init__(final_answer=RECOVERED, model_ids=[AVAILABLE_MODEL, LIGHT_MODEL], gate=gate)
        self.requests = []

    def _answer(self, body, seq):
        text, model = body_text(body), body.get("model")
        kind = classify_call(body)
        marker = next((label for label in (WORK, MAIN) if label in text), "")
        if "[Transport recovery]" in text:
            kind = "unexpected transport recovery"
        outcome = 200 if model in {LIGHT_MODEL, AVAILABLE_MODEL} else 401 if marker == MAIN else 402
        # Unlike ScriptedStubModel.calls, this includes every refused POST. Only the
        # separately pinned Light model may make auxiliary calls without entering the solve transcript.
        self.requests.append(_Post(marker, kind, model, outcome, bool(body.get("stream")), bool(body.get("tools"))))
        if outcome != 200:
            raise StubHttpError(outcome, "Synthetic API refusal")
        return super()._answer(body, seq)

    def assert_solve_posts(self, billing_count=0, *, switched=False):
        expected = [_Post(MAIN, "agent", "mock-model", 401, True, True)]
        expected += [_Post(WORK, "agent", "mock-model", 402, True, True)] * billing_count
        if switched:
            expected.append(_Post(WORK, "agent", AVAILABLE_MODEL, 200, True, True))
        with self._lock:
            assert [row for row in self.requests if row.model != LIGHT_MODEL] == expected, self.requests


def _live_wait(oracle, task_id, *, after_attempt=0, excluding=""):
    result = oracle.task_result(task_id)
    assert result.get("status") not in {"cancelled", "failed", "completed"}, result
    return next((row for row in result.get("model_waits", {}).values()
                 if row["state"] == "waiting" and row["task_attempt"] > after_attempt
                 and row["wait_id"] != excluding), None)


def _check_wait(row, reason):
    assert row["refusal_code"] == reason and row["requires_owner_action"] is True, row
    assert row["auto_continue"] is False and row["availability_observation"] == "unavailable", row
    assert row["connection"] == "openai-compatible" and not row.get("reset_at"), row
    assert row["model"] == MOCK_SLUG, row


def _action_card(page, task_id):
    return page.locator(f'#chat-messages .owner-action[data-owner-action="{task_id}"]')


def _task_card(page, task_id):
    return page.locator(f'#chat-messages .chat-live-card[data-task-id="{task_id}"]:not(.subagent)')


def _evidence(page, frames, label, *, feed=None):
    """The page as the person saw it, before the next expectation can fail."""
    try:
        page.screenshot(path=str(frames / f"{label}.png"), animations="disabled")
        text = (feed if feed is not None else page.locator('#chat-messages')).aria_snapshot()
    except Exception as exc:  # evidence never decides the verdict
        text = f"evidence unavailable: {type(exc).__name__}: {exc}"
    (frames / f"{label}.aria.txt").write_text(text, encoding="utf-8")


def _card(page, host, row, *, title):
    """``host`` shows this exact wait, and its one Stop… is enabled.

    Native Main turns and managed roots explicitly admitted to Main both mount a task card. A held Resume
    or Project mirror can stand in System instead. The caller chooses the exact surface, never the first match."""
    from playwright.sync_api import expect

    selector = f'[data-wait-id="{row["wait_id"]}"]'
    wait = host.locator(selector)
    expect(wait.locator('[data-wait-reason]')).to_have_text(title, timeout=30_000)
    expect(host.locator(selector + ':not([inert])')).to_be_visible(timeout=30_000)
    expect(wait.locator('[data-wait-model]')).to_have_text('mock-model · OpenAI-compatible endpoint')
    expect(wait.get_by_role('button', name='Accounts', exact=True)).to_be_visible()
    expect(wait.get_by_role('button', name='Try again', exact=True)).to_be_enabled()
    expect(wait.get_by_role('button', name='Change model or account', exact=True)).to_be_enabled()
    expect(wait.get_by_role('button', name='Sign in again', exact=True)).to_be_hidden()
    expect(wait.locator('[data-wait-reset]')).to_contain_text('Check the key or billing in Accounts')
    expect(wait.locator('[data-wait-auto]')).to_be_hidden()
    stop = host.get_by_role('button', name='Stop…', exact=True)
    expect(stop).to_have_count(1)
    expect(stop).to_be_enabled()
    return wait, stop


def _only_native_editor(page, task_id, row):
    """Assert this exact wait identity, including the census's otherwise competing System door."""
    from playwright.sync_api import expect

    feed = page.locator('#chat-messages')
    wait = _task_card(page, task_id).locator(f'[data-wait-id="{row["wait_id"]}"]')
    expect(wait).to_have_count(1)
    expect(feed.locator(f'[data-wait-id="{row["wait_id"]}"]')).to_have_count(1)
    expect(_action_card(page, task_id)).to_have_count(0)
    most = page.evaluate("() => window.__waitEditors")
    assert most.get(row["wait_id"]) == 1, most
    return wait


def _one_editor(page, task_id, row):
    """Main's pill reaches the native editor from far back and focuses the wait row itself."""
    from playwright.sync_api import expect

    feed = page.locator('#chat-messages')
    wait = _only_native_editor(page, task_id, row)
    # Give the short feed room to scroll without enlarging the scrollport itself.
    spacer = feed.evaluate_handle("""el => {
        const spacer = document.createElement('div');
        spacer.style.cssText = 'flex: none; height: 3000px';
        spacer.setAttribute('aria-hidden', 'true');
        el.prepend(spacer);
        return spacer;
    }""")
    try:
        pill = page.locator('#page-chat .chat-question-nav')
        wait.evaluate("""node => {
            const el = node.closest('#chat-messages');
            el.scrollTop += node.getBoundingClientRect().top - el.getBoundingClientRect().top - el.clientHeight / 3;
        }""")
        expect(wait).to_be_in_viewport()
        expect(pill).to_be_hidden()
        before, after = feed.evaluate("el => { const before = el.scrollTop; el.scrollTop = 0; return [before, el.scrollTop]; }")
        assert before > 0 and after == 0, (before, after)
        expect(wait).not_to_be_in_viewport()
        expect(wait).not_to_be_focused()
        expect(pill).to_be_visible()
        expect(pill.locator('.chat-question-nav-count')).to_have_text('1')
        expect(pill.locator('.chat-question-nav-arrow.down')).to_have_count(1)
        pill.click()
        expect(wait).to_be_focused()
        expect(wait).to_be_in_viewport()
    finally:
        spacer.evaluate('el => el.remove()')
        spacer.dispose()
    expect(_action_card(page, task_id)).to_have_count(0)
    return wait


@contextmanager
def _page(browser, errors):
    # One document per page. No reload cancels an own-origin fetch in this journey.
    page = errors.watch(browser.new_page(viewport=DESKTOP, reduced_motion="reduce", locale="en-US"),
                        navigates=False)
    try:
        yield page
    finally:
        page.close()


def _main_turn(page, socket, oracle):
    def opening(payload):
        try:
            frame = json.loads(payload)
        except (TypeError, ValueError):
            return False
        return isinstance(frame, dict) and frame.get("type") == "chat" and frame.get("content") == MAIN

    page.locator('#chat-input').fill(MAIN)
    with socket.expect_event('framesent', predicate=opening) as sent:
        page.locator('#chat-send').click()
    message_id = json.loads(sent.value)["client_message_id"]
    task = wait_until(lambda: next((row["task"] for row in oracle.events("task_received")
        if (row.get("task", {}).get("metadata", {}).get("origin_message_ref") or {}).get("client_message_id") == message_id), None), 60)
    assert task and task.get("_is_direct_chat") is True and task["chat_id"] == 1, task
    return task["id"]


def _without_attention(route):
    response = route.fetch()
    if not response.ok:
        route.fulfill(response=response)
        return
    state = response.json()
    state.pop("main_attention", None)
    state["main_attention_complete"] = False
    headers = {key: value for key, value in response.headers.items() if key.lower() not in {"content-encoding", "content-length"}}
    route.fulfill(response=response, headers=headers, json=state)


def _project_wait_survives_socket_loss(page, server, project, task_id, row, observe, frames):
    """Use the real Project, sever only its socket, and keep real session HTTP reachable."""
    from playwright.sync_api import expect

    ends = []
    disconnected = False

    def attach(route):
        if disconnected:
            route.close(code=1000, reason="Synthetic outage")
        else:
            ends.append((route, route.connect_to_server()))

    page.route_web_socket("**/ws", attach)
    page.route("**/api/state*", _without_attention)
    page.on("request", observe)
    page.goto(server.base_url, wait_until="domcontentloaded")
    page.locator(f'.nav-project-row[data-project-id="{project["id"]}"]').click(timeout=30_000)
    feed = page.locator(f'[id="pchat-{project["id"]}-messages"]')
    selector = f'[data-wait-id="{row["wait_id"]}"]'
    wait = feed.locator(f'.chat-live-card[data-task-id="{task_id}"] {selector}')
    expect(wait).to_be_visible(timeout=30_000)
    expect(wait).not_to_have_attribute("inert", "", timeout=30_000)
    expect(feed.locator(selector)).to_have_count(1)
    wait.locator('[data-wait-change]').click()
    draft = wait.locator('[data-model-role-model]')
    draft.fill('unsent-native-project-model')
    draft.evaluate('el => { window.__nativeDraft = el; }')
    expect(draft).to_be_focused()
    assert ends, "the Project browser never established its real WebSocket"
    disconnected = True
    route, peer = ends[-1]
    peer.close(code=1000, reason="Synthetic outage")
    route.close(code=1000, reason="Synthetic outage")
    expect(wait).to_have_attribute("inert", "", timeout=30_000)
    assert page.request.get(server.base_url + '/api/state').ok, "the outage must not disable the HTTP control path"
    # HTMLElement.click() can dispatch under inert. Check that even this reaches no decision POST.
    wait.evaluate("node => { node.querySelector('[data-wait-retry]').click(); node.querySelector('[data-wait-apply]').click(); }")
    expect(draft).to_have_value('unsent-native-project-model')
    _evidence(page, frames, 'project-ws-withheld', feed=feed)
    disconnected = False
    expect(wait).not_to_have_attribute("inert", "", timeout=30_000)
    assert len(ends) >= 2, "only a subsequent connected room census restores the Project editor"
    assert draft.evaluate('el => el === window.__nativeDraft')
    expect(draft).to_have_value('unsent-native-project-model')
    _evidence(page, frames, 'project-ws-reconciled', feed=feed)


def _capture_wait(page, action, frames, label):
    # The owner's window at 110 %: CSS zoom stands in for the page zoom (as test_chat_input_sizing_browser.py does).
    for viewport, zoom in ((DESKTOP, ""), (DESKTOP, "1.1"), (PHONE, "")):
        page.set_viewport_size(viewport)
        page.evaluate("z => { document.documentElement.style.zoom = z; }", zoom)
        for theme in ("light", "dark"):
            page.evaluate("theme => window.ouroTheme.set(theme)", theme)
            page.wait_for_function("theme => document.documentElement.dataset.theme === theme", arg=theme)
            action.scroll_into_view_if_needed()
            for area in (page.locator('#chat-messages'), action.locator('.model-wait-row')):
                assert area.evaluate('el => el.scrollWidth <= el.clientWidth + 1'), (label, viewport, zoom, theme, area)
            size = f"{viewport['width']}-110" if zoom else f"{viewport['width']}"
            page.screenshot(path=str(frames / f"{label}-{size}-{theme}.png"), animations="disabled")
    page.evaluate("() => { document.documentElement.style.zoom = ''; }")
    page.set_viewport_size(DESKTOP)


def _post_to(page, server, path):
    return page.expect_response(lambda response: response.url == server.base_url + path
                                and response.request.method == 'POST')


def _decision_response(response, task_id, row, action):
    body, answer = response.request.post_data_json, response.json()
    assert response.ok and answer["ok"] is True, answer
    assert body["decision_id"] == f'model_wait:{task_id}:{row["wait_id"]}' and body["revision"] == row["revision"], body
    assert body["action"] == action and body["request_id"], body
    assert answer["wait"]["wait_id"] == row["wait_id"], answer
    return body


def _saved_hold(oracle, work_id, before):
    """A plain server stop (SIGTERM, no Restart transaction) names no ``return_ids``: the waiting work's saved
    attempt is held for an explicit Resume (``restart_retention.recover_saved_running``). A new refusal before that
    Resume would be the stop re-sending the refused request in the owner's place."""
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact

    early = _live_wait(oracle, work_id, after_attempt=before["task_attempt"], excluding=before["wait_id"])
    assert early is None, ("the stop re-sent the refused request before any Resume", early)
    rows = oracle.pending_rows(work_id)
    if not rows:
        return None
    assert len(rows) == 1, rows
    task = rows[0]["task"]
    hold = budget_hold_fact(task) or {}
    if hold.get("reason") != HOLD_SAVED_WORK:
        return None
    assert hold["door"] == "app_stop", hold  # the plain stop's door, never an owner Restart
    recovery = task["_working_recovery"]
    assert recovery["source_task_id"] == work_id and recovery["from_attempt"] == before["task_attempt"], recovery
    assert recovery["cause"] == "app_stop", recovery
    assert recovery["source_ref"] and task["_attempt"] == before["task_attempt"] + 1, (recovery, task.get("_attempt"))
    return task["_attempt"]


def test_main_stop_and_same_work_key_wait_after_server_restart(engine_browser, tmp_path):
    from playwright.sync_api import expect
    from ouroboros.working_checkpoint import checkpoint_path

    engine, browser, candidate = engine_browser
    frames = producer_evidence_dir(tmp_path, "api-key-recovery", env="OUROBOROS_BROWSER_EVIDENCE_OUT") / engine
    frames.mkdir(parents=True, exist_ok=True)
    errors = PageErrors(None, engine)
    instance = tmp_path / "instance"
    with _RefusingProvider() as stub:
        try:
            settings = keyless_settings(stub, OUROBOROS_MAX_WORKERS=1, OUROBOROS_UI_LANGUAGE="en",
                                        OUROBOROS_MODEL_LIGHT=f"openai-compatible::{LIGHT_MODEL}")
            server = start_server(candidate, instance, settings)
            try:
                oracle = ArtifactOracle(server.data_root)
                with _page(browser, errors) as page:
                    page.add_init_script(EDITOR_WATCH)
                    with page.expect_websocket(predicate=lambda socket: socket.url.endswith("/ws")) as opened:
                        page.goto(server.base_url, wait_until="domcontentloaded")
                    direct_id = _main_turn(page, opened.value, oracle)
                    auth = wait_until(lambda: _live_wait(oracle, direct_id), 60)
                    assert auth, oracle.task_result(direct_id)
                    _check_wait(auth, "api_key_auth")
                    _evidence(page, frames, "main-auth-observed")
                    card = _task_card(page, direct_id)
                    _, stop = _card(page, card, auth, title="API key rejected")
                    _one_editor(page, direct_id, auth)
                    _evidence(page, frames, "main-auth-pill")
                    # A fresh document of the same Main (its refresh) rebuilds the card from history and the census:
                    # still one editor, still reached by the pill, and nothing sent.
                    with _page(browser, errors) as fresh:
                        fresh.add_init_script(EDITOR_WATCH)
                        withheld = True
                        fresh_posts = []
                        fresh.on("request", lambda request: fresh_posts.append(request.post_data_json)
                                 if request.method == "POST" and request.url == server.base_url + "/api/decisions" else None)
                        fresh.route("**/api/state*", lambda route: _without_attention(route) if withheld else route.continue_())
                        fresh.goto(server.base_url, wait_until="domcontentloaded")
                        replayed = _task_card(fresh, direct_id).locator(f'[data-wait-id="{auth["wait_id"]}"]')
                        expect(replayed).to_have_attribute('inert', '', timeout=30_000)
                        replayed.locator('[data-wait-retry]').evaluate('el => el.click()')
                        _evidence(fresh, frames, "main-auth-refreshed-unconfirmed")
                        withheld = False
                        _card(fresh, _task_card(fresh, direct_id), auth, title="API key rejected")
                        _one_editor(fresh, direct_id, auth)
                        assert fresh_posts == [], fresh_posts
                        _evidence(fresh, frames, "main-auth-refreshed")
                    _capture_wait(page, card, frames, "main-auth")
                    stub.assert_solve_posts()
                    stop.click()  # the card's trigger opens its menu; the menu's Stop now is the stop itself
                    stop_now = page.get_by_role('menuitem', name='Stop now', exact=True)
                    expect(stop_now).to_be_enabled()
                    _evidence(page, frames, "main-stop-menu")
                    with _post_to(page, server, f'/api/tasks/{direct_id}/cancel') as stopped:
                        stop_now.click()
                    stop_request = stopped.value.request.post_data_json
                    assert stopped.value.ok and stopped.value.json()["ok"] is True
                    assert stop_request.get("cascade") is True and stop_request["stop_action_id"], stop_request
                    assert stop_request.get("stop_policy", "immediate") == "immediate", stop_request
                    terminal = wait_durable_result(oracle, direct_id, timeout=60)
                    assert terminal["status"] == "cancelled", terminal
                    stub.assert_solve_posts()
                    _evidence(page, frames, "main-stopped")

                    # This managed task explicitly belongs to Main. Its active wait is native, not the held Resume.
                    created = _api(server.base_url, "POST", "/api/tasks", {
                        "description": WORK, "title": WORK, "memory_mode": "forked", "source": "web", "chat_id": 1,
                    })
                    work_id = created["task_id"]
                    assert work_id != direct_id
                    billing = wait_until(lambda: _live_wait(oracle, work_id), 60)
                    assert billing, oracle.task_result(work_id)
                    _check_wait(billing, "api_key_billing")
                    _evidence(page, frames, "work-billing-observed")
                    _card(page, _task_card(page, work_id), billing, title="Provider declined billing")
                    _only_native_editor(page, work_id, billing)
                    saved = checkpoint_path(server.data_root, work_id, billing["task_attempt"])
                    assert wait_until(saved.is_file, 20), f"no working checkpoint at {saved}"
                    stub.assert_solve_posts(1)
            finally:
                server.stop()

            # SIGTERM with no Restart transaction: the saved attempt waits for an explicit Resume (`_saved_hold`).
            server = start_server(candidate, instance, settings)
            try:
                oracle = ArtifactOracle(server.data_root)
                held_attempt = wait_until(lambda: _saved_hold(oracle, work_id, billing), 60)
                assert held_attempt, (oracle.pending_rows(work_id), oracle.task_result(work_id))
                stub.assert_solve_posts(1)
                prior = (oracle.task_result(work_id).get("model_waits") or {}).get(billing["wait_id"])
                assert prior is None or (prior.get("resolution") != "retry_requested"
                                         and not prior.get("applied_request_id")), prior
                with _page(browser, errors) as page:
                    page.add_init_script(EDITOR_WATCH)
                    decisions = []  # every owner decision this page sends, in order
                    page.on("request", lambda request: decisions.append(request.post_data_json)
                            if request.method == "POST" and request.url == server.base_url + "/api/decisions" else None)
                    page.goto(server.base_url, wait_until="domcontentloaded")
                    resume = _action_card(page, work_id).locator('[data-resume-run]')
                    expect(resume).to_be_enabled(timeout=30_000)
                    _evidence(page, frames, "restored-hold")
                    expect(_action_card(page, work_id).locator('.model-wait-row')).to_be_hidden()
                    stub.assert_solve_posts(1)
                    with _post_to(page, server, f'/api/tasks/{work_id}/resume') as resumed:
                        resume.click()
                    assert resumed.value.ok and resumed.value.json()["ok"] is True, resumed.value.text()
                    current = wait_until(lambda: _live_wait(oracle, work_id, after_attempt=billing["task_attempt"]), 60)
                    assert current and current["task_attempt"] == held_attempt, (current, held_attempt)
                    assert current["wait_id"] != billing["wait_id"], current  # the held attempt's own refusal
                    _check_wait(current, "api_key_billing")
                    _evidence(page, frames, "restored-billing-observed")
                    card = _task_card(page, work_id)
                    wait, _ = _card(page, card, current, title="Provider declined billing")
                    _only_native_editor(page, work_id, current)
                    _capture_wait(page, card, frames, "restored-billing")
                    stub.assert_solve_posts(2)
                    assert decisions == [], decisions  # the restart and the Resume chose no Retry

                    with _post_to(page, server, '/api/decisions') as retried:
                        wait.get_by_role('button', name='Try again', exact=True).click()
                    retry = _decision_response(retried.value, work_id, current, "retry")
                    assert decisions == [retry], decisions
                    next_wait = wait_until(lambda: _live_wait(oracle, work_id, excluding=current["wait_id"]), 60)
                    assert next_wait and next_wait["task_attempt"] == current["task_attempt"], next_wait
                    _check_wait(next_wait, "api_key_billing")
                    prior = oracle.task_result(work_id)["model_waits"][current["wait_id"]]
                    assert prior["resolution"] == "retry_requested" and prior["applied_request_id"] == retry["request_id"], prior
                    stub.assert_solve_posts(3)

                    wait, _ = _card(page, card, next_wait, title="Provider declined billing")
                    _only_native_editor(page, work_id, next_wait)
                    served_model = _api(server.base_url, "GET", "/api/settings")["OUROBOROS_MODEL"]
                    assert served_model == MOCK_SLUG, served_model
                    wait.get_by_role('button', name='Change model or account', exact=True).click()
                    source = wait.locator('[data-model-role-source]')
                    expect(source).to_have_value('api:openai-compatible')
                    model = wait.locator('[data-model-role-model]')
                    model.fill(AVAILABLE_MODEL)
                    model.press('Tab')
                    with _post_to(page, server, '/api/decisions') as switched:
                        wait.get_by_role('button', name='Apply to this task', exact=True).click()
                    change = _decision_response(switched.value, work_id, next_wait, "switch")
                    assert change["persist_role"] is False and change["model"] == f"openai-compatible::{AVAILABLE_MODEL}", change
                    final = wait_durable_result(oracle, work_id, timeout=60)
                    assert final["status"] == "completed" and RECOVERED in str(final.get("result")), final
                    assert final["task_attempt"] == current["task_attempt"], final
                    last = final["model_waits"][next_wait["wait_id"]]
                    assert last["resolution"] == "model_switched" and last["applied_request_id"] == change["request_id"], last
                    stub.assert_solve_posts(3, switched=True)
                    assert len(decisions) == 2 and decisions[1] == change, decisions
                    # The task-only switch leaves the Settings read served just before it unchanged.
                    assert _api(server.base_url, "GET", "/api/settings")["OUROBOROS_MODEL"] == served_model
            finally:
                server.stop()
        finally:
            (frames / "provider-posts.json").write_text(json.dumps(stub.requests, indent=2), encoding="utf-8")
            (frames / "page-errors.json").write_text(json.dumps(errors.report(), indent=2), encoding="utf-8")
        assert not errors.unexpected(), errors.report()


def test_live_conversion_reconciles_portal_editor_and_stops_from_project_mirror(engine_browser, tmp_path):
    from playwright.sync_api import expect

    # Hold the next refusal before the stub takes its call lock, so HTTP can still report the applied wait.
    arm_retry = Event()
    gate = ModelGate(lambda body: arm_retry.is_set() and body.get("model") == "mock-model" and MAIN in body_text(body),
                     timeout=90)

    engine, browser, candidate = engine_browser
    frames = producer_evidence_dir(tmp_path, "api-key-portal", env="OUROBOROS_BROWSER_EVIDENCE_OUT") / engine
    frames.mkdir(parents=True, exist_ok=True)
    errors = PageErrors(None, engine)
    page_posts = []
    receipts = {}
    with _RefusingProvider(gate=gate) as stub:
        settings = keyless_settings(stub, OUROBOROS_MAX_WORKERS=1, OUROBOROS_UI_LANGUAGE="en",
                                    OUROBOROS_MODEL_LIGHT=f"openai-compatible::{LIGHT_MODEL}")
        server = start_server(candidate, tmp_path / "instance", settings)
        try:
            oracle = ArtifactOracle(server.data_root)
            with _page(browser, errors) as page:
                page.add_init_script(EDITOR_WATCH)
                def record_control(request):
                    url = request.url
                    decision = url == server.base_url + "/api/decisions"
                    cancel = url.startswith(server.base_url + "/api/tasks/") and url.endswith("/cancel")
                    if request.method == "POST" and (decision or cancel):
                        page_posts.append((url, request.post_data_json))

                page.on("request", record_control)
                with page.expect_websocket(predicate=lambda socket: socket.url.endswith("/ws")) as opened:
                    page.goto(server.base_url, wait_until="domcontentloaded")
                task_id = _main_turn(page, opened.value, oracle)
                auth = wait_until(lambda: _live_wait(oracle, task_id), 60)
                assert auth, oracle.task_result(task_id)
                _check_wait(auth, "api_key_auth")
                card = _task_card(page, task_id)
                original = card.locator(f'[data-wait-id="{auth["wait_id"]}"]')
                original.get_by_role("button", name="Change model or account", exact=True).click(timeout=30_000)
                draft = original.locator('[data-model-role-model]')
                draft.fill("unsent-project-model")
                draft.evaluate("el => { window.__portalDraft = el; }")
                expect(draft).to_be_focused()
                _evidence(page, frames, "01-main-draft")

                # Another owner surface moves the same live work. Keep the observing Main page open and untouched.
                moved = page.request.post(server.base_url + "/api/projects/from-task",
                                          data={"task_id": task_id, "name": "Refused model access"})
                assert moved.ok, moved.text()
                project = moved.json()["project"]
                expect(card).to_have_attribute("data-portal", "1", timeout=30_000)
                expect(original).not_to_have_attribute("inert", "", timeout=30_000)
                expect(draft).to_have_value("unsent-project-model")
                expect(draft).to_be_focused()
                assert draft.evaluate("el => el === window.__portalDraft"), "conversion replaced the mounted editor"
                expect(page.locator(f'#chat-messages [data-wait-id="{auth["wait_id"]}"]')).to_have_count(1)
                _evidence(page, frames, "02-converted-draft")

                # As in a different tab this 202 never reaches the portal's submit callback. The census must settle it.
                request = {"decision_id": f'model_wait:{task_id}:{auth["wait_id"]}', "request_id": uuid4().hex,
                           "action": "retry", "revision": auth["revision"]}
                arm_retry.set()
                accepted = page.request.post(server.base_url + "/api/decisions", data=request)
                assert accepted.status == 202 and accepted.json()["request_id"] == request["request_id"], accepted.text()
                receipts["retry"] = {"status": accepted.status, "request": request, "response": accepted.json()}
                assert gate.arrived.wait(30), "the one claimed Retry did not reach the fake provider"
                prior = oracle.task_result(task_id)["model_waits"][auth["wait_id"]]
                assert prior["resolution"] == "retry_requested" and prior["applied_request_id"] == request["request_id"], prior
                assert prior["revision"] > auth["revision"]
                receipts["applied"] = prior
                expect(original).to_have_count(0, timeout=30_000)
                expect(card).to_have_attribute("data-model-waiting", "0")
                expect(card.locator('[data-live-phase]')).not_to_have_text("Waiting for access")
                assert page_posts == []
                _evidence(page, frames, "03-applied-while-still-running")

                gate.release.set()
                next_wait = wait_until(lambda: _live_wait(oracle, task_id, excluding=auth["wait_id"]), 60)
                assert next_wait and next_wait["task_attempt"] == auth["task_attempt"], next_wait
                _check_wait(next_wait, "api_key_auth")
                mirror = _action_card(page, task_id)
                stop = mirror.get_by_role("button", name="Stop…", exact=True)
                expect(mirror.locator(f'[data-wait-id="{next_wait["wait_id"]}"]')).to_be_visible(timeout=30_000)
                expect(page.locator(f'#chat-messages [data-wait-id="{next_wait["wait_id"]}"]')).to_have_count(1)
                expect(stop).to_be_enabled(timeout=30_000)
                state = _api(server.base_url, "GET", "/api/state")
                action = next(row for row in state["main_attention"] if row["activity_id"] == task_id)
                work = next(row for row in state["works"] if (row.get("episode") or {}).get("task_id") == task_id)
                member = work["members"]["states"][task_id]
                assert action["kind"] == "direct_chat" and action["chat_id"] == project["chat_id"] and not action["cancelable"], action
                assert member["task_attempt"] == 0 and member["queue_attempt"] == action["task_attempt"] == 1, member
                assert {"action": "stop", "target": task_id, "scope": "cascade"} in work["controls"], work
                _evidence(page, frames, "04-new-project-wait")

                with _page(browser, errors) as project_page:
                    _project_wait_survives_socket_loss(project_page, server, project, task_id, next_wait, record_control, frames)
                assert page_posts == [], page_posts

                stop.click()
                stop_now = page.get_by_role("menuitem", name="Stop now", exact=True)
                expect(stop_now).to_be_enabled()
                _evidence(page, frames, "05-project-mirror-stop")
                with _post_to(page, server, f'/api/tasks/{task_id}/cancel') as stopped:
                    stop_now.click()
                assert stopped.value.ok, stopped.value.text()
                stop_body = stopped.value.request.post_data_json
                assert stop_body["cascade"] is True and stop_body["stop_action_id"], stop_body
                receipts["stop"] = {"request": stop_body, "response": stopped.value.json()}
                assert wait_durable_result(oracle, task_id, timeout=60)["status"] == "cancelled"
                assert page_posts == [(server.base_url + f'/api/tasks/{task_id}/cancel', stop_body)], page_posts
                assert [row for row in stub.requests if row.model != LIGHT_MODEL] == [
                    _Post(MAIN, "agent", "mock-model", 401, True, True),
                ] * 2, stub.requests
                assert gate.held == gate.matched == 1 and not gate.timed_out
                _evidence(page, frames, "06-project-stopped")
        finally:
            gate.release.set()
            server.stop()
            (frames / "provider-posts.json").write_text(json.dumps(stub.requests, indent=2), encoding="utf-8")
            (frames / "page-control-posts.json").write_text(json.dumps(page_posts, indent=2), encoding="utf-8")
            (frames / "receipts.json").write_text(json.dumps(receipts, indent=2), encoding="utf-8")
            (frames / "page-errors.json").write_text(json.dumps(errors.report(), indent=2), encoding="utf-8")
        assert not errors.unexpected(), errors.report()
