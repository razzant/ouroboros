"""Actual wait controls against canonical decision and current-attempt projections."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from ouroboros import model_wait, owner_mailbox
from ouroboros.task_results import load_task_result
from tests.test_llm_claudexor import setup as subscription_transport
from tests.test_model_wait import MODEL, _light_wait, live_wait as wait_fixture
from tests.test_model_wait_browser import API_LANE, TASK, waiting_ui as waiting_fixture
from tests.test_subscription_setup_browser import (
    PREVIEW_SCOPE, PROFILE_FRAME, capture, capture_window_themes as capture_wait_themes, subscription_ui as ui_fixture,
)
from tests._work_projection_shared import state_fields

setup = subscription_transport
live_wait = wait_fixture
subscription_ui = ui_fixture
waiting_ui = waiting_fixture
pytestmark = [pytest.mark.ui_browser]

COMPETING_REQUEST_NOTICE = (
    "Your choice was not accepted. Earlier accepted request: "
    "{}Waiting for the task to apply it. Retry resends the earlier request."
)


def _open_mailbox_wait_tabs(ui, live_wait, wait_id, decision):
    from supervisor import queue

    root, _transport, _client, owner, _events, _decide = live_wait
    queue.RUNNING["task-one"]["task"]["chat_id"] = 1
    row = {"wait_id": wait_id, "revision": 1, "task_attempt": 1,
           "state": "waiting", "role": "light", "reason": "quota",
           "model": "claudexor::codex=gpt-test", "source": "codex",
           "credential_profile_id": "", "credential_harness": "codex",
           "worker_slot_held": True, "auto_continue": True}
    model_wait.mutate_wait(root, "task-one", wait_id, lambda _: dict(row))
    owner.waits[wait_id] = dict(row)
    owner.revision = 1
    # Keep pull responses at the initial row. Only decision responses and actual wait frames can advance the UI.
    detail = load_task_result(root, "task-one")
    pages, sockets = (ui["page"], ui["new_page"]()), []

    def reply(route, value):
        route.fulfill(content_type="application/json", body=json.dumps(value))

    def decision_handler(origin):
        # Playwright can pass a Request as the second positional argument.
        return lambda route: decision(route, origin)

    for view in pages:
        view.route_web_socket("**/ws", lambda socket: (sockets.append(socket), socket.send(PROFILE_FRAME)))
        view.route("**/api/state", lambda route: reply(route, {
            "sha": "fixture", "supervisor_ready": True, "projects": [],
            "active_chat_activities": [{"activity_id": "task-one", "kind": "managed_task",
                "chat_id": 1, "phase": "working", "task_attempt": 1, "model_waits": {wait_id: row}}]}))
        view.route("**/api/chat/history*", lambda route: reply(route, {"profile_scope": PREVIEW_SCOPE, "messages": [{
            "role": "system", "text": "", "system_type": "task_model_wait", "task_id": "task-one",
            "ts": "2026-09-07T00:00:00Z", "model_waits": {wait_id: row}}],
            "progress": [], "has_more": False, "page_cursor": "recent"}))
        view.route("**/api/tasks/task-one", lambda route: reply(route, detail))
        view.route("**/api/decisions", decision_handler(view is pages[0]))
        view.goto(ui["url"] + "/")
    cards = tuple(view.locator(f'[data-wait-id="{wait_id}"]') for view in pages)
    for card in cards:
        card.wait_for()
    return row, pages, cards, sockets


def _send_wait_frame(sockets, event):
    for socket in sockets:
        socket.send(json.dumps({"type": "log", "chat_id": 1, "data": event}))


def _observe_decision_body(page, status):
    # Response headers alone don't witness fetchJson's body read. Check after the parse and the card's microtasks.
    page.evaluate("""status => {
        const parse = Response.prototype.json;
        Response.prototype.json = function () {
            const body = parse.call(this);
            if (this.url.endsWith('/api/decisions') && this.status === status) {
                void body.then(value => setTimeout(() => { window.__lateWaitReplyRead = value; }, 0));
            }
            return body;
        };
    }""", status)


@pytest.mark.parametrize("late_reply", [False, True], ids=["immediate", "late-origin-reply"])
def test_real_mailbox_refusal_retries_exact_request_and_applies_once(subscription_ui, live_wait, monkeypatch, late_reply):
    from playwright.sync_api import expect

    root, _transport, _client, owner, events, decide = live_wait
    replies, deferred = [], []
    original_write = owner_mailbox.write_owner_message
    monkeypatch.setattr(owner_mailbox, "write_owner_message", lambda *args, **kwargs: False)

    def decision(route, origin):
        body = route.request.post_data_json
        result = decide(body)
        replies.append((body, result.status_code, json.loads(result.body)))
        if late_reply and origin:
            deferred.append((route, result))
            page.evaluate('() => { window.__lateWaitReplyHeld = true; }')
        else:
            route.fulfill(status=result.status_code, content_type="application/json", body=result.body)

    _, (page, other), (waiter, other_waiter), sockets = _open_mailbox_wait_tabs(
        subscription_ui, live_wait, "write-refusal", decision)
    if late_reply:
        _observe_decision_body(page, 503)
    waiter.locator('[data-wait-auto]').uncheck()
    if late_reply:
        page.wait_for_function('() => window.__lateWaitReplyHeld === true')
        expect(waiter.locator('[data-wait-notice]')).to_have_text('Sending your choice…')
    else:
        expect(waiter.locator('[data-wait-notice]')).to_contain_text('Delivery to the task could not be confirmed.')
        expect(waiter.locator('[data-wait-notice]')).to_contain_text('Request accepted; waiting for the task to apply it.')
        expect(waiter.locator('[data-wait-notice]')).not_to_contain_text('Settings')
        assert len(replies) == 1 and replies[0][1] == 503
        assert waiter.locator('[data-wait-retry]').is_disabled()
        assert waiter.locator('[data-wait-change]').is_disabled()
        assert waiter.locator('[data-wait-repeat]').is_enabled()
        assert waiter.locator('[data-wait-repeat]').is_visible()
        capture_wait_themes(page, 'auto-continue-origin-refused', waiter)
    # An already open tab only saw the old row. It learns the same action from the gateway's actual refusal.
    with other.expect_response(lambda response: response.url.endswith('/api/decisions')) as conflict:
        other_waiter.locator('[data-wait-retry]').click()
    assert conflict.value.status == 409 and replies[-1][2]['reason_code'] == 'model_wait_action_pending'
    request, status, failure = replies[0]
    assert status == 503 and failure['reason_code'] == 'mailbox_write_failed'
    assert failure['wait']['pending_action']['request_id'] == request['request_id']
    assert 'applied_request_id' not in failure['wait']
    assert replies[-1][2]['wait']['pending_action'] == failure['wait']['pending_action']
    expect(other_waiter.locator('[data-wait-notice]')).to_have_text(COMPETING_REQUEST_NOTICE.format(''))
    expect(other_waiter.locator('[data-wait-repeat]')).to_be_enabled()
    expect(other_waiter.locator('[data-wait-repeat]')).to_be_visible()
    if late_reply:
        assert len(deferred) == 1
        capture_wait_themes(page, 'late-auto-continue-origin-awaiting-reply', waiter)
        capture_wait_themes(other, 'late-auto-continue-other-tab-can-repeat', other_waiter)
    monkeypatch.setattr(owner_mailbox, "write_owner_message", original_write)
    with other.expect_response(lambda response: response.url.endswith('/api/decisions')) as repeat:
        other_waiter.locator('[data-wait-repeat]').click()
    assert repeat.value.status == 200 and repeat.value.request.post_data_json == request
    assert len(replies) == 3 and replies[-1][2]['duplicate'] is True
    owner._drain_controls()
    event = events.get_nowait()
    assert event["type"] == "task_model_wait"
    assert event["applied_request_id"] == request["request_id"]
    assert event['revision'] > failure['wait']['revision']
    assert event["auto_continue"] is False and "pending_action" not in event
    _send_wait_frame(sockets, event)
    if late_reply:
        # Both views must have adopted the controller's newer, applied revision *before* releasing the old 503.
        for card in (waiter, other_waiter):
            expect(card.locator('[data-wait-change]')).to_be_enabled()
            expect(card.locator('[data-wait-auto]')).not_to_be_checked()
        route, result = deferred.pop()
        route.fulfill(status=result.status_code, content_type="application/json", body=result.body)
        page.wait_for_function("() => window.__lateWaitReplyRead?.reason_code === 'mailbox_write_failed'")
    for view, card, name in ((page, waiter, 'origin'), (other, other_waiter, 'other-tab')):
        expect(card.locator('[data-wait-change]')).to_be_enabled()
        expect(card.locator('[data-wait-auto]')).not_to_be_checked()
        expect(card.locator('[data-wait-repeat]')).to_be_hidden()
        expect(card.locator('[data-wait-notice]')).to_be_empty()
        prefix = f'late-auto-continue-{name}-after-reply' if late_reply else f'auto-continue-{name}-applied'
        capture_wait_themes(view, prefix, card)
    owner._drain_controls()
    assert events.empty(), "An exact delivery retry must apply only once"
    assert len(replies) == 3, "Receiving the stale refusal must not send another decision"
    [letter] = list(owner_mailbox.iter_mail_records(owner_mailbox._mailbox_path(root, 'task-one')))
    assert letter['msg_id'] == f"model_wait:write-refusal:{request['request_id']}"
    assert load_task_result(root, 'task-one')['model_waits']['write-refusal']['revision'] == event['revision']


def test_two_tabs_recover_after_settings_replace_is_refused(subscription_ui, live_wait, monkeypatch):
    from types import SimpleNamespace
    from playwright.sync_api import expect
    from ouroboros.gateway import owner_settings
    from supervisor import message_bus

    root, _transport, _client, owner, events, decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    before = path.read_bytes(), path.stat().st_ino
    subscription_ui['settings']['OPENAI_API_KEY'] = '***set***'
    published, pending, replies = [], [], []
    entered, release = Event(), Event()
    save = owner_settings._owner_update_settings

    def hold_save(*args, **kwargs):
        entered.set()  # The gateway has committed the claim, but has not entered the Settings writer.
        assert release.wait(60), 'the second tab did not see the pending claim'
        return save(*args, **kwargs)

    def refuse_replace(target, _value, **_how):
        assert target == path
        raise OSError('Fixture refused to replace Settings')

    def answer(route, body, result):
        replies.append((body, result.status_code, json.loads(result.body)))
        route.fulfill(status=result.status_code, content_type='application/json', body=result.body)

    monkeypatch.setenv('OPENAI_API_KEY', 'fixture-key')
    monkeypatch.setattr(message_bus, 'try_get_bridge', lambda: SimpleNamespace(push_log=published.append))
    monkeypatch.setattr(owner_settings, '_owner_update_settings', hold_save)
    monkeypatch.setattr(owner_settings, 'write_text_atomic', refuse_replace)
    mail = owner_mailbox._mailbox_path(root, 'task-one')
    with ThreadPoolExecutor(max_workers=1) as pool:
        def decision(route, origin):
            body = route.request.post_data_json
            if origin:
                pending.append((route, body, pool.submit(decide, body)))
                page.evaluate('() => { window.__settingsRequestDispatched = true; }')
            else:
                answer(route, body, decide(body))

        try:
            initial, (page, other), (card, second), sockets = _open_mailbox_wait_tabs(
                subscription_ui, live_wait, 'settings-replace-refusal', decision)
            card.locator('[data-wait-change]').click()
            card.locator('[data-model-role-source]').select_option(API_LANE)
            card.locator('[data-model-role-model]').fill('replacement')
            card.locator('[data-wait-persist]').check()
            card.locator('[data-wait-apply]').click()
            # Let the route callback submit the independent writer before waiting on the Python event.
            page.wait_for_function('() => window.__settingsRequestDispatched === true')
            assert entered.wait(10)
            with other.expect_response(lambda response: response.url.endswith('/api/decisions')) as conflict:
                second.locator('[data-wait-retry]').click()
            assert conflict.value.status == 409
            [(route, original, saving)] = pending
            assert original['persist_role'] and original['model'] == 'openai::replacement'
            _, _, losing = replies[0]
            assert losing['reason_code'] == 'model_wait_action_pending'
            assert losing['wait']['pending_action']['request_id'] == original['request_id']
            assert losing['wait']['revision'] == original['revision'] == initial['revision']
            assert not saving.done() and not mail.exists() and not published
            expect(second.locator('[data-wait-notice]')).to_have_text(COMPETING_REQUEST_NOTICE.format(''))
            expect(second.locator('[data-wait-retry]')).to_be_disabled()
            capture_wait_themes(page, 'settings-refusal-origin-saving', card)
            capture_wait_themes(other, 'settings-refusal-other-tab-pending', second)

            release.set()
            refused = saving.result(timeout=10)
            answer(route, original, refused)
            failure = replies[-1][2]
            assert refused.status_code == 503 and failure['reason_code'] == 'model_wait_decision_failed'
            assert failure['saved'] is failure['applied'] is False
            assert failure['error'] == 'Fixture refused to replace Settings'
            assert (path.read_bytes(), path.stat().st_ino) == before and not mail.exists()
            [retired] = published
            assert retired['revision'] > initial['revision'] and retired['revision'] == failure['wait']['revision']
            assert 'pending_action' not in retired and 'pending_action' not in failure['wait']
            expect(card.locator('[data-wait-notice]')).to_contain_text('Settings were not saved.')
            expect(second.locator('[data-wait-retry]')).to_be_disabled()  # only the origin got the HTTP reply
            _send_wait_frame(sockets, retired)
            for view, waiter, name in ((page, card, 'origin'), (other, second, 'other-tab')):
                expect(waiter.locator('[data-wait-change]')).to_be_enabled()
                expect(waiter.locator('[data-wait-retry]')).to_be_enabled()
                expect(waiter.locator('[data-wait-repeat]')).to_be_hidden()
                capture_wait_themes(view, f'settings-refusal-{name}-released', waiter)
            expect(second.locator('[data-wait-notice]')).to_be_empty()

            with other.expect_response(lambda response: response.url.endswith('/api/decisions')) as next_press:
                second.locator('[data-wait-auto]').uncheck()
            assert next_press.value.status == 202
            fresh = next_press.value.request.post_data_json
            assert fresh['revision'] == retired['revision'] and fresh['request_id'] != original['request_id']
            owner._drain_controls()
            applied = events.get_nowait()
            assert applied['applied_request_id'] == fresh['request_id'] and applied['auto_continue'] is False
            _send_wait_frame(sockets, applied)
            for waiter in (card, second):
                expect(waiter.locator('[data-wait-change]')).to_be_enabled()
                expect(waiter.locator('[data-wait-auto]')).not_to_be_checked()
                expect(waiter.locator('[data-wait-notice]')).to_be_empty()
            [letter] = list(owner_mailbox.iter_mail_records(mail))
            assert letter['msg_id'] == f"model_wait:settings-replace-refusal:{fresh['request_id']}"
            assert (path.read_bytes(), path.stat().st_ino) == before
        finally:
            release.set()


@pytest.mark.parametrize("recovery", ["reload", "losing-tab", "competing-saves", "competing-saves-state-first"])
def test_saved_switch_with_missing_letter_survives_reload_and_exact_retry(subscription_ui, live_wait, monkeypatch, recovery):
    from functools import partial
    from types import SimpleNamespace
    from playwright.sync_api import expect
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import route_choice
    from ouroboros.gateway import state
    from ouroboros.gateway.task_decision import api_decision_answer
    from ouroboros.gateway.task_model_wait import history_wait_row
    from ouroboros.llm_claudexor import ClaudexorModelError
    from supervisor import queue
    from supervisor.task_model_wait import handle_task_model_wait

    root, transport, client, owner, events, _decide = live_wait
    path = _light_wait(live_wait, monkeypatch)
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(state, "_direct_turns_snapshot_safe", lambda **_kwargs: [])
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-key")
    subscription_ui["settings"]["OPENAI_API_KEY"] = "***set***"  # show the API lane; no generation is sent
    page = subscription_ui["page"]
    other = subscription_ui["new_page"]() if recovery != "reload" else None
    late_conflict = recovery == "competing-saves-state-first"
    auto_delivery = late_conflict or recovery == "competing-saves"
    replies, sockets, deferred = [], {}, []
    entered, saved, held_on_save, release, cancel = (Event() for _ in range(5))
    watch = route_choice.wait_watch_change

    def watch_saved_route(waiter, baseline, *, ignored_slot=()):
        entered.set()  # the worker has passed its first mail read, before either press
        assert saved.wait(60), "the browser never saved the new route"
        change = watch(waiter, baseline, ignored_slot=ignored_slot)
        if ignored_slot:
            assert ignored_slot[:4] == ("light", "openai::replacement", False, "") and change == ("", None)
        else:
            assert change == (route_choice.ROUTE_MOVED_WAKE, ("openai::replacement", False, ""))
        if ignored_slot or auto_delivery:
            held_on_save.set()
            assert release.wait(60), "the browser never finished the two-tab check or repeated the letter"
        return change

    monkeypatch.setattr(route_choice, "wait_watch_change", watch_saved_route)
    # The refused subscription remains unavailable; a genuine repair would be a separate wake reason.
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda *_args, **_kwargs: {})

    def connected(view, socket):
        sockets[view] = socket
        socket.send(PROFILE_FRAME)

    def reply(route, value):
        route.fulfill(content_type="application/json", body=json.dumps(value))

    def census():
        return {"sha": "fixture", "supervisor_ready": True, "projects": [], **state_fields(root)}

    write = owner_mailbox.append_jsonl
    if not auto_delivery:
        monkeypatch.setattr(owner_mailbox, "append_jsonl", lambda path, row, **kw:
                            False if row.get("kind") == owner_mailbox.KIND_MODEL_WAIT else write(path, row, **kw))
    app = Starlette(routes=[Route("/api/decisions", api_decision_answer, methods=["POST"])])
    app.state.drive_root = root
    refusal = ClaudexorModelError({"code": "subscription_window_exhausted", "message": "quota"})
    with TestClient(app) as web, ThreadPoolExecutor(max_workers=1) as pool:
        def decision(route):
            body = route.request.post_data_json
            response = web.post("/api/decisions", json=body,
                                headers={key: route.request.headers[key]
                                         for key in ("x-ouroboros-surface", "x-ouroboros-actor")})
            replies.append((body, response.status_code, response.json()))
            if late_conflict and body.get("model") == "openai::losing-model":
                deferred.append((route, response))
                other.evaluate('() => { window.__lateWaitReplyHeld = true; }')
                return
            route.fulfill(status=response.status_code, content_type="application/json", body=response.content)

        queue.RUNNING["task-one"]["task"].update(chat_id=1, delegation_role="root", root_task_id="task-one")
        call = {"model": MODEL, "model_role": "light",
                "model_poll_control": lambda: "cancelled" if cancel.is_set() else None}
        held = pool.submit(owner.wait, client, refusal, call)
        try:
            initial = events.get(timeout=10)
            assert entered.wait(10)
            wait_id = initial["wait_id"]
            handle_task_model_wait(initial, SimpleNamespace(RUNNING=queue.RUNNING, DRIVE_ROOT=root,
                                                           bridge=SimpleNamespace(push_log=lambda _row: None)))
            other_census = census()
            [worker] = [row for row in other_census["active_chat_activities"] if row["activity_id"] == "task-one"]
            assert worker["model_waits"][wait_id]["revision"] == initial["revision"]
            detail = load_task_result(root, "task-one")  # only the worker's published wait, not the pending decision

            def state_response(route, *, old=False):
                reply(route, other_census if old else census())

            for view in (page, other) if other else (page,):
                view.route_web_socket("**/ws", partial(connected, view))
                view.route("**/api/state", partial(state_response, old=view is other))
                view.route("**/api/chat/history*", lambda route: reply(route, {"profile_scope": PREVIEW_SCOPE,
                    "messages": [history_wait_row(initial)], "progress": [], "has_more": False, "page_cursor": "recent"}))
                view.route("**/api/tasks/task-one", lambda route: reply(route, detail))
                view.route("**/api/decisions", decision)
                view.goto(subscription_ui["url"] + "/")
            selector = f'[data-wait-id="{wait_id}"]'
            waiter = page.locator(selector)
            waiter.locator('[data-wait-change]').click()
            waiter.locator('[data-model-role-source]').select_option(API_LANE)
            waiter.locator('[data-model-role-model]').fill("replacement")
            waiter.locator('[data-wait-persist]').check()
            waiter.locator('[data-wait-apply]').click()
            notice = waiter.locator('[data-wait-notice]')
            expect(notice).to_contain_text('Settings saved. Request accepted; waiting for the task to apply it.')
            if not auto_delivery:
                expect(notice).to_contain_text('Delivery to the task could not be confirmed.')
                expect(waiter.locator('[data-wait-repeat]')).to_be_enabled()
                expect(waiter.locator('[data-wait-repeat]')).to_be_visible()
            [(request, status, failure)] = replies
            assert status == (202 if auto_delivery else 503) and failure["saved"] is True and failure["applied"] is False
            assert failure["wait"]["pending_action"]["request_id"] == request["request_id"]
            assert request["model"] == "openai::replacement" and request["persist_role"] is True
            saved_bytes, inode = path.read_bytes(), path.stat().st_ino
            assert json.loads(saved_bytes)["OUROBOROS_MODEL_LIGHT"] == "openai::replacement"
            saved.set()
            assert held_on_save.wait(10), "the Settings move did not yield to the pending command"
            accepted_census = census()
            [projected] = [row["model_waits"][wait_id] for row in accepted_census["active_chat_activities"]
                           if row["activity_id"] == "task-one"]
            assert projected["state"] == "waiting" and projected["revision"] == initial["revision"]
            assert projected["pending_action"]["request_id"] == projected["saved_request_id"] == request["request_id"]
            assert not held.done() and not owner.overrides
            capture_wait_themes(page, f'saved-switch-origin-before-{recovery}', waiter)

            if other:
                waiter = other.locator(selector)
                # Both tabs submitted from the same revision. Control which carrier tells the second tab
                # about the accepted claim first; the gateway decides the same loser in both cases.
                if auto_delivery:
                    waiter.locator('[data-wait-change]').click()
                    waiter.locator('[data-model-role-source]').select_option(API_LANE)
                    waiter.locator('[data-model-role-model]').fill("losing-model")
                    waiter.locator('[data-wait-persist]').check()
                press = waiter.locator('[data-wait-apply]' if auto_delivery else '[data-wait-retry]')
                if late_conflict:
                    _observe_decision_body(other, 409)
                    press.click()
                    other.wait_for_function('() => window.__lateWaitReplyHeld === true')
                    expect(waiter.locator('[data-wait-notice]')).to_have_text('Sending your choice…')
                else:
                    with other.expect_response(lambda response: response.url.endswith("/api/decisions")) as conflict:
                        press.click()
                    assert conflict.value.status == 409
                assert replies[-1][1] == 409 and replies[-1][2]["reason_code"] == "model_wait_action_pending"
                assert replies[-1][0]["request_id"] != request["request_id"]
                assert replies[-1][0]["revision"] == request["revision"] == initial["revision"]
                assert replies[-1][2]["wait"]["pending_action"]["request_id"] == request["request_id"]
                if auto_delivery:
                    assert replies[-1][0]["persist_role"] and replies[-1][0]["model"] == "openai::losing-model"
                    assert replies[-1][2]["saved"] is False and replies[-1][2]["wait"]["saved_request_id"] == request["request_id"]
            else:
                subscription_ui["errors"].watch(page)
                page.reload()
            notice = waiter.locator('[data-wait-notice]')
            if late_conflict:
                other_census = accepted_census
                other.evaluate("() => document.dispatchEvent(new Event('visibilitychange'))")
                expect(notice).to_have_text(
                    "Sending your choice… Earlier accepted request: Settings saved. "
                    "Waiting for the task to apply it. Retry resends the earlier request."
                )
            elif other:
                expect(notice).to_have_text(COMPETING_REQUEST_NOTICE.format('Settings saved. '))
            else:
                expect(notice).to_contain_text('Settings saved. Request accepted')
            assert waiter.locator('[data-wait-change]').is_disabled() and waiter.locator('[data-wait-retry]').is_disabled()
            consumer = other or page
            repeat = waiter.locator('[data-wait-repeat]')
            expect(repeat).to_be_visible()
            assert len(replies) == (2 if other else 1), 'opening the card or learning the winner did not send a repeat'
            if late_conflict:
                expect(repeat).to_be_disabled()
                expect(waiter.locator('[data-model-role-model]')).to_have_value('losing-model')
                capture_wait_themes(other, 'competing-saves-state-first-other-tab-before-conflict', waiter)
            else:
                expect(repeat).to_be_enabled()
                if auto_delivery:
                    expect(waiter.locator('[data-model-role-model]')).to_have_value('losing-model')
                    capture_wait_themes(consumer, 'competing-saves-losing-tab', waiter)
                else:
                    capture_wait_themes(consumer, f'mailbox-refusal-{recovery}-exact-retry', waiter)
                    monkeypatch.setattr(owner_mailbox, "append_jsonl", write)
                with consumer.expect_response(lambda response: response.url.endswith("/api/decisions")) as posted:
                    repeat.click()
                assert posted.value.status == 200 and posted.value.request.post_data_json == request
                assert len(replies) == (3 if other else 2) and replies[-1][2]["duplicate"] is True
            if auto_delivery and not late_conflict:
                assert replies[-1][2]["wait"]["pending_action"]["request_id"] == request["request_id"]
                expect(notice).to_contain_text('Earlier accepted request: Settings saved.')
                expect(notice).not_to_contain_text('Retry')
                expect(repeat).to_be_hidden()
                expect(waiter.locator('[data-model-role-model]')).to_have_value('losing-model')
                capture_wait_themes(consumer, 'competing-saves-losing-tab-after-retry', notice)
                viewport = consumer.viewport_size
                consumer.set_viewport_size({"width": 390, "height": 844})
                try:
                    expect(notice).to_be_visible()
                    assert notice.evaluate('el => el.scrollWidth <= el.clientWidth + 1')
                    capture_wait_themes(consumer, 'competing-saves-losing-tab-after-retry-narrow', notice)
                finally:
                    consumer.set_viewport_size(viewport)
            assert path.read_bytes() == saved_bytes and path.stat().st_ino == inode
            release.set()
            assert held.result(timeout=10) == {**call, "model": "openai::replacement",
                                              "use_local": False, "model_account_override": ""}
            assert owner.overrides == {"light": {"model": "openai::replacement", "use_local": False,
                                                "model_account_override": ""}}
            assert not transport.uploads, "this fixture witnesses the prepared next route, not a provider call"
            settled = list(events.queue)
            [event] = [entry for entry in settled if entry.get("state") == "resolved"]
            assert (event["resolution"], event["applied_request_id"]) == ("model_switched", request["request_id"])
            assert "pending_action" not in event
            assert load_task_result(root, "task-one")["model_waits"][wait_id]["applied_request_id"] == request["request_id"]
            assert len(list(owner_mailbox.iter_mail_records(owner_mailbox._mailbox_path(root, "task-one")))) == 1
            for socket in sockets.values():
                socket.send(json.dumps({"type": "log", "chat_id": 1, "data": event}))
            if late_conflict:
                # The worker applied the first press and both pages saw resolution while the second's 409 was held.
                for view in (page, other):
                    view.locator(selector).wait_for(state='detached')
                assert not other.evaluate('() => Boolean(window.__lateWaitReplyRead)')
                [(route, response)] = deferred
                route.fulfill(status=response.status_code, content_type="application/json", body=response.content)
                other.wait_for_function("""id => window.__lateWaitReplyRead?.reason_code === 'model_wait_action_pending'
                    && window.__lateWaitReplyRead.wait.pending_action.request_id === id""", arg=request["request_id"])
            for view, name in ((page, 'origin'), (other, 'other-tab')) if other else ((page, 'reloaded'),):
                expect(view.locator(selector)).to_have_count(0)
                if auto_delivery:
                    expect(view.locator('.toast-words').filter(has_text="Light: model ")).to_have_count(0)
                capture_wait_themes(view, f'saved-switch-{name}-after-{recovery}-applied-once')
            if auto_delivery:
                assert len(replies) == (2 if late_conflict else 3), "only the original presses and any explicit retry were sent"
        finally:
            cancel.set()
            saved.set()
            release.set()


@pytest.mark.parametrize("shared_local", [False, True])
def test_fallback_local_change_discloses_task_only_and_keeps_other_roles(waiting_ui, shared_local):
    ui, page = waiting_ui, waiting_ui["page"]
    ui["settings"]["USE_LOCAL_FALLBACK"] = shared_local
    row = ui["rows"]["light-wait"]
    row.update(role="fallback:1", revision=2)
    ui["emit"](row)
    waiter = page.locator('[data-wait-id="light-wait"]')
    waiter.locator('[data-wait-role]').filter(has_text="Fallback 2").wait_for()
    waiter.locator('[data-wait-change]').click()
    waiter.locator('[data-model-role-source]').select_option(API_LANE)
    waiter.locator('[data-model-role-model]').fill("replacement")
    local = waiter.locator('[data-model-local]')
    persist = waiter.locator('[data-wait-persist]')
    local.set_checked(shared_local)
    assert persist.is_enabled()
    persist.check()
    local.set_checked(not shared_local)
    assert not persist.is_checked() and persist.is_disabled()
    assert "task-only" in waiter.locator('[data-wait-scope]').inner_text()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    waiter.locator('[data-wait-scope]').evaluate("el => el.scrollIntoView({block: 'center'})")
    capture(page, f"fallback-local-task-only-{shared_local}")
    waiter.locator('[data-wait-apply]').click()
    waiter.locator('[data-wait-notice]').filter(has_text="Request accepted").wait_for()
    assert ui["controls"][-1]["persist_role"] is False
    assert ui["controls"][-1]["use_local"] is not shared_local
    assert ui["controls"][-1]["decision_id"].endswith(":light-wait")
    assert ui["settings"]["USE_LOCAL_FALLBACK"] is shared_local
    ui["apply"]("light-wait")
    waiter.wait_for(state="detached")
    assert page.locator('[data-wait-id="main-wait"]').count() == 1


def test_current_attempt_snapshot_never_reopens_old_wait_after_reload(waiting_ui, monkeypatch, tmp_path):
    from ouroboros.gateway import state
    from supervisor import queue

    ui, page = waiting_ui, waiting_ui["page"]
    task = {"id": TASK, "root_task_id": TASK, "delegation_role": "root", "chat_id": 1,
            "_attempt": 1, "model_waits": copy.deepcopy(ui["rows"])}
    meta = {"task": task, "attempt": 2, "started_at": 1}
    monkeypatch.setattr(queue, "RUNNING", {TASK: meta})
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(state, "_direct_turns_snapshot_safe", lambda **_kwargs: [])

    def current_state(route):
        # The real census and the server's own work projection of it.
        fields = state_fields(tmp_path)
        assert fields["active_chat_activities"][0]["task_attempt"] == 2
        route.fulfill(content_type="application/json", body=json.dumps({
            "sha": "browser-fixture", "supervisor_ready": True, "projects": [], **fields}))

    page.route("**/api/state", current_state)
    ui["errors"].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    # Activities own the header, not card creation. A retained old wait alone
    # must not mint a card for this attempt before its first real progress.
    page.locator('#chat-status').filter(has_text="Working").wait_for()
    page.wait_for_function("() => document.querySelectorAll('.model-wait-row').length === 0")
    assert len(task["model_waits"]) == 2, "Old rows remain retained as history"
    capture(page, "retried-task-without-old-wait")
    current = {**ui["rows"]["light-wait"], "wait_id": "current-wait", "task_attempt": 2}
    task["model_waits"][current["wait_id"]] = current
    ui["emit"](current)
    page.wait_for_selector('[data-wait-id="current-wait"]')
    assert page.locator('.model-wait-row').count() == 1
    ui["emit"](ui["rows"]["light-wait"])
    assert page.locator('.model-wait-row').count() == 1
    capture(page, "retried-task-current-wait-only")
