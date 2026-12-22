"""The remote engines' screens in a real browser, on synthetic data, at the owner's Mac window and a phone.

The SPA is this checkout's own (``subscription_ui``); every ``/api/engine-connections`` request reaches the real
handlers over the real attach path, with only OpenSSH and the engine stood in (``tests._remote_engine_stand``). A room's
card is built from real progress rows (``test_delegated_activity_browser.Producer`` over fixture engine journals) served
by the real history route, and its remote session's facts are the real listing of a permission record. What is drawn:
the composer's Model sheet, where a connected engine's source wears the server glyph and no other row does (OpenRouter
included); "+" names no engine, since where helper sessions run is each agent's own Engine, never a room's or a
header's; a work card with one session on build-box and one on this Mac, sent, then come home with a file still held
there; that computer unreachable (said on the card's own line); its stop asked and not confirmed; a renewal its engine did not accept, said by its
code; two helpers on build-box on one card, each with its own facts, only the one whose stop is owed saying so.
Settings › Claudexor engines, Add engine's test session and an agent's Engine are ``test_remote_engines_browser``'s.
Frames (1240 x 689 and 390 x 844, light and dark) go to ``OUROBOROS_UI_EVIDENCE_DIR`` when it is set.
"""
from __future__ import annotations

import json
import re
import time
from urllib.parse import urlparse

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from tests._remote_engine_stand import INSTALLATION, PRINCIPAL, STORE, TOKEN
from tests._room_browser_shared import history_client
from tests.test_delegated_activity import Daemon, _gateway, _harness
from tests.test_delegated_activity_browser import ROOT, Producer
from tests.test_subscription_setup_browser import PREVIEW_SCOPE, PROFILE_FRAME, capture, subscription_ui as subscription_ui  # noqa: F401

pytest_plugins = ("tests._remote_engine_stand",)
pytestmark = [pytest.mark.ui_browser]
MAC = {"width": 1240, "height": 689}
PHONE = {"width": 390, "height": 844}
ORDER = "Who decides where it runs: a request in chat first, then the agent, then Settings."
COMPUTERS = {"this_computer": "MacBook Pro", "new_sessions": "", "agents": {},
             "engines": [{"name": "vps", "label": "build-box", "enabled": True, "trusted": True}], "order": ORDER}
CATALOG = {"read_state": "ok", "model_sources": [{"id": "codex", "label": "Codex", "credentialHarness": "codex"}],
           "items": [{"provider_id": "claudexor", "provider": "Codex", "source_id": "codex", "id": model, "name": model,
                      "value": f"claudexor::codex={model}", "credential_profile_id": "home", "availability": "available",
                      "context_window": 400_000} for model in ("gpt-6-astra", "gpt-6")]
           + [{"provider_id": "openrouter", "id": model, "name": model, "value": model, "context_window": 200_000,
               "price": {"input": 0.6, "output": 2.2}} for model in ("z-ai/glm-5.3", "moonshotai/kimi-k3")],
           "errors": []}
REMOTE_RUN, LOCAL_RUN, INVOCATION = "run-remote-1", "run-local-1", "inv-remote-1"
REMOTE_RUN_2, INVOCATION_2 = "run-remote-2", "inv-remote-2"


def _theme(page, scheme):
    page.emulate_media(color_scheme=scheme)
    page.evaluate("(scheme) => window.ouroTheme?.set?.(scheme)", scheme)
    page.wait_for_timeout(300)  # inks settle


def _frames(page, name, subject=None, *, center=False):
    """The Mac window and a phone, light and dark; nothing wider than the window. ``center`` puts the subject in the
    middle of the view, clear of the room's bar and anything floating under it."""
    for size, tag in ((MAC, "mac"), (PHONE, "phone")):
        page.set_viewport_size(size)
        for scheme in ("light", "dark"):
            _theme(page, scheme)
            if subject is not None and subject.count() and center:
                subject.first.evaluate("el => el.scrollIntoView({ block: 'center' })")
                page.wait_for_timeout(200)
            elif subject is not None and subject.count():
                subject.first.scroll_into_view_if_needed()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth + 1"), (name, size)
            capture(page, f"{name}-{tag}-{scheme}")
    _theme(page, "light")
    page.set_viewport_size(MAC)


def _record(**extra):
    """A remote session's permission record as ``remote_deadline`` keeps it: sent ten minutes ago, its deadline
    confirmed by the engine."""
    now = time.time()
    return {"invocation_id": INVOCATION, "run_id": REMOTE_RUN, "connection": "vps",
            "installation_id": INSTALLATION,
            "policy": "stop", "finish_until": None, "period_sec": 900, "bound_at": now + 3600,
            "requested_at": "", "requested_local": now + 840, "grace": 5.0, "state": "confirmed", "boundary": "cgroup",
            "confirmed": {"at": "", "local": now + 835, "revision": 3, "read": now, "margin": 5.0, "grace": 5.0},
            "deadline_state": "armed",
            "sent": {"files": 2318, "bytes": 41_000_000, "inputs": 2, "instructions_bytes": 12_400, "at": now - 600},
            "created": now - 600, **extra}


@pytest.fixture
def screens(subscription_ui, host, tmp_path, monkeypatch):  # noqa: F811
    """The SPA with a room's history, the computers state and the real engine-connection routes."""
    from ouroboros import remote_deadline, remote_identity
    from ouroboros.gateway.engine_connections import engine_connection_routes

    ui = subscription_ui
    monkeypatch.setattr(remote_identity, "this_computer_name", lambda: "MacBook Pro")  # never this Mac's own name
    host.set_rows([{**host.rows[0], "label": "build-box"}])
    folder = tmp_path / "remote_permissions"
    monkeypatch.setattr(remote_deadline, "_dir", lambda root=None: folder)
    ui["fixture"]["catalog"] = CATALOG
    ui["settings"]["OUROBOROS_MODEL"] = "claudexor::codex=gpt-6-astra"
    data = tmp_path / "data"
    producer = Producer(data, monkeypatch)
    # Custody, the sessions' index and history all read this test's own data root: a run id an earlier test ended
    # (settled, its copy released) never stands for this one's.
    from ouroboros import config
    monkeypatch.setattr(config, "DATA_DIR", data)
    # The real history endpoint answering as the host does, naming the profile the page's document proves (a page
    # that proves one reads only such answers, web/modules/api_client.js chatHistory).
    history = history_client(data, PREVIEW_SCOPE)
    # The stand's engine named whole, as a real start records it (remote_deadline.proven_ref): its connection, SSH
    # address, engine home, store and SSH principal. A partial binding is history, never a card's session (#4583).
    engine_ref = {"kind": "remote", "connection": "vps", "ssh_host": host.rows[0]["ssh_host"],
                  "engine_home": host.rows[0]["engine_home"], "store": STORE, "principal": PRINCIPAL}
    answers = []
    with TestClient(Starlette(routes=engine_connection_routes())) as engines:
        def forward(route):
            request = route.request
            url = urlparse(request.url)
            response = engines.request(request.method, url.path + (f"?{url.query}" if url.query else ""),
                                       content=request.post_data_buffer or None,
                                       headers={"content-type": "application/json"} if request.post_data_buffer else None)
            answers.append(response.text)
            route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

        def history_route(route):
            url = route.request.url
            response = history.get(url[url.index("/api/chat/history"):])
            route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

        def state_route(route):
            route.fulfill(content_type="application/json", body=json.dumps({
                "supervisor_ready": True, "active_chat_activities": [], "projects": [], "sha": "screens",
                "main_route": {"model": "claudexor::codex=gpt-6-astra", "use_local": False},
                "processing_tiers": {"main": "", "default": ""}, "computers": COMPUTERS}))

        page = ui["page"]
        page.route("**/api/state", state_route)
        page.route("**/api/chat/history*", history_route)
        page.route("**/api/engine-connections**", forward)
        # The serving socket proves the same profile first (gateway/ws.py), as every room's page hears it.
        sockets = []

        def connected(ws):
            sockets.append(ws)
            ws.send(PROFILE_FRAME)
            ws.send(json.dumps({"type": "heartbeat"}))

        page.route_web_socket("**/ws", connected)
        page.set_viewport_size(MAC)
        yield {**ui, "host": host, "producer": producer, "records": folder, "answers": answers,
               "engine_ref": engine_ref, "sockets": sockets}
        assert not [text for text in answers if TOKEN in text], "no answer ever carries the engine's token"


def _open_chat(ui):
    page = ui["page"]
    page.goto(ui["url"])
    page.wait_for_selector("#chat-input")
    page.wait_for_function("() => document.querySelector('#chat-model-mode')?.dataset.known === 'true'", timeout=30_000)
    return page


def test_the_model_sheet_offers_a_connected_engines_source_and_plus_names_no_engine(screens):
    from playwright.sync_api import expect

    from ouroboros import remote_engines

    remote_engines.check("vps")  # this Mac's tunnel is open: the computer's own catalog answers through it
    page = _open_chat(screens)
    page.click("#chat-model-mode .chat-model-head")
    sheet = page.locator(".ui-popup.model-sheet")
    expect(sheet.locator(".chat-model-row").first).to_be_visible(timeout=20_000)
    sources = sheet.locator('[data-row="sources"]')
    expect(sources).to_be_visible(timeout=20_000)
    sources.locator(".chat-model-cell").click()
    remote = sheet.locator('[data-row="source:remote:vps:codex"]')
    expect(remote).to_contain_text("build-box", timeout=20_000)
    assert remote.locator(".computer-mark-glyph").count() == 1, "the computer's source wears the server glyph"
    for other in ("subscription:codex", "openrouter"):
        assert sheet.locator(f'[data-row="source:{other}"] .computer-mark-glyph').count() == 0, other
    _frames(page, "10-model-sheet-sources", sheet)
    remote.locator(".chat-model-cell").click()
    expect(sheet.locator('[data-row="route|claudexor@vps::codex=gpt-6-remote"]')).to_contain_text("gpt-6-remote")
    _frames(page, "11-model-sheet-build-box", sheet)
    page.keyboard.press("Escape")
    page.keyboard.press("Escape")

    # v5: where helper sessions run is each agent's own Engine (Settings › Agents) and Settings' default; the room's
    # "+" carries no engine and no room-wide placement, and nothing in the room switches every new session at once.
    page.click("#chat-plus")
    menu = page.locator(".chat-plus-menu")
    expect(menu).to_be_visible(timeout=10_000)
    expect(menu).not_to_contain_text("build-box")
    expect(menu).not_to_contain_text("Agent sessions")
    expect(menu).not_to_contain_text("This computer")
    page.keyboard.press("Escape")
    assert page.locator("[data-room-computer], [data-computer-default]").count() == 0, "no room or header engine switch"


def _journal(run_id, words):
    steps = [[_harness(1, "message", text=words), _harness(2, "tool_call", tool={"name": "Read", "target": "web/modules/chat.js"}),
              _harness(3, "tool_result", tool={"name": "Read", "status": "ok"}),
              _harness(4, "tool_call", tool={"name": "Bash", "target": "node --test web/tests"})]]
    for event in steps[0]:
        event["run_id"] = run_id
    daemon = Daemon(steps, run_id=run_id)
    daemon.revealed = 1
    return daemon


def _card_with_two_sessions(screens, *, more=()):
    """A root that delegated two sessions, each where its recorded run (its custody row) says: one on build-box, one on
    this Mac; no row's computer is read from another's absence. ``more``: further sessions on build-box, each
    ``(run_id, invocation, words)``."""
    from ouroboros import config
    from ouroboros import delegate_custody as custody

    remote = dict(screens["engine_ref"])
    for run_id, invocation, engine in ((REMOTE_RUN, INVOCATION, remote), (LOCAL_RUN, "inv-local-1", {}),
                                       *((run, inv, remote) for run, inv, _words in more)):
        assert custody.record_started(config.DATA_DIR, custody.RunCustody(
            run_id=run_id, task_id=ROOT, invocation_id=invocation, route_id="codex", model="m", access="full",
            mode="agent", ledger_root=str(config.DATA_DIR), engine_ref=dict(engine), daemon_store_id=STORE))
    producer = screens["producer"]
    worker = producer.worker(ROOT, None)
    producer.say(worker, "Coordinating the release check on two computers.")
    for run_id, words in ((REMOTE_RUN, "Running the browser suite on build-box."),
                          (LOCAL_RUN, "Checking the release notes here."),
                          *((run, said) for run, _inv, said in more)):
        producer.observe(worker, _gateway(_journal(run_id, words)), run_id, 4, after=0)


def _write(screens, record):
    """One scene's permission record, written whole on the stand's engine. A record once terminal stays terminal
    (``remote_deadline._write``), so a scene after an ended one starts from no record and no live marker."""
    from ouroboros import remote_deadline

    path = remote_deadline._path(record["invocation_id"])
    path.unlink(missing_ok=True)
    remote_deadline._marker(None, path.stem).unlink(missing_ok=True)
    remote_deadline._write({**record, "engine_ref": dict(screens["engine_ref"])})


def _show_card(screens, *, expand=True):
    page = _open_chat(screens)
    card = page.locator(f'.chat-live-card[data-task-id="{ROOT}"]')
    card.wait_for(timeout=20_000)
    if expand and card.get_attribute("data-expanded") != "1":
        card.locator("[data-live-disclosure]").first.click()
    page.wait_for_timeout(600)  # its remote facts are read once the room's computers are known
    return page, card


def test_live_card_separates_the_silent_window_from_the_confirmed_task_bound(screens):
    """A four-hour window is not a four-hour promise, and a known end is not a confirmed stop."""
    from playwright.sync_api import expect

    _card_with_two_sessions(screens)
    now = time.time()
    bound = int(now) + 30 * 60
    window = {"period_sec": 4 * 3600, "bound_at": bound, "posted": now - 600}
    _write(screens, _record(**window, confirmed=None, state="unconfirmed", deadline_state=""))
    screens["page"].clock.install()
    page, card = _show_card(screens)
    facts = card.locator(f'.remote-session-facts[data-remote-session="{INVOCATION}"]')
    runs_on = facts.locator(".chat-live-fact").filter(has=page.get_by_text("Runs on", exact=True))
    stop = facts.locator('[data-remote-policy="stop"]')
    finish = facts.locator('[data-remote-policy="finish_until"]')
    selected = facts.locator('[data-remote-policy][aria-checked="true"]')
    # A slightly earlier confirmation makes a UI that substitutes the task bound for ends_at fail this journey.
    local = bound - 90
    hhmm = page.evaluate("epoch => new Date(epoch * 1000).toTimeString().slice(0, 5)", local + 10)
    expect(runs_on).to_contain_text(re.compile(r"not confirmed|unconfirmed", re.IGNORECASE), timeout=20_000)
    expect(runs_on).not_to_contain_text(hhmm)
    expect(selected).to_have_count(0)

    # A fresh poll of the real listing brings the recorded engine confirmation to the same open card.
    confirmed = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(local)), "local": local,
                 "revision": 4, "read": now, "margin": 5.0, "grace": 5.0}
    _write(screens, _record(**window, confirmed=confirmed, deadline_origin="own"))
    page.clock.fast_forward(31_000)
    expect(stop).to_have_attribute("aria-checked", "true", timeout=20_000)
    expect(stop).to_contain_text(re.compile(r"\b4\s*(?:h\b|hours?\b)", re.IGNORECASE))
    expect(finish).to_be_disabled()
    expect(runs_on).to_contain_text(hhmm)
    _frames(page, "28-card-silent-window-task-bound", facts, center=True)

    # Only seed the ledger state the display would receive; this never presses Emergency Stop or contacts a host.
    _write(screens, _record(**window, confirmed=confirmed, deadline_origin="own", owed_stop=True))
    screens["sockets"][-1].send(json.dumps({"type": "heartbeat"}))  # only the remote Stop is unconfirmed
    page.clock.fast_forward(31_000)
    line = card.locator(f'.remote-session-line[data-remote-session="{INVOCATION}"]')
    expect(line).to_contain_text("Stop asked, not confirmed", timeout=20_000)
    expect(line).to_contain_text(hhmm)
    expect(facts.locator("[data-remote-policy]:enabled")).to_have_count(0)
    expect(line).not_to_contain_text("confirmed its processes are gone")
    assert not screens["host"].ssh_calls(), "reading the deadline and stop status must not attach to the engine"
    _frames(page, "29-card-bounded-stop-unconfirmed", line, center=True)


def test_a_missed_listing_makes_the_deadline_historical_until_a_fresh_read(screens):
    from playwright.sync_api import expect

    _card_with_two_sessions(screens)
    _write(screens, _record())
    screens['page'].clock.install()
    page, card = _show_card(screens)
    facts = card.locator(f'.remote-session-facts[data-remote-session="{INVOCATION}"]')
    expect(facts).to_contain_text('stops no later than', timeout=20_000)
    # The page misses a poll. Its host may have renewed while it was out of touch.
    pattern = '**/api/engine-connections**'

    def unavailable(route):
        route.fulfill(status=503, content_type='application/json', body='{}')

    page.route(pattern, unavailable)
    with page.expect_response(lambda r: '/api/engine-connections' in r.url and r.status == 503):
        page.clock.fast_forward(31_000)
    expect(facts).to_contain_text('Last confirmed deadline', timeout=20_000)
    expect(facts).not_to_contain_text('stops no later than')
    _frames(page, '31-card-last-confirmed', facts, center=True)
    page.unroute(pattern, unavailable)
    # Keep the socket alive between the two polls: a second, independent loss at the watchdog's 45 s
    # would invalidate the recovery read. This journey isolates a missed HTTP listing.
    screens['sockets'][-1].send(json.dumps({'type': 'heartbeat'}))
    with page.expect_response(lambda r: '/api/engine-connections' in r.url and r.status == 200):
        page.clock.fast_forward(31_000)
    expect(facts).to_contain_text('stops no later than', timeout=20_000)
    expect(facts).not_to_contain_text('Last confirmed deadline')
    assert not screens['host'].ssh_calls()


def test_card_can_keep_stop_when_an_earlier_finish_may_still_land(screens):
    """A rejected Stop doesn't settle an earlier lost Finish. Show both and keep the selected action usable."""
    from playwright.sync_api import expect

    _card_with_two_sessions(screens)
    now = int(time.time())
    until = now + 3000
    _write(screens, _record(
        press_id="keep-stop", deadline_origin="own",
        change={"at": now - 1, "state": "not_applied", "code": "refused", "policy": "stop"},
        asked={"id": "first", "press_id": "first", "revision": 3, "sent": now - 30, "pressed": now - 32,
               "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(until - 10)), "local": until,
               "policy": "finish_until", "finish_until": until},
    ))
    page, card = _show_card(screens)
    facts = card.locator(f'.remote-session-facts[data-remote-session="{INVOCATION}"]')
    keep = facts.locator('[data-remote-policy="stop"][aria-checked="true"][data-remote-keep]')
    expect(keep).to_be_enabled(timeout=20_000)
    result = facts.locator('[data-remote-result]')
    expect(result).to_contain_text('not applied there')
    expect(result).to_contain_text('Earlier choice: Finish')
    expect(result).to_contain_text('To keep Stop')
    expect(facts.locator('.chat-live-fact').first).to_contain_text('deadline not confirmed')
    _frames(page, '30-card-keep-stop', facts, center=True)


def test_a_card_says_where_each_session_runs_what_was_sent_what_came_home_and_an_outage(screens):
    from playwright.sync_api import expect

    from ouroboros import remote_returns

    _card_with_two_sessions(screens)
    _write(screens, _record())
    page, card = _show_card(screens, expand=False)
    _frames(page, "20-card-two-sessions", card)
    card.locator("[data-live-disclosure]").first.click()
    facts = card.locator(".remote-session-facts")
    expect(facts).to_contain_text("Runs on", timeout=20_000)
    expect(facts).to_contain_text("build-box")
    expect(facts).to_contain_text("stops no later than")
    expect(facts).to_contain_text("2,318 files (41 MB)")
    expect(facts).to_contain_text("Ouroboros on MacBook Pro")
    # Each delegated row names the computer its own recorded run names: the server glyph for build-box, the monitor for
    # This Mac.
    expect(card.locator(f'.chat-live-line[data-run-id="{REMOTE_RUN}"] .remote-run-place')).to_contain_text("build-box")
    expect(card.locator(f'.chat-live-line[data-run-id="{LOCAL_RUN}"] .remote-run-place')).to_contain_text("This computer")
    _frames(page, "21-card-sent-details", facts)

    remote_returns.record_unreturned(INVOCATION, [{"path": "build/trace.zip", "bytes": 61_000_000, "reason": "too large"}])
    _write(screens, _record(state="terminal", ended="succeeded", deadline_state="closed",
                            returned={"state": "applied", "changed_files": 3, "ignored": 1, "evidence_files": 2,
                                      "at": time.time() - 60}))
    page, card = _show_card(screens)
    facts = card.locator(".remote-session-facts")
    expect(facts).to_contain_text("1 file still on build-box (below); came back at", timeout=20_000)
    expect(facts).to_contain_text("Let them go")
    _frames(page, "22-card-returned-details", facts)
    remote_returns.release(INVOCATION)

    _write(screens, _record(unreachable_since=time.time() - 240, unreachable_code="remote_engine_unreachable"))
    page, card = _show_card(screens)
    expect(card.locator(".remote-session-line")).to_contain_text("Unconfirmed", timeout=20_000)
    _frames(page, "23-outage-banner", card.locator(".remote-session-line"), center=True)

    _write(screens, _record(unreachable_since=time.time() - 240, unreachable_code="remote_engine_unreachable",
                            owed_stop=True))
    page, card = _show_card(screens)
    expect(card.locator(".remote-session-line")).to_contain_text("Stop asked, not confirmed", timeout=20_000)
    _frames(page, "24-stop-sent-not-confirmed", card.locator(".remote-session-line"), center=True)

    _write(screens, _record(deadline_state="enforcing"))
    page, card = _show_card(screens)
    expect(card.locator(".remote-session-line")).to_contain_text("Stopping", timeout=20_000)
    expect(card.locator(".remote-session-facts")).to_contain_text("build-box is stopping it: its deadline came")
    _frames(page, "25-card-deadline-enforcing", card.locator(".remote-session-line"), center=True)

    _write(screens, _record(refused_code="run_deadline_frozen"))  # a refusal this Mac has no rule for: its code
    page, card = _show_card(screens)
    expect(card.locator(".remote-session-line")).to_contain_text("Renewal not accepted there (run_deadline_frozen)",
                                                                  timeout=20_000)
    expect(card.locator(".remote-session-facts")).to_contain_text("its engine did not accept the renewal")
    _frames(page, "26-renewal-not-accepted", card.locator(".remote-session-line"), center=True)


def test_two_helpers_on_build_box_keep_their_own_facts_and_an_owed_stop_stays_unconfirmed(screens):
    """Two helpers of one root on build-box: each Details block carries its own session's facts (what was sent for
    it), never the other's; only the session whose stop is owed has a foot line, and that stop is said asked and not
    confirmed, never stopped."""
    from playwright.sync_api import expect

    _card_with_two_sessions(screens, more=[(REMOTE_RUN_2, INVOCATION_2, "Building the docs on build-box.")])
    _write(screens, _record())
    _write(screens, _record(invocation_id=INVOCATION_2, run_id=REMOTE_RUN_2, owed_stop=True,
                            sent={"files": 12, "bytes": 300_000, "inputs": 0, "instructions_bytes": 9_000,
                                  "at": time.time() - 300}))
    page, card = _show_card(screens)
    first = card.locator(f'.remote-session-facts[data-remote-session="{INVOCATION}"]')
    second = card.locator(f'.remote-session-facts[data-remote-session="{INVOCATION_2}"]')
    expect(first).to_contain_text("2,318 files (41 MB)", timeout=20_000)
    expect(second).to_contain_text("12 files (300 KB)", timeout=20_000)
    expect(first).not_to_contain_text("12 files")
    expect(second).not_to_contain_text("2,318 files")
    for run_id in (REMOTE_RUN, REMOTE_RUN_2):
        expect(card.locator(f'.chat-live-line[data-run-id="{run_id}"] .remote-run-place')).to_contain_text("build-box")
    expect(card.locator(f'.chat-live-line[data-run-id="{LOCAL_RUN}"] .remote-run-place')).to_contain_text("This computer")
    owed = card.locator(f'.remote-session-line[data-remote-session="{INVOCATION_2}"]')
    expect(owed).to_contain_text("Stop asked, not confirmed", timeout=20_000)
    expect(card.locator(f'.remote-session-line[data-remote-session="{INVOCATION}"]')).to_have_count(0)
    expect(card).not_to_contain_text("confirmed its processes are gone")
    expect(card).not_to_contain_text("stopped there")
    _frames(page, "27-two-helpers-own-facts", card, center=True)
