"""Introduce an Ouroboros in the real page on a keyless server (DESIGN "Circles and Add", Your Ouroboroses).

The owner invites from Circles: a name, a suggested rule, the one-time invitation with Copy. The other side's
introduction arrives under that invitation's token at the real ``POST /api/peer-links/introduce`` (as the accepting
installation's ``peer_links.accept_invite`` makes it), and the open sheet turns to the code check on its own; They
match starts the link here, and its row says the other side is listening with consciousness off, with the direction
in words. Nothing is wider than the window.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import re
import shutil
import urllib.request
from urllib.parse import urlsplit

import pytest

from tests.test_effort_range_browser import _launch
from tests.peer_intro_servers import SSH_ALIAS as _E2E_SSH_ALIAS, fake_ssh_peer_env  # noqa: F401 - pytest fixture import
from tests.test_ui_smoke_playwright import _wait_supervisor_ready, direct_server_with_data  # noqa: F401 - pytest fixture import

import ouroboros.peer_channel as _peer_channel
import ouroboros.peer_link_store as _peer_link_store
import ouroboros.peer_links as _peer_links
import ouroboros.peer_ssh_manager as _peer_ssh_manager
from ouroboros import places as _places
from ouroboros.gateway.schema import contract_typed_dict, json_schema_for, validate_ingress
from ouroboros.install_identity import acting_as
from tests._peer_letters_shared import init_control_state
from types import SimpleNamespace

pytestmark = [pytest.mark.ui_browser]


def _introduce(url: str, invite: str) -> dict:
    """The accepting side's call under the one-time token, with its own (fictional) install and key hash."""
    body = invite[len("ouroboros-invite:1:"):]
    payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    request = urllib.request.Request(url + "/api/peer-links/introduce", method="POST", data=json.dumps({
        "link_id": payload["link_id"], "install_id": "install-tarel-test", "url": "http://127.0.0.1:9", "label": "Ouroboros",
        "key_sha256": hashlib.sha256(b"tarel-secret").hexdigest(), "may_start": True, "protocol": 1}).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Ouroboros-Invite": payload["token"], "X-Ouroboros-Protocol": "1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("width", [1100, 390])
def test_an_invitation_used_by_the_other_side_turns_to_the_code_check_and_connects(direct_server_with_data, engine, width):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": width, "height": 750})
        errors: list = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url + "/#circles")
            page.wait_for_selector("[data-own-block]", timeout=60_000)
            assert "None yet." in page.locator("[data-own-block]").inner_text()
            page.locator('[data-own-block] [data-own-act="introduce"]').click()
            page.locator("[data-intro-name]").fill("Tarel")
            assert page.locator("[data-intro-go]").is_disabled()
            assert page.locator("[data-intro-rule]").input_value().startswith("Tarel is my linked Ouroboros.")
            choice = page.get_by_role("group", name="Who can log in to Tarel’s computer?")
            choice.get_by_role("button", name="Other people too").click()
            assert page.locator("[data-intro-then]").inner_text() == "Tarel can write but cannot start work here."
            choice.get_by_role("button", name="Only me").press("Space")
            assert page.locator("[data-intro-then]").inner_text() == "Tarel can write and ask for work here."
            assert choice.get_by_role("button", name="Only me").evaluate("node => node === document.activeElement")
            with page.expect_request(lambda req: req.method == "POST" and req.url.endswith("/api/peer-links/invite")) as sent:
                page.locator("[data-intro-go]").click()
            assert sent.value.post_data_json["may_start"] is True
            token = page.locator("[data-intro-token]")
            token.wait_for(timeout=30_000)
            # One read-only line beside Copy, its value whole in the page: the ellipsis is drawn, never
            # in its text, and nothing is in a title.
            invite = token.inner_text().strip()
            assert invite.startswith("ouroboros-invite:1:") and "…" not in invite and token.get_attribute("title") is None
            assert token.evaluate("node => node.getBoundingClientRect().height < 64 && node.closest('.peer-invite-row')"
                                  ".querySelector('[data-intro-copy]') !== null"), "one line with Copy beside it"
            selected = token.evaluate("node => { getSelection().selectAllChildren(node); return getSelection().toString(); }")
            assert selected == invite and "\n" not in invite, "selecting the line takes the whole value, unbroken"
            assert page.locator("[data-intro-use]").inner_text() == "Not used yet"
            answer = _introduce(url, invite)
            # The open sheet reads only this local link until it appears, then asks for the code check.
            page.wait_for_selector("[data-intro-match]", timeout=30_000)
            assert page.locator(".peer-code").inner_text().replace(" ", "") == answer["code"]
            page.locator("[data-intro-match]").click()
            page.wait_for_selector(".peer-intro", state="detached", timeout=30_000)
            row = page.locator('.own-link[data-state="active"]')
            row.wait_for(timeout=30_000)
            facts = " ".join(row.locator("summary").inner_text().split())
            assert "Tarel" in facts and "Hears only · consciousness off" in facts and "Can ask for work here" in facts, facts
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0
            assert not errors, errors
        finally:
            browser.close()


def _maybe_shot(page, name: str) -> None:
    shot_dir = os.environ.get("OUROBOROS_UI_SCREENSHOT_DIR", "").strip()
    if shot_dir:
        out = pathlib.Path(shot_dir)
        out.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(out / f"{name}.png"), full_page=False)


def _new_browser_context(pw, **kwargs):
    """An explicit shared context: its pages are real tabs, never unrelated one-page contexts."""
    from playwright.sync_api import Error as PlaywrightError

    try:
        browser = pw.chromium.launch(headless=True)
    except PlaywrightError as exc:
        pytest.skip(f"chromium is not installed: {exc}")
    return browser, browser.new_context(**kwargs)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("width", [1100, 390])
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_ssh_connect_dual_codes_and_channel_reconnect_flow(direct_server_with_data, engine, width, theme):  # noqa: F811
    """Cross-machine SSH connect, dual-code verification, Channel row with Reconnect, and manual v2 paste.

    The host's SSH doors are stubbed by their contract (docs/CLIENT_CONTRACT.md): a link made with an SSH name carries
    ``ssh_auto``; ``POST …/remote-code`` reads the other computer's code each time its check opens (here: unread, then
    different, then equal); Reconnect is refused once (Panic) and then answered ``up``, and on Pause it retries only
    the channel. A receiver's row sits beside it.
    """
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    state = {"connected": False, "confirmed": False, "channel_state": "waiting_owner", "quiet_cause": "off", "paused": False}
    link_id = "lnk-velm-ssh-1"
    place_id = "place-velm-ssh-1"
    receiver_id = "place-mac-recv-1"
    created_at = "2026-11-27T08:00:00+00:00"
    remote_reads = [  # the code there, as each opening of the check reads it
        (502, {"error": "remote_code_unreadable", "refusal_code": "remote_code_unreadable",
               "detail": "box-dev answered without a code", "ssh_detail": "usage: ouroboros [-h] {serve,…}"}),
        (200, {"link_id": link_id, "remote_code": "999000", "ssh_alias": "box-dev", "code_check": "pending"}),
        (200, {"link_id": link_id, "remote_code": "418207", "ssh_alias": "box-dev", "code_check": "confirmed"}),
    ]
    reconnects = [(409, {"error": "panic_active", "refusal_code": "panic_active",
                         "detail": "Panic stop is still in progress"}), (200, None), (200, None)]

    def _channel_obj() -> dict:
        if state["channel_state"] == "up":
            return {"state": "up", "since": created_at, "reason": "", "subreason": "return_check_verified", "detail": "",
                    "remote_code_check": "confirmed", "next_retry_at": None}
        if state["channel_state"] == "panic":
            return {"state": "stopped", "since": created_at, "reason": "panic", "subreason": "", "detail": "", "next_retry_at": None}
        return {
            "state": "waiting_owner", "since": created_at, "reason": "auth_required", "subreason": "publickey",
            "detail": "velm@box-dev: Permission denied (publickey).", "next_retry_at": None,
        }

    def _link_obj() -> dict:
        return {
            "link_id": link_id, "place_id": place_id, "peer_label": "Velm", "peer_url": "",
            "peer_install_id": "install-velm-ssh-test", "code": "418207",
            "code_check": "confirmed" if state["confirmed"] else "pending",
            "created_at": created_at, "revoked_at": "", "remote_may_start": True, "remote_unknown_at": "",
            "state": "paused" if state["paused"] or not state["confirmed"] else "active",
            "transport": "channel", "channel_role": "opener", "ssh_alias": "box-dev", "ssh_auto": True,
            "ssh_pending_step": "",
            "channel": _channel_obj(),
        }

    def _receiver_place() -> dict:
        """The other direction's row: this side only listens, so its door listening says nothing of the Mac."""
        listening = {"state": "listening", "since": "", "reason": "", "subreason": "", "detail": "",
                     "next_retry_at": None}
        return {
            "place_id": receiver_id, "connector": "ouroboros", "provider": "ouroboros", "label": "Mac",
            "state": "active", "account_id": "install-mac-recv", "conversation_id": "lnk-mac-recv", "revision": 1,
            "notes": [], "wakes": [], "owner_accounts": [], "rooms": [], "last_activity_at": "",
            "peer": {"mine": True, "may_start": False}, "peer_facts": "",
            "peer_effective": {"messages": True, "assignments": False, "reason": "may_not_start"},
            "link": {"link_id": "lnk-mac-recv", "code": "305771", "code_check": "confirmed",
                     "peer_install_id": "install-mac-recv", "created_at": "2026-11-26T08:00:00+00:00", "revoked_at": "",
                     "remote_may_start": True, "remote_unknown_at": "", "transport": "channel",
                     "channel_role": "receiver", "ssh_alias": "", "channel": listening},
        }

    def _places_payload() -> dict:
        places_list = [_receiver_place()]
        if state["connected"]:
            quiet = None
            if state["confirmed"] and state["quiet_cause"] == "off":
                quiet = {"cause": "off", "word": "Hears only · consciousness off", "note": "", "door": ""}
            elif state["confirmed"] and state["quiet_cause"] == "panic":
                quiet = {"cause": "panic", "word": "Stopped by Panic", "note": "", "door": ""}
            places_list.append({
                "place_id": place_id, "connector": "ouroboros", "provider": "ouroboros", "label": "Velm",
                "state": "paused" if state["paused"] or not state["confirmed"] else "active", "account_id": "install-velm-ssh-test",
                "conversation_id": link_id, "revision": 2,
                **({"quiet": quiet} if quiet else {}),
                "notes": [{"note_id": "n1", "text": "Velm is my linked Ouroboros.", "author": "owner", "at": created_at}],
                "wakes": [], "owner_accounts": [], "rooms": [], "last_activity_at": "",
                "peer": {"mine": True, "may_start": True},
                "peer_effective": {"messages": True, "assignments": True, "reason": ""}
                    if state["confirmed"] and not state["paused"] else {"messages": False, "assignments": False,
                                                                        "reason": "paused" if state["confirmed"] else "code_check_pending"},
                "peer_facts": "Velm is linked over SSH.",
                "link": _link_obj(),
            })
        return {"connectors": [], "circles": [], "places": places_list}

    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": width, "height": 780})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)});")
        try:
            page.route("**/api/places", lambda route: route.fulfill(
                status=200, content_type="application/json", body=json.dumps(_places_payload()),
            ) if route.request.method == "GET" else route.continue_())
            page.route("**/api/peer-links/connect-ssh", lambda route: (
                state.__setitem__("connected", True),
                route.fulfill(status=200, content_type="application/json", body=json.dumps({
                    "link": _link_obj(), "remote_code": "418207", "ssh_alias": "box-dev", "code_check": "pending",
                })),
            ))
            page.route(f"**/api/peer-links/{link_id}/confirm", lambda route: (
                state.__setitem__("confirmed", True),
                route.fulfill(status=200, content_type="application/json", body=json.dumps(_link_obj())),
            ))
            def _remote_code(route):
                status, body = remote_reads.pop(0)
                route.fulfill(status=status, content_type="application/json", body=json.dumps(body))

            def _reconnect(route):
                status, body = reconnects.pop(0)
                if status == 200:
                    state["channel_state"] = "up"
                    body = {"ok": True, "check": "completed", "link": _link_obj()}
                route.fulfill(status=status, content_type="application/json", body=json.dumps(body))

            # The check reads this link's own record here before the code there (GET /api/peer-links/{id}).
            page.route(f"**/api/peer-links/{link_id}", lambda route: route.fulfill(
                status=200, content_type="application/json", body=json.dumps({"link": _link_obj()})))
            page.route(f"**/api/peer-links/{link_id}/remote-code", _remote_code)
            page.route(f"**/api/peer-links/{link_id}/reconnect", _reconnect)
            page.route("**/api/peer-links/accept", lambda route: route.fulfill(
                status=200, content_type="application/json", body=json.dumps({
                    "link_id": "lnk-manual-v2", "peer_label": "Kora", "peer_url": "",
                    "peer_install_id": "install-kora-v2", "remote_may_start": True,
                    "expires_at": "2099-01-01T00:00:00+00:00", "remote": True,
                    "transport": "channel", "door_dir": "/srv/kora/peer",
                }),
            ))

            page.goto(url + "/#circles")
            page.wait_for_selector("[data-own-block]", timeout=60_000)
            page.evaluate(f"document.documentElement.setAttribute('data-theme', {json.dumps(theme)});")

            # 1. Automated SSH connect sheet (C4: exact one new SSH name field, zero extra permission toggles) + dual codes.
            page.locator('[data-own-block] [data-own-act="introduce"]').click()
            page.locator("[data-intro-name]").fill("Velm")
            assert page.locator("[data-intro-go]").inner_text() == "Create invitation"
            there = page.locator("[data-intro-there]")
            assert there.inner_text() == "The other side decides whether you can ask for work there."
            page.locator("[data-intro-ssh]").fill("box-dev")
            assert page.locator("[data-intro-go]").inner_text() == "Connect"
            assert page.locator("[data-intro-go]").is_disabled()
            assert page.locator("[data-intro-remote-may-start]").count() == 0, "C4: no new Ask-for-work-there toggle"
            # Before Connect, the one line says what Connect allows there (connect-ssh sends remote_may_start).
            assert there.inner_text() == ("Connect also lets this Ouroboros ask Velm for work there; "
                                          "you can turn that off in Circles on box-dev.")
            assert page.locator("[data-intro-rule]").get_attribute("maxlength") == "2000"
            page.get_by_role("group", name="Who can log in to Velm’s computer?").get_by_role("button", name="Only me").click()
            assert not page.locator("[data-intro-go]").is_disabled()
            _maybe_shot(page, f"intro-ssh-{engine}-{theme}-{width}")
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0

            with page.expect_request(lambda r: r.method == "POST" and r.url.endswith("/api/peer-links/connect-ssh")) as sent_ssh:
                page.locator("[data-intro-go]").click()
            assert sent_ssh.value.post_data_json["ssh_alias"] == "box-dev"
            assert sent_ssh.value.post_data_json["remote_may_start"] is True
            assert sent_ssh.value.post_data_json["may_start"] is True

            page.wait_for_selector(".peer-codes-pair", timeout=15_000)
            assert page.locator(".peer-code").count() == 2
            sheet_text = page.locator(".peer-intro").inner_text()
            assert "Code on box-dev" in sheet_text, sheet_text
            assert "Choosing They match starts the link on both computers." in sheet_text, sheet_text
            _maybe_shot(page, f"intro-codes-{engine}-{theme}-{width}")
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0

            # C1/C6: each reopening from the pending row reads this link here, then the code there. Unread: the reason
            # with Retry, They match held and Remove here; Retry reads a different code: They match stays held.
            def _reopen_check() -> None:
                page.keyboard.press("Escape")
                page.wait_for_selector(".peer-intro", state="detached", timeout=15_000)
                pending_row = page.locator(f'.own-link[data-own-row="{place_id}"]')
                pending_row.wait_for(timeout=15_000)
                remote_code = f"/api/peer-links/{link_id}/remote-code"
                with page.expect_request(lambda r: r.method == "POST" and r.url.endswith(remote_code)):
                    pending_row.locator('[data-own-act="check"]').click()

            _reopen_check()
            page.wait_for_selector("[data-intro-retry]", timeout=15_000)
            sheet_text = page.locator(".peer-intro").inner_text()
            assert "Could not read the code on box-dev." in sheet_text, sheet_text
            assert "both computers" not in sheet_text, sheet_text
            assert "ouroboros link confirm" not in sheet_text, "an automatic check never falls back to the manual prompt"
            assert page.locator("[data-intro-match]").is_disabled(), "an unread code holds They match"
            assert page.locator("[data-intro-differ]").inner_text() == "Remove here"
            raw_reply = page.locator(".peer-intro details.ui-disclosure > .ui-result-details")
            assert raw_reply.count() == 1 and not raw_reply.is_visible(), "the raw reply waits behind Details"
            _maybe_shot(page, f"intro-code-unread-{engine}-{theme}-{width}")
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0
            page.locator("[data-intro-retry]").click()
            page.wait_for_selector(".peer-codes-pair", timeout=15_000)
            differ = "The codes differ. Do not confirm: choose They differ to remove the link."
            assert differ in page.locator(".peer-intro").inner_text()
            assert page.locator("[data-intro-match]").is_disabled()
            _maybe_shot(page, f"intro-code-differ-{engine}-{theme}-{width}")
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0

            _reopen_check()
            page.wait_for_selector(".peer-codes-pair", timeout=15_000)
            assert page.locator(".peer-code").all_inner_texts() == ["418 207", "418 207"]
            assert page.locator("[data-intro-match]").inner_text() == "Confirm here"
            _maybe_shot(page, f"intro-confirm-here-{engine}-{theme}-{width}")
            with page.expect_request(lambda r: r.method == "POST" and r.url.endswith(f"/api/peer-links/{link_id}/confirm")) as sent_cf:
                page.locator("[data-intro-match]").click()
            assert sent_cf.value.post_data_json == {"confirm_remote": True}
            page.wait_for_selector(".peer-intro", state="detached", timeout=15_000)
            assert not remote_reads, "every opening read the code there once"

            # 2. C3: even with Consciousness Off (quiet.cause == "off"), closed & open row surface waiting_owner + Details + Reconnect.
            row = page.locator(f'.own-link[data-own-row="{place_id}"]')
            row.wait_for(timeout=15_000)
            summary_text = row.locator("summary.own-head").inner_text()
            assert "SSH to box-dev needs sign-in" in summary_text and "Hears only" not in summary_text, summary_text
            # The channel's raw reply behind the shared Details part (ui.css .ui-disclosure, .ui-result-details).
            channel_raw = row.locator(".own-body details.ui-disclosure > .ui-result-details")
            assert channel_raw.count() == 1 and not channel_raw.is_visible()
            assert "Unlock your SSH key (ssh-agent), then try again." in row.inner_text()
            _maybe_shot(page, f"row-waiting-{engine}-{theme}-{width}")
            row.locator(".own-body details.ui-disclosure > summary").click()
            assert "Permission denied (publickey)." in channel_raw.inner_text()
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0

            # A receiver's closed row: its door listens, which says nothing of the Mac, so never Connected.
            receiver = page.locator(f'.own-link[data-own-row="{receiver_id}"] summary.own-head')
            assert "Letters door listening" in receiver.inner_text() and "Connected" not in receiver.inner_text()
            receiver.scroll_into_view_if_needed()
            _maybe_shot(page, f"row-receiver-{engine}-{theme}-{width}")

            # 3. Reconnect refused by Panic says so (never an edit conflict); then it brings the channel up.
            row.locator('[data-own-act="reconnect"]').click()
            result = row.locator(f'[data-own-result="{place_id}:channel"]')
            said = f"[data-own-result=\"{place_id}:channel\"]"
            page.wait_for_function(f"() => (document.querySelector('{said}')?.textContent || '').includes('Panic')",
                                   timeout=15_000)
            assert result.inner_text().startswith("Panic is still in effect here. Reconnect after you return from it.")
            assert "Changed elsewhere" not in result.inner_text()
            # One Details in the row, the result's (the shared part), holding the refusal's raw reply and the channel's.
            details = row.locator(".own-body details.ui-disclosure")
            assert details.count() == 1, details.count()
            assert result.locator("details.ui-disclosure > .ui-result-details").count() == 1
            result.locator("details.ui-disclosure > summary").click()
            raw = result.locator(".ui-result-details").inner_text()
            assert "panic_active: Panic stop is still in progress" in raw, raw
            assert "Permission denied (publickey)." in raw, "the channel's raw reply stays reachable"
            _maybe_shot(page, f"row-reconnect-refused-{engine}-{theme}-{width}")
            row.locator('[data-own-act="reconnect"]').click()
            page.wait_for_function(
                f"() => (document.querySelector('[data-own-row=\"{place_id}\"]')?.innerText || '').includes('Connected via box-dev')",
                timeout=15_000,
            )
            assert row.locator('[data-own-act="reconnect"]').count() == 0
            assert "Reconnected." in page.locator(f'[data-own-result="{place_id}:channel"]').inner_text()
            assert len(reconnects) == 1
            _maybe_shot(page, f"row-connected-{engine}-{theme}-{width}")
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0

            # 3b. On Pause, after the owner unlocks the SSH key: Reconnect retries only the channel, so Stop of accepted
            # work can reach that computer again; no place edit is sent and the link stays paused.
            state.update(channel_state="waiting_owner", paused=True)
            place_edits: list[str] = []
            page.on("request", lambda r: place_edits.append(r.url) if r.method != "GET" and "/api/places/" in r.url else None)
            page.reload()
            page.wait_for_selector(f'.own-link[data-own-row="{place_id}"]', timeout=60_000)
            page.evaluate(f"document.documentElement.setAttribute('data-theme', {json.dumps(theme)});")
            paused_row = page.locator(f'.own-link[data-own-row="{place_id}"]')
            # One press opens the row; its own toggle event, a task after the press, draws the body
            # (own_ouroboroses.js onToggle). Wait for that body; a row redrawn closed before its toggle lost the press.
            if not paused_row.evaluate("node => node.open"):
                paused_row.locator("summary.own-head").click()
            opened = page.wait_for_function("""id => {
                const row = document.querySelector(`[data-own-row="${id}"]`);
                const body = Boolean(row?.querySelector('.own-body'));
                return row && (!row.open || body) ? { open: row.open, body } : null;
            }""", arg=place_id, timeout=15_000).json_value()
            assert opened == {"open": True, "body": True}, f"lost press: redrawn closed before its toggle: {opened}"
            paused_row.locator('[data-own-act="reconnect"]').wait_for(state="visible", timeout=15_000)
            assert "Letters are paused." in paused_row.inner_text()
            with page.expect_request(lambda r: r.method == "POST" and r.url.endswith(f"/api/peer-links/{link_id}/reconnect")):
                paused_row.locator('[data-own-act="reconnect"]').click()
            paused_row.locator('[data-own-act="reconnect"]').wait_for(state="detached", timeout=15_000)
            assert "Reconnected." in page.locator(f'[data-own-result="{place_id}:channel"]').inner_text()
            assert "Letters are paused." in paused_row.inner_text() and not place_edits, place_edits
            assert not reconnects
            _maybe_shot(page, f"row-paused-reconnected-{engine}-{theme}-{width}")

            # 4. C6: after Panic, row says Stopped by Panic AND keeps Reconnect working (no 409).
            state["channel_state"] = "panic"
            state["quiet_cause"] = "panic"
            state["paused"] = False
            page.reload()
            page.wait_for_selector(f'.own-link[data-own-row="{place_id}"]', timeout=60_000)
            page.evaluate(f"document.documentElement.setAttribute('data-theme', {json.dumps(theme)});")
            panic_row = page.locator(f'.own-link[data-own-row="{place_id}"]')
            panic_row.locator("summary.own-head").click()
            panic_row.locator('[data-own-act="reconnect"]').wait_for(state="visible", timeout=15_000)
            assert "Stopped by Panic" in panic_row.inner_text()
            _maybe_shot(page, f"row-panic-{engine}-{theme}-{width}")
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0

            # 5. Manual "I have an invitation" v2 paste reveals Another computer + required SSH name.
            page.locator('[data-own-block] [data-own-act="introduce"]').click()
            page.locator('[data-intro-mode] [data-effort-value="accept"]').click()
            page.locator("[data-intro-paste]").fill("ouroboros-invite:2:stub-token")
            page.wait_for_selector(".peer-from-home", timeout=15_000)
            assert "Another computer" in page.locator(".peer-from-home").inner_text()
            page.get_by_role("group", name="Who can log in to Kora’s computer?").get_by_role("button", name="Other people too").click()
            assert page.locator("[data-intro-go]").is_disabled(), "Connect stays disabled until SSH name is filled"
            page.locator("[data-intro-ssh]").fill("kora-box")
            assert not page.locator("[data-intro-go]").is_disabled()
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0
            assert not errors, errors
        finally:
            browser.close()


# Pairing and channel contracts with Python doubles (no browser).

def _unit_root(tmp_path, monkeypatch):
    """An initialized owner root whose link registry and place store the unit seams can write."""
    root = tmp_path / "owner-data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    with acting_as(root):
        init_control_state(root)
    return root


def _channel_link(root, lid, *, confirmed=True, remote_may_start=True, ssh_auto=True, ssh_alias="box-dev"):
    """A channel link row in the registry with its place, as the sheets read it."""
    place = _places.connect_place(root, connector="ouroboros", provider="ouroboros",
                                  conversation_id=lid, account_id="install-peer-test", state="active")
    row = {"transport": "channel", "channel_role": "opener", "ssh_alias": ssh_alias,
           "remote_door_dir": "/remote/ouroboros/peer", "place_id": place.place_id,
           "peer_install_id": place.account_id, "own_install_id": "install-here-test",
           "code": "123654", "created_at": "2026-11-29T00:00:00+00:00",
           "remote_may_start": remote_may_start, **({"ssh_auto": True} if ssh_auto else {}),
           **({"code_confirmed_at": "2026-11-29T00:00:00+00:00"} if confirmed else {})}
    _peer_link_store.update_registry(root, lambda doc: doc["links"].__setitem__(lid, row))
    return place.place_id, row


def test_introduction_view_carries_remote_may_start_and_validates(tmp_path, monkeypatch):
    """The pairing read serves the reverse permission the sheet's same-terms resume compares,
    and the wire contract declares every field the one JS reader of this route reads."""
    root = _unit_root(tmp_path, monkeypatch)
    _channel_link(root, "lnk-terms", confirmed=False, remote_may_start=False)
    view = _peer_links.introduction_view(root, "lnk-terms")
    assert view["remote_may_start"] is False, "the row's stored reverse permission, not a constant"
    assert not validate_ingress(view, contract_typed_dict("PeerLinkIntroView")), validate_ingress(
        view, contract_typed_dict("PeerLinkIntroView"))
    # Every field the browser reads from this route is declared.
    js_read = {"link_id", "place_id", "code_check", "peer_label", "peer_install_id", "code",
               "revoked_at", "ssh_auto", "ssh_alias", "transport", "remote_may_start", "ssh_pending_step"}
    fields = set(json_schema_for(contract_typed_dict("PeerLinkIntroView"))["properties"])
    assert js_read <= fields and set(view) == fields


def test_link_card_and_link_view_stay_within_their_declared_abi(tmp_path, monkeypatch):
    """The place card and the link view the reconnect/revoke doors return validate against
    PeerLinkView for both a same-computer and a channel link (additive keys stay declared)."""
    root = _unit_root(tmp_path, monkeypatch)
    same_place, _ = _channel_link(root, "lnk-same", ssh_auto=False, ssh_alias="")
    _peer_link_store.update_registry(root, lambda doc: doc["links"]["lnk-same"].__setitem__("transport", ""))
    card = _peer_links.link_card(root, same_place)
    view = _peer_links.link_view(root, "lnk-same")
    assert not validate_ingress(card, contract_typed_dict("PeerLinkView"))
    assert not validate_ingress(view, contract_typed_dict("PeerLinkView"))
    chan_place, _ = _channel_link(root, "lnk-chan")
    monkeypatch.setattr(_peer_channel, "door_status", lambda _r: {"listening": True, "registered": True})
    assert not validate_ingress(_peer_links.link_card(root, chan_place), contract_typed_dict("PeerLinkView"))
    assert not validate_ingress(_peer_links.link_view(root, "lnk-chan"), contract_typed_dict("PeerLinkView"))


def test_unreadable_health_check_carries_its_specific_error_and_never_leaks_off_the_up_state(
        tmp_path, monkeypatch):
    """A 503 health check keeps the channel up with last_check failed AND the specific error;
    a channel that left the up state carries its own reason and never shows the stale mark."""
    root = _unit_root(tmp_path, monkeypatch)
    lid = "lnk-health-check"
    _channel_link(root, lid, confirmed=True)
    monkeypatch.setattr(_peer_channel, "door_status", lambda _r: {"listening": True, "registered": True})
    mgr = _peer_ssh_manager._PeerSshManager(root)

    snap = SimpleNamespace(state="up", since="", reason="", subreason="", detail="",
                           next_retry_at=None, remote_code_check="confirmed", last_check="failed")
    marks: list = []
    holder = SimpleNamespace(status=lambda: snap, set_last_check=marks.append,
                            set_up_note=lambda *a, **k: None)
    mgr._holders[lid] = _peer_ssh_manager._ManagedHolder(lid, "box-dev", "/dd", holder)

    def unreadable(*_args, **_kwargs):
        raise _peer_link_store.PeerLinkError("store_unavailable", "the link registry could not be read now", 503)

    monkeypatch.setattr(_peer_channel, "check_channel", unreadable)
    assert mgr._observe_channel(holder, SimpleNamespace(link_id=lid, session="sess")) is None
    assert marks == ["failed"]
    observed = mgr.channel_status_for_link(lid)
    assert observed["last_check"] == "failed"
    assert "store_unavailable" in observed["last_check_detail"], observed
    assert "could not be read now" in observed["last_check_detail"]

    snap.state = "failed"  # the channel left up: its own reason speaks, the stale mark never leaks
    snap.reason, snap.detail = "host_unreachable", "Connection timed out"
    left = mgr.channel_status_for_link(lid)
    assert "last_check" not in left and "last_check_detail" not in left, left


@pytest.mark.parametrize("kind", ["automatic_pending", "automatic_confirmed", "manual"])
def test_remove_here_never_sends_a_remote_revocation(tmp_path, monkeypatch, kind):
    """Remove here retires the local link; the other side requires an explicit separate choice."""
    root = _unit_root(tmp_path, monkeypatch)
    lid = "lnk-local-remove"
    _channel_link(root, lid, confirmed=kind == "automatic_confirmed", ssh_auto=kind != "manual")

    def no_remote_pairing(*_args):
        pytest.fail("Remove here cannot contact the other computer")

    monkeypatch.setattr(_peer_ssh_manager, "_manager_for_pairing", no_remote_pairing)
    removed = _peer_ssh_manager.revoke_with_remote(root, lid, revoke_remote=False)
    assert removed["revoked_at"] and removed["state"] == "removed"
    assert "remote_revoked" not in removed


@pytest.mark.parametrize("receipt", ["unusable_ack", "local_store_unreadable"])
def test_an_unsettled_confirmation_is_not_resent_or_remotely_reverted(tmp_path, monkeypatch, receipt):
    root = _unit_root(tmp_path, monkeypatch)
    lid = "lnk-confirm-receipt"
    _channel_link(root, lid, confirmed=False)
    mgr = _peer_ssh_manager._PeerSshManager(root)
    monkeypatch.setattr(mgr, "_read_remote_code", lambda lid, alias: ("123654", "pending"))
    calls = []

    def record_write(_lid, _alias, argv, **_kwargs):
        calls.append(argv[1])
        return SimpleNamespace(returncode=0, stdout=json.dumps({"link": {
            "link_id": lid, "code_check": "confirmed", "code": "" if receipt == "unusable_ack" else "123654",
        }}), stderr="", timed_out=False, reason="")

    monkeypatch.setattr(mgr, "_run_remote_for_link", record_write)
    monkeypatch.setattr(mgr, "_revoke_remote", lambda *_: pytest.fail("must not revoke the other side"))
    checked = []
    monkeypatch.setattr(mgr, "_check_retained_pair", lambda _lid, _row, remote: checked.append(remote["link_id"]))

    def local_commit(*_args, **_kwargs):
        if receipt == "unusable_ack":
            pytest.fail("the unusable receipt cannot lead to a local commit")
        raise _peer_link_store.PeerLinkError("peer_links_unreadable", "The registry could not be read now.", 503)

    monkeypatch.setattr(mgr, "_confirm_local", local_commit)
    with pytest.raises(_peer_link_store.PeerLinkError) as refused:
        mgr.confirm_with_remote(lid, confirm_remote=True)
    assert refused.value.code == ("remote_confirm_unconfirmed" if receipt == "unusable_ack" else "peer_links_unreadable")
    assert _peer_links.introduction_view(root, lid)["ssh_pending_step"] == "confirm"
    assert checked == ([] if receipt == "unusable_ack" else [lid])

    with pytest.raises(_peer_link_store.PeerLinkError) as refused_again:
        mgr.confirm_with_remote(lid, confirm_remote=True)
    assert refused_again.value.code == "remote_confirm_unconfirmed"
    assert calls == ["confirm"]


def test_connect_ssh_refuses_cleanly_once_the_manager_is_shutting_down(tmp_path, monkeypatch):
    """A manager that stopped serving holds refuses a new introduction instead of starting
    one it cannot supervise."""
    root = _unit_root(tmp_path, monkeypatch)
    mgr = _peer_ssh_manager._PeerSshManager(root)
    mgr._stopped = True
    monkeypatch.setattr(_peer_channel, "require_door_running", lambda _root: ("/dd", "/dd/door.sock"))

    def must_not_run(*_args, **_kwargs):
        raise AssertionError("a stopped manager must not introduce")

    monkeypatch.setattr(mgr, "_connect_ssh", must_not_run)
    with pytest.raises(_peer_link_store.PeerLinkError) as refused:
        mgr.connect_ssh(ssh_alias="box-dev", may_start=True)
    assert (refused.value.code, refused.value.status) == ("peer_door_not_running", 503)


@pytest.mark.parametrize("code", ["introduce_refused", "introduce_unreachable"])
def test_initial_automatic_introduction_refusal_and_unknown_keep_different_records(tmp_path, monkeypatch, code):
    root = _unit_root(tmp_path, monkeypatch)
    monkeypatch.setattr(_peer_channel, "require_door_running", lambda _root: ("/dd", "/dd/door.sock"))
    monkeypatch.setattr(_peer_channel, "verify_channel_socket", lambda _root, path, **_kw: path)
    monkeypatch.setattr(_peer_channel, "opener_socket_path", lambda *_: tmp_path / "opener.sock")
    writes = []

    def answer(_url, _token, body, *, channel_path=""):
        writes.append(body["link_id"])
        raise _peer_link_store.PeerLinkError(code, status=502)

    monkeypatch.setattr(_peer_links, "_post_introduce", answer)

    # A real v2 invitation from a second root names the link id this side accepts.
    other = tmp_path / "other-data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(other))
    with acting_as(other):
        init_control_state(other)
        invite = _peer_links.create_invite(other, may_start=False, remote=True, label="Velm")
    lid = invite["link_id"]
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    attempt = "connect-" + "a" * 32
    _peer_links.reserve_ssh_connect_attempt(root, attempt, "box-dev")

    with pytest.raises(_peer_link_store.PeerLinkError) as refused:
        _peer_links.accept_invite(root, invite["invite"], may_start=True, ssh_alias="box-dev",
                                  _start_channel=lambda: "aabbccddeeff", _ssh_auto=True, _connect_attempt=attempt)
    assert (refused.value.code, refused.value.status) == (code, 502)
    assert writes == [lid]
    stored = _peer_links.read_ssh_connect_attempt(root, attempt)["link"]
    assert stored["link_id"] == lid and stored["code_check"] == "pending"
    records = _places.place_records(root, persist_import=False)
    if code == "introduce_refused":
        assert stored["revoked_at"]
        assert not _peer_link_store.token_path(root, lid).exists()
        assert not [p for p in records.places.values() if p.connector == "ouroboros"]
    else:
        assert not stored["revoked_at"] and stored["ssh_pending_step"] == "introduce"
        assert _peer_link_store.token_path(root, lid).is_file()
        assert records.places[stored["place_id"]].state == "paused"


_FITS = """sheet => {
    // The sheet, its body and its foot hold their words: nothing scrolls sideways, nothing reaches past the body.
    const parts = [sheet, sheet.querySelector('.ui-modal-body'), sheet.querySelector('.ui-modal-actions')];
    const wide = parts.filter(node => node.scrollWidth > node.clientWidth).map(node => node.className);
    const edge = sheet.querySelector('.ui-modal-body').getBoundingClientRect().right + 0.5;
    const past = [...sheet.querySelectorAll('.ui-modal-body *')]
        .filter(node => node.getBoundingClientRect().right > edge).map(node => node.tagName + '.' + node.className);
    return { wide, past, sheet: [sheet.scrollWidth, sheet.clientWidth] };
}"""


@pytest.mark.parametrize(("engine", "theme"), [("chromium", "dark"), ("webkit", "light")])
def test_a_long_ssh_name_wraps_inside_the_introduce_sheet(direct_server_with_data, engine, theme):  # noqa: F811
    """A valid 72-character host name without a hyphen (one word no line break may split) in every state of the sheet at
    390 px: typed, connecting, the code it could not read, both codes. The sheet's own width is asserted, not only the
    page's (the sheet scrolls by itself)."""
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    host = "researchclustergpu00017trainnode.labnorthinternal.examplecorporation.net"
    assert len(host) == 72
    link_id, place_id = "lnk-long-ssh-1", "place-long-ssh-1"
    link = {"link_id": link_id, "place_id": place_id, "peer_label": "Velm", "peer_url": "",
            "peer_install_id": "install-long", "code": "418207", "code_check": "pending",
            "created_at": "2026-11-27T08:00:00+00:00", "revoked_at": "",
            "remote_may_start": True, "remote_unknown_at": "", "state": "paused", "transport": "channel",
            "channel_role": "opener", "ssh_alias": host, "ssh_auto": True, "ssh_pending_step": "",
            "channel": {"state": "up", "since": "", "reason": "code_check_pending", "subreason": "", "detail": "",
                        "next_retry_at": None}}
    held: list = []
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 390, "height": 780})
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)});")
        try:
            empty = json.dumps({"connectors": [], "circles": [], "places": []})
            page.route("**/api/places", lambda route: route.fulfill(status=200, content_type="application/json",
                                                                   body=empty)
                       if route.request.method == "GET" else route.continue_())
            page.route("**/api/peer-links/connect-ssh", lambda route: held.append(route))  # answered below, by hand
            # Retry reads the record Connect made here before the code there (GET /api/peer-links/{id}).
            page.route(f"**/api/peer-links/{link_id}", lambda route: route.fulfill(
                status=200, content_type="application/json", body=json.dumps({"link": link})))
            page.route(f"**/api/peer-links/{link_id}/remote-code", lambda route: route.fulfill(
                status=200, content_type="application/json",
                body=json.dumps({"link_id": link_id, "remote_code": "418207", "ssh_alias": host, "code_check": "pending"})))
            page.goto(url + "/#circles")
            page.wait_for_selector("[data-own-block]", timeout=60_000)
            page.evaluate(f"document.documentElement.setAttribute('data-theme', {json.dumps(theme)});")
            page.locator('[data-own-block] [data-own-act="introduce"]').click()
            page.locator("[data-intro-name]").fill("Velm")
            page.locator("[data-intro-ssh]").fill(host)
            choice = page.get_by_role("group", name="Who can log in to Velm’s computer?")
            choice.get_by_role("button", name="Only me").click()
            sheet = page.locator(".peer-intro")

            def fits(state: str) -> None:
                seen = sheet.evaluate(_FITS)
                assert not seen["wide"] and not seen["past"], (state, seen)
                assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0, state
                _maybe_shot(page, f"intro-long-{state}-{engine}-{theme}-390")

            assert host in page.locator("[data-intro-ssh-help]").inner_text()
            fits("typed")
            page.locator("[data-intro-go]").click()
            page.wait_for_function("() => document.querySelector('[data-intro-go]')?.textContent === 'Connecting…'")
            fits("connecting")
            while not held:
                page.wait_for_timeout(50)
            held[0].fulfill(status=200, content_type="application/json",
                            body=json.dumps({"link": link, "remote_code": "", "ssh_alias": host, "code_check": "unreported"}))
            page.wait_for_selector("[data-intro-retry]", timeout=15_000)
            assert f"Could not read the code on {host}." in sheet.inner_text()
            fits("unread")
            page.locator("[data-intro-retry]").click()
            page.wait_for_selector(".peer-codes-pair", timeout=15_000)
            assert f"Code on {host}" in sheet.inner_text()
            fits("codes")
            assert not errors, errors
        finally:
            browser.close()


@pytest.mark.parametrize("engine,width,theme", [("chromium", 1100, "light"), ("webkit", 390, "dark")])
@pytest.mark.parametrize("write", ["connect", "revoke"])
def test_ssh_lost_write_reply_reopens_only_the_known_observation(direct_server_with_data, engine, width, theme, write):  # noqa: F811
    """A committed pending or revoked local record survives a lost reply; it proves only the local effect."""
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import expect, sync_playwright

    url = direct_server_with_data["url"]
    link_id, place_id = "lnk-lost-reply", "place-lost-reply"
    at = "2026-11-27T08:00:00+00:00"
    link = {"link_id": link_id, "place_id": place_id, "code": "418207", "code_check": "pending",
            "transport": "channel", "channel_role": "opener", "ssh_alias": "box-dev", "ssh_auto": True,
            "ssh_pending_step": ""}
    place = {"place_id": place_id, "connector": "ouroboros", "provider": "ouroboros", "label": "Velm",
             "account_id": "install-velm", "conversation_id": link_id, "state": "paused", "revision": 1,
             "peer": {"mine": True, "may_start": False}, "link": link}
    present = write == "revoke"
    writes: list[tuple] = []

    def _lose_reply(route):
        nonlocal present
        writes.append((route.request.method, route.request.post_data_json))
        if write == "connect":
            present = True
        else:
            link["revoked_at"] = at
        route.abort("connectionreset")

    def _remote_code(route):
        route.fulfill(json={"link_id": link_id, "ssh_alias": "box-dev", "code_check": "pending",
                            "remote_code": "418207" if write == "connect" else "999000"})

    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": width, "height": 780})
        page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)});")
        errors: list[str] = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.route("**/api/places", lambda route: route.fulfill(
                json={"connectors": [], "circles": [], "places": [place] if present else []},
            ) if route.request.method == "GET" else route.continue_())
            page.route(f"**/api/peer-links/{link_id}", lambda route: route.fulfill(json={"link": link}))
            page.route(f"**/api/peer-links/{link_id}/remote-code", _remote_code)
            door = "connect-ssh" if write == "connect" else f"{link_id}/revoke"
            page.route(f"**/api/peer-links/{door}", _lose_reply)

            page.goto(url + "/#circles")
            page.wait_for_selector("[data-own-block]", timeout=60_000)
            page.evaluate(f"document.documentElement.setAttribute('data-theme', {json.dumps(theme)});")
            row = page.locator(f'[data-own-row="{place_id}"]')
            sheet = page.locator(".peer-intro")
            if write == "connect":
                page.locator('[data-own-block] [data-own-act="introduce"]').click()
                sheet.locator("[data-intro-name]").fill("Velm")
                sheet.locator("[data-intro-ssh]").fill("box-dev")
                sheet.get_by_role("button", name="Only me").click()
                sheet.locator("[data-intro-go]").click()
                expect(sheet).to_contain_text("Could not confirm whether the link was created", timeout=5_000)
                expect(sheet.locator("[data-intro-go]")).to_have_count(0)
                expect(sheet).to_contain_text("Check the code in Circles")
            else:
                row.locator("summary").click()
                row.locator('[data-own-act="check"]').click()
                expect(sheet).to_contain_text("The codes differ.")
                sheet.locator("[data-intro-differ]").click()
                page.get_by_role("dialog", name="The codes differ").get_by_role("button", name="Remove link").click()
                expect(sheet).to_contain_text("Link removed here", timeout=5_000)
                expect(sheet).to_contain_text("Check Circles on box-dev")
                expect(sheet).not_to_contain_text("but not on box-dev")
                assert writes == [("POST", {"revoke_remote": True, "expect_pending": True})]

            _maybe_shot(page, f"intro-lost-{write}-{engine}-{theme}-{width}")
            assert page.evaluate("document.documentElement.scrollWidth - window.innerWidth") <= 0
            sheet.locator("[data-intro-close]").click()
            if write == "connect":
                row.locator("summary").click()
                row.locator('[data-own-act="check"]').click()
                expect(sheet.locator(".peer-code")).to_have_count(2)
            assert len(writes) == 1 and writes[0][0] == "POST"
            assert not errors, errors
        finally:
            browser.close()


@pytest.mark.skipif(os.name == "nt", reason="SSH Unix-socket channel tests are POSIX-only")
def test_the_real_servers_pairing_route_carries_remote_may_start_end_to_end(
        fake_ssh_peer_env):  # noqa: F811
    """Connect, reopen the two-code check, and confirm both sides from real Circles (no HTTP stubs)."""
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import expect, sync_playwright

    here, there, fake_ssh, ssh_log = fake_ssh_peer_env
    url = here["url"]
    # The actual browser server uses this exact environment. Witness both real listening doors
    # and the owner read on each profile before issuing Connect.
    assert shutil.which("ssh", path=here["env"]["PATH"]) == str(fake_ssh)
    for server in (here, there):
        assert _peer_channel.door_socket_path(server["data_dir"]).is_socket()
        with urllib.request.urlopen(server["url"] + "/api/places", timeout=5) as response:
            assert response.status == 200 and json.load(response)["places"] == []
    with sync_playwright() as pw:
        browser, context = _new_browser_context(pw, viewport={"width": 1100, "height": 780})
        page = context.new_page()
        page.set_default_timeout(8_000)
        errors: list = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url + "/#circles")
            page.wait_for_selector("[data-own-block]", timeout=15_000)
            expect(page.locator("#onboarding-overlay")).to_have_count(0)
            page.locator('[data-own-block] [data-own-act="introduce"]').click()
            page.locator("[data-intro-name]").fill("Velm")
            page.locator("[data-intro-ssh]").fill(_E2E_SSH_ALIAS)
            # An asymmetric choice catches accidental use of the same direction for both ends.
            page.get_by_role("group", name="Who can log in to Velm\u2019s computer?").get_by_role(
                "button", name="Other people too").click()
            with page.expect_response(lambda r: r.request.method == "POST"
                                      and r.url.endswith("/api/peer-links/connect-ssh"), timeout=75_000) as sent:
                page.locator("[data-intro-go]").click()
            assert sent.value.status == 200, sent.value.text()
            request = sent.value.request.post_data_json
            assert request["ssh_alias"] == _E2E_SSH_ALIAS
            assert request["may_start"] is False and request["remote_may_start"] is True
            reply = sent.value.json()
            assert reply["link"]["remote_may_start"] is True
            link_id = reply["link"]["link_id"]
            print("PAIRING_CONNECT status=200", flush=True)

            read = page.request.get(f"{url}/api/peer-links/{link_id}", timeout=8_000)
            assert read.status == 200, read.text()
            served = read.json()["link"]
            assert served["ssh_auto"] is True and served["code_check"] == "pending", served
            assert served["remote_may_start"] is True, served
            assert not validate_ingress(served, contract_typed_dict("PeerLinkIntroView")), served

            sheet = page.locator(".peer-intro")
            codes = sheet.locator(".peer-code")
            expect(codes).to_have_count(2)
            page.keyboard.press("Escape")  # Normal dismissal of the code-comparison dialog.
            expect(sheet).to_have_count(0)
            row = page.locator(f'[data-own-row="{served["place_id"]}"]')
            if not row.evaluate("node => node.open"):
                row.locator("summary").click()
            with page.expect_response(lambda r: r.request.method == "POST"
                                      and r.url.endswith(f"/{link_id}/remote-code"), timeout=25_000) as remote_code:
                row.locator('[data-own-act="check"]').click()
            assert remote_code.value.status == 200, remote_code.value.text()
            remote = remote_code.value.json()
            assert remote["link_id"] == link_id and remote["code_check"] == "pending"
            code = served["code"]
            assert re.fullmatch(r"[0-9]{6}", code) and remote["remote_code"] == code
            expect(codes).to_have_count(2)
            assert [text.replace(" ", "").strip() for text in codes.all_inner_texts()] == [code, code]
            match = sheet.locator("[data-intro-match]")
            expect(match).to_be_enabled()
            print("PAIRING_CODES both_match=true fresh_remote_read=true", flush=True)
            _maybe_shot(page, "peer-intro-real-codes")

            # A second real tab reached Resume on the same pending link with different terms. It must reobserve that
            # link before offering anything, rather than acting on the pending snapshot it drew.
            stale = context.new_page()
            stale.set_default_timeout(8_000)
            stale.on("pageerror", lambda error: errors.append(str(error)))
            stale.goto(url + "/#circles")
            stale.wait_for_selector("[data-own-block]", timeout=15_000)
            stale.locator('[data-own-block] [data-own-act="introduce"]').click()
            stale.locator("[data-intro-name]").fill("Velm")
            stale.locator("[data-intro-ssh]").fill(_E2E_SSH_ALIAS)
            stale.get_by_role("group", name="Who can log in to Velm’s computer?").get_by_role(
                "button", name="Only me").click()
            with stale.expect_response(lambda r: r.request.method == "POST"
                                           and r.url.endswith("/api/peer-links/connect-ssh"), timeout=75_000) as refused:
                stale.locator("[data-intro-go]").click()
            assert refused.value.status == 409, refused.value.text()
            refusal = refused.value.json()
            assert refusal["refusal_code"] == "link_already_pending" and refusal["link_id"] == link_id, refusal
            resume = stale.locator(".peer-intro [data-intro-resume]")
            expect(resume).to_be_enabled()
            pending_read = stale.request.get(f"{url}/api/peer-links/{link_id}", timeout=8_000)
            pending = pending_read.json()["link"]
            assert pending["code_check"] == "pending" and pending["ssh_pending_step"] == "", pending

            with page.expect_response(lambda r: r.request.method == "POST"
                                      and r.url.endswith(f"/{link_id}/confirm"), timeout=55_000) as confirmed:
                match.click()
            assert confirmed.value.status == 200, confirmed.value.text()
            assert confirmed.value.request.post_data_json == {"confirm_remote": True}
            print("PAIRING_CONFIRM status=200 both_requested=true", flush=True)
            expect(sheet).to_have_count(0)
            expect(row).to_have_attribute("data-state", "active")
            _maybe_shot(page, "peer-intro-real-confirmed")

            observed: list[tuple[str, str]] = []
            stale.on("request", lambda r: observed.append((r.method, urlsplit(r.url).path)))
            resume.click()
            expect(stale.locator(".peer-intro")).to_have_count(0)
            assert ("GET", f"/api/peer-links/{link_id}") in observed, observed
            assert not any(method == "POST" and path.endswith(("/confirm", "/revoke"))
                           for method, path in observed), observed
            expect(stale.locator(f'[data-own-row="{served["place_id"]}"]')).to_have_attribute("data-state", "active")
            _maybe_shot(stale, "introduction-stale-resume")

            for server, may_start, role in ((here, False, "opener"), (there, True, "receiver")):
                response = page.request.get(server["url"] + "/api/places", timeout=8_000)
                assert response.status == 200, response.text()
                place, = [p for p in response.json()["places"] if p["conversation_id"] == link_id]
                assert place["state"] == "active" and place["peer"] == {"mine": True, "may_start": may_start}
                assert place["link"]["code_check"] == "confirmed" and place["link"]["channel_role"] == role
                assert place["link"]["remote_may_start"] is (not may_start)
                registry = _peer_link_store.read_registry(server["data_dir"])["links"][link_id]
                assert registry["code_confirmed_at"] and registry["remote_may_start"] is (not may_start)
                print(f"PAIRING_FACTS side={role} confirmed=true local_may_start={may_start} "
                      f"remote_may_start={registry['remote_may_start']}")

            ssh_calls = [json.loads(line) for line in ssh_log.read_text(encoding="utf-8").splitlines()]
            assert {"master", "mux_forward"} <= {call["kind"] for call in ssh_calls}
            commands = [call.get("cmd", "") for call in ssh_calls]
            assert all(any(f"link {verb}" in cmd for cmd in commands) for verb in ("invite", "show", "confirm"))
            assert not errors, errors
        except Exception:
            calls = [json.loads(line)["kind"] for line in ssh_log.read_text(encoding="utf-8").splitlines()]
            print(f"PAIRING_DIAGNOSTICS fake_ssh_calls={calls!r} pageerrors={errors!r}", flush=True)
            raise
        finally:
            browser.close()


def _switch(root, source):
    """Bind only the four state paths for one disposable opener's switch write; never initialize global state."""
    from supervisor import state

    previous = state.DRIVE_ROOT, state.STATE_PATH, state.STATE_LAST_GOOD_PATH, state.STATE_LOCK_PATH
    try:
        state.DRIVE_ROOT = root
        state.STATE_PATH = root / "state" / "state.json"
        state.STATE_LAST_GOOD_PATH = root / "state" / "state.last_good.json"
        state.STATE_LOCK_PATH = root / "locks" / "state.lock"
        state.update_state(lambda doc: doc.update(
            bg_consciousness_enabled=False, bg_consciousness_stop_source=source,
        ), confirm=("bg_consciousness_enabled", "bg_consciousness_stop_source"))
    finally:
        state.DRIVE_ROOT, state.STATE_PATH, state.STATE_LAST_GOOD_PATH, state.STATE_LOCK_PATH = previous


@pytest.mark.skipif(os.name == "nt", reason="SSH Unix-socket channel tests are POSIX-only")
def test_reconnect_paused_channel_not_opened_at_startup(fake_ssh_peer_env):  # noqa: F811
    """A paused confirmed opener offers Reconnect after its channel never started; Pause itself never changes."""
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import expect, sync_playwright

    here, _there, _fake, _log = fake_ssh_peer_env
    url = here["url"]
    with sync_playwright() as pw:
        browser, context = _new_browser_context(pw, viewport={"width": 1100, "height": 780})
        page = context.new_page()
        page.set_default_timeout(15_000)
        errors: list = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        try:
            page.goto(url + "/#circles")
            page.wait_for_selector("[data-own-block]")
            page.locator('[data-own-block] [data-own-act="introduce"]').click()
            page.locator("[data-intro-name]").fill("Velm")
            page.locator("[data-intro-ssh]").fill(_E2E_SSH_ALIAS)
            page.get_by_role("button", name="Other people too", exact=True).click()
            with page.expect_response(lambda r: r.request.method == "POST"
                                      and r.url.endswith("/api/peer-links/connect-ssh"), timeout=75_000) as sent:
                page.locator("[data-intro-go]").click()
            assert sent.value.status == 200, sent.value.text()
            link = sent.value.json()["link"]
            link_id, place_id = link["link_id"], link["place_id"]
            expect(page.locator(".peer-intro [data-intro-match]")).to_be_enabled()
            with page.expect_response(lambda r: r.request.method == "POST"
                                      and r.url.endswith(f"/{link_id}/confirm"), timeout=55_000) as confirmed:
                page.locator("[data-intro-match]").click()
            assert confirmed.value.status == 200, confirmed.value.text()
            expect(page.locator(".peer-intro")).to_have_count(0)
            paused_reply = page.request.post(f"{url}/api/places/{place_id}", data={"state": "paused"})
            assert paused_reply.status == 200, paused_reply.text()
            assert paused_reply.json()["place"]["state"] == "paused"

            restarted = here["restart"](place_id, lambda root: _switch(root, "unknown"))
            url = restarted["url"]
            _wait_supervisor_ready(url)
            page.goto(url + "/#circles")
            page.wait_for_selector("[data-own-block]")
            places_reply = page.request.get(url + "/api/places")
            assert places_reply.status == 200, places_reply.text()
            place, = places_reply.json()["places"]
            assert place["state"] == "paused" and place["link"]["code_check"] == "confirmed"
            channel = place["link"]["channel"]
            assert (channel["state"], channel["reason"]) == ("stopped", "switch_unreadable"), channel
            row = page.locator(f'[data-own-row="{place_id}"]')
            if not row.evaluate("node => node.open"):
                row.locator("summary.own-head").click()
            expect(row.get_by_text("Channel stopped", exact=True)).to_be_visible()
            reconnect = row.get_by_role("button", name="Reconnect", exact=True)
            expect(reconnect).to_be_enabled()
            _maybe_shot(page, "channel-paused-reconnect-offered")

            _switch(restarted["data_dir"], "owner")
            mutations: list[tuple[str, str]] = []
            page.on("request", lambda r: mutations.append((r.method, urlsplit(r.url).path)) if r.method != "GET" else None)
            with page.expect_response(lambda r: r.request.method == "POST"
                                      and r.url.endswith(f"/{link_id}/reconnect"), timeout=55_000) as retried:
                reconnect.click()
            assert retried.value.status == 200, retried.value.text()
            assert retried.value.json()["ok"] is True
            expect(row.get_by_text("Channel open", exact=True)).to_be_visible(timeout=25_000)
            expect(row).to_have_attribute("data-state", "paused")
            again_reply = page.request.get(url + "/api/places")
            assert again_reply.status == 200, again_reply.text()
            again, = again_reply.json()["places"]
            assert again["state"] == "paused" and again["revision"] == place["revision"]
            assert again["link"]["channel"]["state"] == "up"
            assert not any(path == "/api/places" or path.startswith("/api/places/")
                           for _method, path in mutations), mutations
            _maybe_shot(page, "channel-reconnect-place-paused")
            assert not errors, errors
        finally:
            browser.close()
