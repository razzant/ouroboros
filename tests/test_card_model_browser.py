"""A work's model on its card, the fallback in amber and a follower's arrow after Main changed, on the real page.

Owner, 10.11.2026: the model stands first in a work card's bottom line and is pressable; a work that went to a
fallback by itself is amber until that is resolved. 11.11.2026: the amber line names where the fallback came from
and gives three exits. 26.11.2026: no capsule writes Main the role, so the confirming sheet with its lists is gone;
Main changes in Settings › Models, and a running follower shows the arrow.

The real page, with ``/api/state``, the chat history, the catalog and the two writes answered by the test in the
published shapes (CLIENT_CONTRACT §5 and §9); the work rows are the server's own projection of the census rows,
with the published ``lead`` and the ``model`` control added. Both ends run together in
``test_chat_model_wire_browser.py``; this test walks the states one server run cannot hold at once, at the owner's
two pane widths and on a phone, in both themes, and asserts that nothing is wider than the screen and that the
transcript does not move when the fact's Model sheet opens (owner 12.11 «A»: the composer's sheet, with the work's own
acts above its field and the work's processing tier at its foot).
"""
from __future__ import annotations

import json
import os
import pathlib

import pytest

from tests._card_model_stand import ASTRA, GLM, KIMI, LAYOUTS, OPUS, Stand, _launch, _lead, _open, _route, _serve, _show
from tests._model_choice_browser import _FOCUS, QUEUED_SCOPE, WORK_SCOPE, _held_focus
from tests._standard_retry_browser import _walk as _walk_standard_retry
from tests.test_design_system_gate_browser import TG_STUB
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 - pytest fixture import

pytestmark = [pytest.mark.ui_browser]

NEXT_STEP, AT_START = "Switches at the next step; the running call finishes.", "Applies when it starts."


_CARDS = """() => {
    const text = (node) => (node ? node.innerText.replace(/\\s+/g, ' ').trim() : null);
    const probe = document.createElement('span');
    probe.style.color = 'var(--status-warn-fg)';
    document.body.append(probe);
    const warn = getComputedStyle(probe).color;
    probe.remove();
    const cards = {};
    for (const card of document.querySelectorAll('.chat-live-card[data-task-id]')) {
        const slot = card.querySelector('[data-live-model]');
        const part = card.querySelector('.card-model');
        const fact = part?.querySelector('.card-model-fact');
        const box = card.getBoundingClientRect();
        const summary = card.querySelector(':scope > .chat-live-summary-button');
        const actionBtn = card.querySelector(':scope > .chat-live-foot .chat-live-actions button');
        const factBox = fact?.getBoundingClientRect() || null;
        const actionBox = actionBtn?.getBoundingClientRect() || null;
        const summaryGap = factBox && summary ? Math.round((factBox.top - summary.getBoundingClientRect().bottom) * 10) / 10 : null;
        // An action below the fact: the rows' gap; one on the fact's own row: the gap beside it.
        const actionGap = factBox && actionBox ? Math.round((actionBox.top >= factBox.bottom - 0.5 ? actionBox.top - factBox.bottom
            : Math.max(actionBox.left - factBox.right, factBox.left - actionBox.right)) * 10) / 10 : null;
        cards[card.dataset.taskId] = {
            fact: fact?.textContent.replace(/\\s+/g, ' ').trim() || null,
            label: fact?.getAttribute('aria-label'), tag: fact?.tagName || null, basis: part?.dataset.basis || null,
            warnBtn: Boolean(fact?.classList.contains('btn-warn')),
            why: text(part?.querySelector('.card-model-why .card-model-words')), pending: text(part?.querySelector('.card-model-pending .card-model-words')),
            amber: Boolean(fact) && getComputedStyle(fact).color === warn,
            first: Boolean(part && slot) && !slot.hidden && slot.firstElementChild === part,
            meta: text(card.querySelector('[data-live-meta]')),
            summaryGap, actionGap,
            box: [box.left, box.top, box.width, box.height].map((value) => Math.round(value * 10) / 10),
            over: [...card.querySelectorAll('[data-live-model], [data-live-model] *, [data-live-meta], [data-live-meta] *')]
                .filter((node) => node.getClientRects().length && node.getBoundingClientRect().right > box.right + 0.5).map((node) => node.className),
        };
    }
    return { cards, wide: document.documentElement.scrollWidth - window.innerWidth,
        transcript: document.querySelector('#chat-messages').clientWidth };
}"""

# The fact's Model sheet (model_sheet.js) with the card's head (card_model.js) above its field.
_POPOVER = """() => {
    const text = (node) => (node ? node.innerText.replace(/\\s+/g, ' ').trim() : null);
    const popup = document.querySelector('.ui-popup.model-sheet');
    if (!popup || !popup.querySelector('.card-model-head')) return null;
    const box = popup.getBoundingClientRect();
    return {
        title: text(popup.querySelector('.card-model-pop-title')),
        acts: [...popup.querySelectorAll('.card-model-act')].map((node) => [node.dataset.act, text(node.querySelector('.card-model-act-label')), text(node.querySelector('.card-model-act-sub'))]),
        rows: [...popup.querySelectorAll('.chat-model-row')].map((node) => [node.dataset.row, node.getAttribute('aria-selected'), text(node)]),
        sections: [...popup.querySelectorAll('.chat-model-section')].map(text),
        scope: text(popup.querySelector('.model-tier-scope')),
        tiers: [...popup.querySelectorAll('.model-tier-seg')].filter((seg) => !seg.hidden).map((seg) => seg.dataset.tier),
        field: Boolean(popup.querySelector('input.chat-model-query')),
        inside: box.left >= 0 && box.top >= 0 && box.right <= window.innerWidth + 0.5 && box.bottom <= window.innerHeight + 0.5,
        expanded: document.querySelector('.card-model-fact[aria-expanded="true"]')?.closest('.chat-live-card')?.dataset.taskId || null,
    };
}"""
_GONE = "() => !document.querySelector('.ui-popup.model-sheet')"



def _fact(task: str) -> str:
    return f'.chat-live-card[data-task-id="{task}"] .card-model-fact'


def _quiet(page) -> None:
    """No toast left over the page: a picture shows the state it names."""
    page.mouse.move(1, 1)  # a toast under the pointer does not expire
    page.wait_for_function("() => !document.querySelector('.toast')", timeout=15_000)


def _said(page, words: str) -> None:
    """A toast says the words: the answer's own (the sheet's tier strip says what its tier applies to before a press)."""
    page.wait_for_function("(words) => [...document.querySelectorAll('.toast')].some((toast) => toast.innerText.includes(words))",
                           arg=words, timeout=10_000)


def _walk(page, url: str, shots: pathlib.Path, tag: str, transcript: int | None) -> None:
    stand = Stand()
    page.unroute_all()
    _serve(page, stand)
    _open(page, url, tag, transcript)

    def shoot(name: str) -> None:
        for theme in ("dark", "light"):
            page.evaluate(f"() => window.ouroTheme.set('{theme}')")
            page.wait_for_function(f"() => document.documentElement.dataset.theme === '{theme}'")
            page.wait_for_timeout(150)
            page.screenshot(path=str(shots / f"{tag}-{name}-{theme}.png"), animations="disabled")
        page.evaluate("() => window.ouroTheme.set('dark')")
        page.wait_for_function("() => document.documentElement.dataset.theme === 'dark'")
        page.wait_for_timeout(300)  # inks settle (a control's colour eases): what is read next is the dark theme's

    def held(seen: dict) -> None:
        assert seen["wide"] <= 0, (tag, seen["wide"])
        assert not any(card["over"] for card in seen["cards"].values()), (tag, {k: v["over"] for k, v in seen["cards"].items()})

    # 1. The cards: a follower, a model of the owner's choice, a queued work, a fallback in amber, a fact the server
    #    offers no control for, and a work that publishes no fact.
    seen = page.evaluate(_CARDS)
    cards = seen["cards"]
    held(seen)
    assert all(cards[task]["first"] for task in stand.leads), (tag, cards)
    assert (cards["t-follow"]["fact"], cards["t-follow"]["tag"], cards["t-follow"]["why"], cards["t-follow"]["basis"]) == \
        ("gpt-6-astra", "BUTTON", "", "main"), cards["t-follow"]
    assert (cards["t-own"]["fact"], cards["t-own"]["why"], cards["t-own"]["basis"]) == \
        ("kimi-k3-thinking-preview", "you chose it", "own"), cards["t-own"]
    assert cards["t-own"]["label"] == "kimi-k3-thinking-preview, moonshotai/kimi-k3-thinking-preview, OpenRouter, you chose it, this work's model", cards["t-own"]
    assert cards["t-queued"]["tag"] == "BUTTON" and cards["t-queued"]["fact"] == "gpt-6-astra", cards["t-queued"]
    fell = cards["t-fallback"]
    assert fell["fact"].startswith("fallback from Settings claude-opus-5.5 since 02:14"), fell
    assert (fell["why"], fell["basis"], fell["amber"], fell["warnBtn"]) == ("left Main (gpt-6-astra)", "fallback", True, True), fell
    assert not any(cards[task]["amber"] for task in ("t-follow", "t-own", "t-queued", "t-plain")), "only a fallback is amber"
    assert "$" not in fell["fact"] + fell["why"], "no money on the amber line"
    assert (cards["t-plain"]["tag"], cards["t-plain"]["fact"], cards["t-plain"]["why"]) == \
        ("SPAN", "glm-5.3", "Ouroboros switched to it"), "no offered control: plain text"
    assert cards["t-old"]["fact"] is None and "gpt-6-astra" in cards["t-old"]["meta"], "no fact: the line it has today"
    assert "gpt-6-astra" not in cards["t-plain"]["meta"], "the meta line no longer duplicates the live model"
    if page.evaluate("() => matchMedia('(pointer: coarse)').matches"):
        for task in ("t-follow", "t-own", "t-queued", "t-fallback"):
            assert cards[task]["summaryGap"] is not None and cards[task]["summaryGap"] >= 7.5, (tag, task, cards[task])
            if cards[task]["actionGap"] is not None:
                assert cards[task]["actionGap"] >= 15.5, (tag, task, cards[task])
    _show(page, "t-queued")
    shoot("1-cards")

    # 2. The sheet of a work on its own model: Main (the one way to follow it), the recent models, the field and the
    #    work's tier. Nothing in the transcript moves when it opens.
    _show(page, "t-own")
    before = page.evaluate(_CARDS)["cards"]
    page.click(_fact("t-own"))
    page.wait_for_selector(".ui-popup.model-sheet .card-model-head", timeout=10_000)
    page.wait_for_selector(".ui-popup.model-sheet .chat-model-row", timeout=10_000)
    page.wait_for_timeout(350)
    pop = page.evaluate(_POPOVER)
    assert pop["title"] == "Model for this work · you chose it" and pop["expanded"] == "t-own", pop
    assert pop["acts"] == [], "no separate action: the list's Main row is the way to follow Main"
    assert pop["rows"][0] == ["main", "false", "Main this work will follow Main"], pop
    assert [row[0] for row in pop["rows"][1:3]] == [f"route|{GLM}", f"route|{KIMI}"] and pop["sections"][0] == "Recent", pop
    assert pop["rows"][2][1] == "true", "the work's own model is the chosen row"
    assert pop["field"] and pop["inside"], pop
    assert pop["scope"] == f"Default · {WORK_SCOPE}", ("its tier applies from its next call", pop)
    # Safari's Tab reaches only fields unless "Press Tab to highlight each item" is on; Option+Tab reaches every control.
    keys = ("Alt+Tab", "Alt+Shift+Tab") if tag.startswith("webkit") else ("Tab", "Shift+Tab")
    stack, coarse = page.evaluate("() => [document.documentElement.dataset.layout === 'stack', document.documentElement.dataset.pointer === 'coarse']")
    if stack:
        # A running work's sheet in the stack layout is the modal bottom sheet: it holds the focus (under a finger on
        # itself, so no keyboard rises).
        trapped = _held_focus(page, *keys, finger=coarse)
        if tag.startswith("webkit"):
            page.focus(".ui-popup.model-sheet .chat-model-query")  # Safari's own Tab, from the field: fields only
            trapped["plain_tab"] = _held_focus(page, "Tab", "Shift+Tab", finger=False, every_stop=False)
        (shots / f"{tag}-sheet-focus.json").write_text(json.dumps(trapped, indent=1), encoding="utf-8")
    else:
        # On the desk it floats beside the transcript, not modal: the field has the focus, and leaving it for the page
        # closes it (checked on the fallback's sheet below, so this walk keeps its own sheet).
        assert page.evaluate(_FOCUS)["modal"] is None and page.evaluate(_FOCUS)["typing"], page.evaluate(_FOCUS)
    after = page.evaluate(_CARDS)
    assert {task: card["box"] for task, card in after["cards"].items()} == {task: card["box"] for task, card in before.items()}, \
        "the popover floats: no card moved or changed size"
    held(after)
    shoot("2-popover")
    page.click('.ui-popup.model-sheet .chat-model-row[data-row="main"] .chat-model-cell')
    _said(page, NEXT_STEP)
    page.wait_for_function(_GONE)
    assert stand.writes[-1] == ("task", "t-own", {"action": "follow"}), stand.writes
    page.wait_for_function(f"""() => document.querySelector('{_fact("t-own")}').closest('.card-model').querySelector('.card-model-pending .card-model-words').innerText.includes('gpt-6-astra')""")
    moved = page.evaluate(_CARDS)["cards"]["t-own"]
    assert (moved["pending"], moved["why"], moved["basis"]) == ("→ gpt-6-astra at the next step", "", "main"), moved

    # 3. A queued work is changed before it starts: a pick from the list is its own model.
    _quiet(page)
    _show(page, "t-queued")
    page.click(_fact("t-queued"))
    page.wait_for_selector(".ui-popup.model-sheet .chat-model-row", timeout=10_000)
    page.wait_for_timeout(350)
    pop = page.evaluate(_POPOVER)
    assert pop["acts"] == [] and pop["title"] == "Model for this work · follows Main", pop
    assert pop["scope"] == f"Default · {QUEUED_SCOPE}", ("a queued work's tier applies when it starts", pop)
    assert pop["rows"][0][1] == "true" and pop["inside"], pop
    shoot("3-queued")
    page.click(f'.ui-popup.model-sheet .chat-model-row[data-row="route|{GLM}"] .chat-model-cell')
    _said(page, AT_START)
    assert stand.writes[-1] == ("task", "t-queued", {"action": "set", "model": GLM, "use_local": False}), stand.writes
    page.wait_for_function(f"""() => document.querySelector('{_fact("t-queued")}').innerText.includes('glm-5.3')""")

    # 4. A fallback: where it came from and since when on the card, why and the three exits in its popover.
    _quiet(page)
    _show(page, "t-fallback")
    page.click(_fact("t-fallback"))
    page.wait_for_selector(".ui-popup.model-sheet .card-model-act", timeout=10_000)
    page.wait_for_timeout(350)
    pop = page.evaluate(_POPOVER)
    assert pop["title"] == "Waiting for quota · Left Main at 02:14", \
        ("the cause is the server's code, said in the wait card's words", pop)
    assert [act[:2] for act in pop["acts"]] == [["return", "Return to Main"], ["wait", "Wait for Main"], ["keep", "Keep on claude-opus-5.5"]], pop
    assert pop["inside"], pop
    held(page.evaluate(_CARDS))
    shoot("4-fallback")
    page.keyboard.press("Escape")
    page.wait_for_function(_GONE)
    # shoot() put the dark theme back: the fact's ink is read once that change's colour transition has ended.
    page.wait_for_function(f"""() => !document.querySelector('{_fact("t-fallback")}').getAnimations()
        .some((a) => a.playState === 'running')""")
    assert page.evaluate(_CARDS)["cards"]["t-fallback"]["amber"], "amber stays until the server's fact says otherwise"
    if not stack:
        # The floating sheet is not modal: Shift+Tab out of it to the page closes it, and the page keeps that focus.
        page.click(_fact("t-fallback"))
        page.wait_for_selector(".ui-popup.model-sheet .card-model-act", timeout=10_000)
        for _ in range(12):
            page.keyboard.press(keys[1])
            if not page.evaluate(_FOCUS)["open"]:
                break
        left = page.evaluate(_FOCUS)
        assert not left["open"] and not page.query_selector(".model-sheet-scrim"), ("focus leaving the floating sheet closes it", left)
        assert left["at"] != "BODY.", ("the focus stays where the keyboard took it", left)
        (shots / f"{tag}-sheet-focus.json").write_text(json.dumps({"floating_left": left}, indent=1), encoding="utf-8")

    # 5. Main the role changes (Settings › Models: no capsule writes it); the page's next read of the state says so.
    stand.main_changed(GLM)

    # 6. The arrow after a Main change: a follower's call in flight finishes on the model it has.
    page.wait_for_function(f"""() => document.querySelector('{_fact("t-follow")}').closest('.card-model').querySelector('.card-model-pending .card-model-words').innerText.includes('glm-5.3')""",
                           timeout=15_000)
    seen = page.evaluate(_CARDS)
    held(seen)
    assert (seen["cards"]["t-follow"]["fact"], seen["cards"]["t-follow"]["pending"]) == ("gpt-6-astra", "→ glm-5.3 at the next step"), seen["cards"]["t-follow"]
    _quiet(page)
    _show(page, "t-follow")
    shoot("7-pending")


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_works_model_on_its_card_the_fallback_and_a_changed_main(direct_server_with_data, engine, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    shots = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path)))
    shots.mkdir(parents=True, exist_ok=True)
    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        for tag, transcript, phone in LAYOUTS:
            context = ({"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True} if phone
                       else {"viewport": {"width": 1000 if transcript > 400 else 360, "height": 900}})
            browser, page = _launch(pw, engine, **context)
            try:
                _walk(page, url, shots, f"{engine}-{tag}", transcript)
            finally:
                browser.close()


VPS = "claudexor@vps::codex=gpt-6-astra"  # a route on a server engine (`remote:vps:codex`)
# A valid long server name that cannot stand whole on the 282-px card.
REMOTE_BOX = "claudexor@provider-auto-build-box-000001::codex=gpt-6-astra"
_DIALOG = """() => {
    const dialog = document.querySelector('.confirm-dialog');
    return dialog && {sends: [...dialog.querySelectorAll('.recipient-send-name')].map((node) => node.textContent),
        ok: dialog.querySelector('[data-confirm-ok]')?.textContent.trim(), cancel: Boolean(dialog.querySelector('[data-confirm-cancel]')),
        inside: (() => { const box = dialog.getBoundingClientRect(); return box.left >= 0 && box.right <= innerWidth + 0.5; })()};
}"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_the_route_a_work_is_on_on_a_server_engine_asks_its_own_confirmation_on_its_card(
        direct_server_with_data, engine, tmp_path):  # noqa: F811
    """A work in a room runs on the room's model on a server engine without the room's answer (a new room copies the
    model, never the consent), and its wait names this card. The route it is on, pressed again in the card's sheet, is
    one `set`: the server's 409 preview opens the shared dialog for this work alone, Cancel sends nothing more and
    changes nothing, and Confirm sends the same act once with the answer, after which the route is the work's own
    choice (CLIENT_CONTRACT §5, DESIGN "A work's model on its card"). Synthetic: the stand answers in the published
    shapes; nothing is confirmed on any engine."""
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    shots = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path)))
    shots.mkdir(parents=True, exist_ok=True)
    fingerprint, tag = "f" * 32, f"{engine}-desk581"
    preview = {"needed": True, "fingerprint": fingerprint, "recipients": [{
        "engine": "vps", "label": "vps", "ssh_host": "worker@vps.invalid", "engine_home": "~/.claudexor", "source": "codex",
        "store": "store-vps-000001", "sends": [{"scope": "work", "role": "lead", "model": VPS,
                                                 "carries": "This work's conversation"}]}]}
    stand = Stand()
    stand.leads["t-own"] = _lead(VPS, "room", copied=True)
    stand.recents = [_route(VPS), _route(GLM)]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1000, "height": 900})
        try:
            _serve(page, stand)

            def task(route):  # registered last, so it answers this test's acts (Playwright's newest route wins)
                body = json.loads(route.request.post_data or "{}")
                act = {key: value for key, value in body.items() if key != "request_id"}
                if act.get("recipient_confirmation", {}).get("preview"):
                    # Reading media status opens no dialogue, makes no work grant and isn't the model act below.
                    return route.fulfill(status=409, json={"reason_code": "remote_recipient_preview", "recipients": {
                        **preview, "recipients": [{**preview["recipients"][0],
                                                    "sends": [{**preview["recipients"][0]["sends"][0], "media": True}]}]}})
                stand.writes.append(("task", route.request.url.rstrip("/").split("/")[-2], act))
                if "recipient_confirmation" not in act:
                    return route.fulfill(status=409, json={"ok": False, "reason_code": "remote_recipient_unconfirmed",
                                                           "error": "Not confirmed for this work. Nothing changed.",
                                                           "recipients": preview})
                stand.leads["t-own"] = _lead(VPS, "owner")  # the same route: no pending arrow, now its own choice
                route.fulfill(json={"ok": True, "task_id": "t-own", "applied": "next_step", "lead": stand.leads["t-own"]})

            page.route("**/api/tasks/*/model", task)
            _open(page, direct_server_with_data["url"], tag, 581)

            def on_room_initial() -> dict:
                # The room's initial model is the routine basis: the face says none, the fact's name keeps it
                # (DESIGN principle 7).
                own = page.evaluate(_CARDS)["cards"]["t-own"]
                assert own["why"] == "" and "this room's initial model" in (own["label"] or ""), own
                return own

            on_room_initial()
            row = f'.ui-popup.model-sheet .chat-model-row[data-row="route|{VPS}"] .chat-model-cell'

            def choose_again() -> dict:
                if not page.query_selector(".ui-popup.model-sheet .card-model-head"):
                    _show(page, "t-own")
                    page.click(_fact("t-own"))
                    page.wait_for_selector(".ui-popup.model-sheet .card-model-head")
                page.wait_for_selector(row, timeout=10_000)
                page.click(row)
                page.wait_for_selector(".confirm-dialog [data-confirm-ok]")
                return page.evaluate(_DIALOG)

            seen = choose_again()
            assert seen == {"sends": ["This work · This work"], "ok": "Confirm and switch", "cancel": True, "inside": True}, seen
            for theme in ("dark", "light"):
                page.evaluate("(theme) => window.ouroTheme.set(theme)", theme)
                page.wait_for_function("(theme) => document.documentElement.dataset.theme === theme", arg=theme)
                page.wait_for_timeout(180)
                page.screenshot(path=str(shots / f"20-card-remote-confirm-{tag}-{theme}.png"), animations="disabled")
            page.click(".confirm-dialog [data-confirm-cancel]")
            page.wait_for_function("() => !document.querySelector('.confirm-dialog')")
            assert [act for kind, _task, act in stand.writes if kind == "task"] == [
                {"action": "set", "model": VPS, "use_local": False}], stand.writes
            # The dialog took the focus, so the floating sheet closed as for any press outside it; nothing changed.
            on_room_initial()
            choose_again()
            page.click(".confirm-dialog [data-confirm-ok]")
            _said(page, NEXT_STEP)
            page.wait_for_function(_GONE)
            set_ = {"action": "set", "model": VPS, "use_local": False}
            assert [act for kind, _task, act in stand.writes if kind == "task"] == [
                set_, set_, {**set_, "recipient_confirmation": {"fingerprint": fingerprint}}], stand.writes
            page.wait_for_function(f"""() => document.querySelector('{_fact("t-own")}').closest('.card-model')
                .querySelector('.card-model-why .card-model-words')?.innerText.includes('you chose it')""", timeout=10_000)
            assert page.evaluate("() => document.documentElement.scrollWidth <= innerWidth"), tag
            # Remote Keep on a fallback opens the same confirmation dialog unobstructed in both Chromium and WebKit.
            stand.leads["t-fallback"] = _lead(VPS, "fallback", role="fallback:0", primary=_lead(ASTRA, "main"),
                                              since=stand.leads["t-fallback"]["since"], cause="subscription_window_exhausted")
            page.evaluate("""() => {
                // Force immediate state repaint on the next poll tick; wait below observes VPS on t-fallback.
                window.dispatchEvent(new Event('focus'));
            }""")
            page.wait_for_function(f"""() => document.querySelector('{_fact("t-fallback")}')?.innerText?.includes('vps')""", timeout=10_000)
            _show(page, "t-fallback")
            page.click(_fact("t-fallback"))
            page.wait_for_selector('.ui-popup.model-sheet .card-model-act[data-act="keep"]')
            page.click('.ui-popup.model-sheet .card-model-act[data-act="keep"]')
            page.wait_for_selector(".confirm-dialog [data-confirm-ok]")
            page.wait_for_function(_GONE)
            keep_dlg = page.evaluate("""() => {
                const ok = document.querySelector('.confirm-dialog [data-confirm-ok]');
                const cancel = document.querySelector('.confirm-dialog [data-confirm-cancel]');
                const hit = (el) => {
                    const r = el.getBoundingClientRect();
                    const top = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
                    return Boolean(top && (top === el || el.contains(top)));
                };
                return { ok: ok?.innerText?.trim(), okTop: hit(ok), cancelTop: hit(cancel) };
            }""")
            assert keep_dlg == {"ok": "Confirm and keep", "okTop": True, "cancelTop": True}, (engine, keep_dlg)
            page.click(".confirm-dialog [data-confirm-cancel]")
            page.wait_for_function("() => !document.querySelector('.confirm-dialog')")
        finally:
            browser.close()


_CITATION = """() => {
    const popup = document.querySelector('.ui-popup.model-sheet');
    const quote = popup?.querySelector('.card-model-cited');
    const line = popup?.querySelector('.card-model-pop-line');
    const toggle = popup?.querySelector('.chat-clamp-toggle');
    return {text: quote?.textContent, authored: quote?.hasAttribute('data-i18n-authored'),
        words: popup?.querySelector('.card-model-pop-words')?.textContent,
        note: popup?.querySelector('.card-model-cited-note')?.textContent || '',
        before: quote?.previousSibling?.textContent, after: quote?.nextSibling?.textContent,
        expanded: line?.dataset.expanded === '1', cut: line?.scrollHeight > line?.clientHeight + 1,
        toggle: toggle?.textContent, toggleHidden: toggle?.hidden,
        queryFocused: document.activeElement === popup?.querySelector('.chat-model-query'),
        lineInside: line && line.getBoundingClientRect().bottom <= popup.getBoundingClientRect().bottom + 0.5};
}"""


def _citation_walk(page, url: str, shots: pathlib.Path, tag: str, transcript: int | None, phone: bool, telegram: bool) -> None:
    """Owner, 11.11.2026: the model and the exact cited words are visible on the card, also away from its primary."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

    by_words = 'Ouroboros chose it, citing your words'
    by_option = 'Ouroboros chose it, citing the option you selected'
    words = 'Compare BOTH drafts.\n  Keep my case & <tags> 🙂'
    excerpt = ('Use gpt-6-astra for THIS work; keep these exact words and their spacing 🙂.\n  ' * 30)[:1024]
    # This walk pins the browser to UTC; keep both the fixture instant and the clock in that zone.
    page.clock.set_fixed_time('2026-01-08T12:00:00Z')
    stand = Stand()
    stand.leads['t-own'] = _lead(ASTRA, 'owner_words', cited={'text': words, 'clipped': False})
    stand.leads['t-fallback']['primary'] = stand.leads['t-own']
    stand.leads['t-fallback']['since'] = '2026-01-08T02:14:00Z'
    stand.leads['t-fallback']['retry_target'] = _route(GLM)
    stand.leads['t-queued'] = _lead(ASTRA, 'owner_words', cited={'text': excerpt, 'clipped': True})
    stand.leads['t-follow'] = _lead(OPUS, 'owner', primary=_lead(ASTRA, 'main'),
                                   cause='wait_card', since=stand.leads['t-fallback']['since'])
    _serve(page, stand)
    if telegram:
        # The existing local host fixture, with no external SDK, account or sign-in request.
        page.add_init_script(TG_STUB)
    _open(page, url, tag, transcript)
    if telegram:
        page.wait_for_function("() => document.documentElement.dataset.telegramFullscreen === 'expanded'")

    def press(selector: str) -> None:
        if phone:
            page.tap(selector)
        else:
            page.click(selector)

    def open_fact(task: str) -> None:
        _show(page, task)
        press(_fact(task))
        page.wait_for_selector('.ui-popup.model-sheet .card-model-head')
        assert page.evaluate(_POPOVER)['inside'], tag
        if phone:
            assert not page.evaluate(_CITATION)['queryFocused'], (tag, 'opening by tap raises no keyboard')

    def shoot(number: str, name: str) -> None:
        for theme in ('dark', 'light'):
            page.evaluate('(theme) => window.ouroTheme.set(theme)', theme)
            page.wait_for_function('(theme) => document.documentElement.dataset.theme === theme', arg=theme)
            page.wait_for_timeout(180)
            assert page.evaluate(_POPOVER)['inside'], (tag, theme)
            assert page.evaluate('() => document.documentElement.scrollWidth <= innerWidth'), (tag, theme)
            page.screenshot(path=str(shots / f'{number}-{name}-{tag}-{theme}.png'), animations='disabled')

    def quoted(expected: str, clipped: bool, basis: str = by_words) -> dict:
        seen = page.evaluate(_CITATION)
        assert seen['text'] == expected and seen['authored'], (tag, seen)
        assert (seen['before'], seen['after']) == (' “', '”'), (tag, seen)
        assert seen['words'].endswith(basis), (tag, seen)
        assert seen['note'] == ('Excerpt; the original quotation is longer.' if clipped else ''), (tag, seen)
        assert seen['lineInside'], (tag, seen)
        return seen

    card = page.evaluate(_CARDS)['cards']['t-own']
    assert card['why'] == 'Ouroboros chose it' and by_words in card['label'] and not card['over'], (tag, card)
    open_fact('t-own')
    quoted(words, False)
    shoot('14', 'card-cited-primary')
    page.keyboard.press('Escape')
    open_fact('t-fallback')
    seen = quoted(words, False)
    assert seen['words'] == f'Waiting for quota · Left gpt-6-astra at 02:14 · {by_words}', (tag, seen)
    assert [act[:2] for act in page.evaluate(_POPOVER)['acts']] == [
        ['return', 'Return to glm-5.3'], ['wait', 'Wait for glm-5.3'], ['keep', 'Keep on claude-opus-5.5']]
    shoot('15', 'card-cited-fallback')
    page.keyboard.press('Escape')
    open_fact('t-queued')
    # The clamp's toggle follows the head's layout once the sheet holds it (a resize observation, then a frame).
    try:
        page.wait_for_function("""() => { const sheet = document.querySelector('.ui-popup.model-sheet');
            const line = sheet?.querySelector('.card-model-pop-line'), toggle = sheet?.querySelector('.chat-clamp-toggle');
            return Boolean(line && toggle) && (line.scrollHeight <= line.clientHeight + 1 || !toggle.hidden); }""", timeout=5_000)
    except PlaywrightTimeoutError:
        pass  # the assertion below says what stands
    seen = quoted(excerpt, True)
    assert seen['cut'] and not seen['toggleHidden'] and seen['toggle'] == 'Show all', (tag, seen)
    shoot('16', 'card-cited-excerpt')
    press('.ui-popup.model-sheet .chat-clamp-toggle')
    seen = quoted(excerpt, True)
    assert seen['expanded'] and seen['toggle'] == 'Show less' and not seen['toggleHidden'], (tag, seen)
    assert seen['cut'], (tag, 'the expanded quotation owns a bounded scroller', seen)
    page.locator('.card-model-pop-line').evaluate('(line) => { line.scrollTop = line.scrollHeight; }')
    assert page.locator('.card-model-pop-line').evaluate('(line) => line.scrollTop > 0'), tag
    shoot('17', 'card-cited-expanded')
    press('.ui-popup.model-sheet .chat-clamp-toggle')
    seen = quoted(excerpt, True)
    assert not seen['expanded'] and seen['toggle'] == 'Show all', (tag, seen)
    assert page.locator('.card-model-pop-line').evaluate('(line) => line.scrollTop == 0'), (tag, 'Show less restores the beginning')
    page.keyboard.press('Escape')
    open_fact('t-follow')
    page.wait_for_timeout(180)
    moved = page.evaluate(_CARDS)['cards']['t-follow']
    assert not moved['amber'] and moved['basis'] == 'own', (tag, moved)
    assert moved['why'] == 'your temporary choice · left Main (gpt-6-astra)' and moved['pending'] == '', (tag, moved)
    popover = page.evaluate(_POPOVER)
    assert popover['acts'] == [] and popover['rows'][0][0] == 'main', (tag, popover)
    shoot('18', 'card-wait-owner')
    page.keyboard.press('Escape')
    # The same route chosen for the work: the wait card's move was temporary, so the scope changes (the page rereads).
    stand.leads['t-follow'] = {**stand.leads['t-follow'], 'pending': _lead(OPUS, 'owner')}
    _open(page, url, tag, transcript)
    _show(page, 't-follow')
    kept = page.evaluate(_CARDS)['cards']['t-follow']
    assert kept['pending'] == 'Next step: your choice for this work' and not kept['over'], (tag, kept)
    open_fact('t-follow')
    assert page.evaluate(_POPOVER)['title'] == (
        'Model for this work · your temporary choice · left Main (gpt-6-astra) · Next step: your choice for this work'), tag
    shoot('18b', 'card-wait-owner-kept')
    page.keyboard.press('Escape')
    # The cite may already name an accepted primary before the current call has ever used it (CLIENT_CONTRACT §5).
    next_words = 'Use glm-5.3 next; keep THIS wording 🙂'
    next_cited = {'text': next_words, 'clipped': False}
    stand.leads['t-own'] = _lead(ASTRA, 'main', pending=_lead(GLM, 'owner_words', cited=next_cited),
                                 primary=_lead(GLM, 'owner_words', cited=next_cited))
    option = 'Group by topic'
    stand.leads['t-queued'] = _lead(ASTRA, 'owner_press', cited={'text': option, 'clipped': False})
    stand.leads['t-follow'] = _lead(ASTRA, 'main', primary=stand.leads['t-queued'],
                                    pending=_lead(ASTRA, 'owner_press', cited={'text': option, 'clipped': False}))
    _open(page, url, tag, transcript)
    open_fact('t-own')
    seen = quoted(next_words, False)
    assert seen['words'] == f'Model for this work · follows Main · → glm-5.3 at the next step · {by_words}', (tag, seen)
    moving = page.evaluate(_CARDS)['cards']['t-own']
    assert moving['why'] == '' and moving['pending'] == '→ glm-5.3 at the next step', (tag, moving)
    shoot('19', 'card-cited-pending')
    page.keyboard.press('Escape')
    card = page.evaluate(_CARDS)['cards']['t-queued']
    assert card['why'] == 'Ouroboros chose it' and by_option in card['label'] and not card['over'], (tag, card)
    open_fact('t-queued')
    quoted(option, False, by_option)
    shoot('20', 'card-cited-option')
    page.keyboard.press('Escape')
    _show(page, 't-follow')
    moving = page.evaluate(_CARDS)['cards']['t-follow']
    assert moving['fact'] == 'gpt-6-astra' and not moving['over'], (tag, moving)
    assert moving['pending'] == "Next step: Ouroboros's choice" and not moving['why'], (tag, moving)
    page.screenshot(path=str(shots / f'21-card-same-model-face-{tag}.png'), animations='disabled')
    open_fact('t-follow')
    assert quoted(option, False, by_option)['words'] == f"Model for this work · follows Main · Next step: {by_option}"
    shoot('21', 'card-same-model-new-choice')
    page.keyboard.press('Escape')
    # A departed model chosen again: the old and the new quotation each stand after their own choice.
    again = 'Use gpt-6-astra again; THIS newer wording 🙂'
    stand.leads['t-fallback'] = {**stand.leads['t-fallback'],
                                 'pending': _lead(ASTRA, 'owner_words', cited={'text': again, 'clipped': False})}
    _open(page, url, tag, transcript)
    open_fact('t-fallback')
    assert page.locator('.ui-popup.model-sheet .card-model-cited').all_text_contents() == [words, again], tag
    shoot('22', 'card-two-quotes')
    page.keyboard.press('Escape')
    assert stand.writes == [], 'reading, expanding and closing a quotation never changes a model'


@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_exact_model_citations_on_panes_phone_and_telegram_host(direct_server_with_data, engine, tmp_path):  # noqa: F811
    pytest.importorskip('playwright.sync_api', reason='Playwright is not installed')
    from playwright.sync_api import sync_playwright

    shots = pathlib.Path(os.environ.get('OUROBOROS_UI_EVIDENCE_DIR', str(tmp_path)))
    shots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        for tag, transcript, phone in [*LAYOUTS, ('telegram390', None, True)]:
            context = ({'viewport': {'width': 390, 'height': 844}, 'is_mobile': True, 'has_touch': True} if phone
                       else {'viewport': {'width': 1000 if transcript > 400 else 360, 'height': 900}})
            browser, page = _launch(pw, engine, timezone_id='UTC', **context)
            try:
                _citation_walk(page, direct_server_with_data['url'], shots, f'{engine}-{tag}', transcript, phone, tag == 'telegram390')
            finally:
                browser.close()


@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_card_model_error_color_tier_remote_details_and_fallback_height(direct_server_with_data, engine, tmp_path):  # noqa: F811
    """Verify error emphasis, a compact tier word with no receipt beside it, receipts in Details,
    remote computer glyph, the pressable label standing on the plain fact's column (≤1 CSS px, its border),
    expanded Details Agent model row, 28px 1-line fallback height, long fallback ID wrap,
    and hidden model row on finished history cards — capturing screenshots across light and dark themes."""
    pytest.importorskip('playwright.sync_api', reason='Playwright is not installed')
    from playwright.sync_api import sync_playwright

    shots = pathlib.Path(os.environ.get('OUROBOROS_UI_EVIDENCE_DIR', str(tmp_path)))
    shots.mkdir(parents=True, exist_ok=True)
    stand = Stand()
    stand.leads['t-follow'] = _lead(VPS, 'room')
    for row in stand.history:
        if row['task_id'] == 't-own':
            row.update(tool_calls=15, tool_errors=1, duration_sec=183,
                       cost_projection={'kind': 'tracked', 'usd': 4.3, 'label': 'Tracked: $4.30'})
    stand.history.extend([
        {'task_id': 't-done', 'chat_id': 1, 'role': 'assistant', 'is_progress': True, 'narration': True,
         'content': 'Finished work', 'text': 'Finished work', 'suggested_name': 'Completed check',
         'model': 'gpt-6-astra', 'tool_calls': 4, 'duration_sec': 92, 'ts': '2026-11-11T01:55:00Z'},
        {'task_id': 't-done', 'chat_id': 1, 'role': 'system', 'system_type': 'task_summary', 'text': '',
         'status': 'completed', 'task_terminal_status': 'completed', 'tool_calls': 4, 'duration_sec': 92,
         'outcome_axes': {'lifecycle': {'status': 'completed'}, 'execution': {'status': 'ok'}},
         'ts': '2026-11-11T01:56:00Z'},
    ])
    orig_state = stand.state

    def enriched_state(real: dict) -> dict:
        body = orig_state(real)
        for work in body['works']:
            tid = work['episode']['task_id']
            if tid == 't-own':
                work['processing'] = {
                    'choice': 'economy', 'source': 'owner', 'resolved': 'economy',
                    'last': {'requested': 'economy', 'submitted': 'economy', 'observed': 'standard'},
                }
        return body

    stand.state = enriched_state
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={'width': 1000, 'height': 900})
        try:
            _serve(page, stand)
            _open(page, direct_server_with_data['url'], f'{engine}-rich581', 581)
            _show(page, 't-own')
            for theme in ('light', 'dark'):
                page.evaluate('(t) => window.ouroTheme.set(t)', theme)
                page.wait_for_function('(t) => document.documentElement.dataset.theme === t', arg=theme)
                page.wait_for_timeout(180)
                metrics = page.evaluate("""() => {
                    const card = (id) => document.querySelector(`.chat-live-card[data-task-id="${id}"]`);
                    const own = card('t-own');
                    const err = own?.querySelector('.chat-live-meta-text.chat-live-meta-error');
                    const sep = err?.querySelector('.chat-live-meta-sep');
                    const ownBtn = own?.querySelector('button.card-model-fact');
                    const ownModel = ownBtn?.querySelector('.card-model-id');
                    const fbBtn = card('t-fallback')?.querySelector('button.card-model-fact');
                    const rem = card('t-follow')?.querySelector('.card-model-computer');
                    const doneModel = card('t-done')?.querySelector('[data-live-model]');
                    const plainMark = card('t-plain')?.querySelector('span.card-model-fact > .card-model-mark');
                    const ownMark = ownBtn?.querySelector('.card-model-mark');
                    const probe = document.createElement('span');
                    probe.style.color = 'var(--status-error-fg)';
                    own.appendChild(probe);
                    const errToken = getComputedStyle(probe).color;
                    probe.style.color = 'var(--text-secondary)';
                    const secToken = getComputedStyle(probe).color;
                    probe.remove();
                    return {
                        errText: err?.innerText?.trim() || '',
                        errColor: err ? getComputedStyle(err).color : '',
                        sepColor: sep ? getComputedStyle(sep).color : '',
                        errToken, secToken,
                        pillTier: own?.querySelector('.card-model-pill-tier')?.innerText?.trim() || '',
                        outsideTier: own?.querySelector('.card-model-tier')?.innerText?.trim() || '',
                        ownModelFits: Boolean(ownModel) && ownModel.scrollWidth <= ownModel.clientWidth + 1,
                        ownBtnH: ownBtn ? Math.round(ownBtn.getBoundingClientRect().height * 10) / 10 : 0,
                        fbBtnH: fbBtn ? Math.round(fbBtn.getBoundingClientRect().height * 10) / 10 : 0,
                        remoteHidden: rem ? rem.hidden : true,
                        remoteHasMark: Boolean(rem?.querySelector('.computer-mark')),
                        columnGap: (ownMark && plainMark)
                            ? Math.round((ownMark.getBoundingClientRect().left - plainMark.getBoundingClientRect().left) * 10) / 10
                            : null,
                        doneHidden: doneModel ? doneModel.hidden : null,
                        overflow: document.documentElement.scrollWidth > innerWidth,
                    };
                }""")
                assert metrics['errColor'] == metrics['errToken'] and metrics['errColor'] != metrics['secToken'], (theme, metrics)
                assert metrics['sepColor'] == metrics['secToken'], (theme, metrics)
                # The face names the chosen tier and nothing of the call that was served otherwise: the whole receipt
                # is Details' (below) and the sheet's.
                assert 'Flex' in metrics['pillTier'] and metrics['outsideTier'] == '', (theme, metrics)
                assert metrics['ownModelFits'], (theme, metrics)
                assert metrics['fbBtnH'] >= 27.5 and metrics['ownBtnH'] >= 27.5, (theme, metrics)
                assert metrics['remoteHidden'] is False and metrics['remoteHasMark'] is True, (theme, metrics)
                # The control's label stands on the plain fact's column: only its own 1px border may sit before the
                # mark. A start inset on the box (the misplaced glyph the review measured at ~8px) fails this.
                assert metrics['columnGap'] is not None and 0 <= metrics['columnGap'] <= 1, (theme, metrics)
                assert metrics['doneHidden'] is True and metrics['overflow'] is False, (theme, metrics)
                page.screenshot(path=str(shots / f'21-rich-states-{engine}-desk581-{theme}.png'), animations='disabled')
            # Expand Details on t-own to verify enriched Agent model provenance row visually & programmatically.
            page.evaluate('(t) => window.ouroTheme.set(t)', 'light')
            page.wait_for_function('(t) => document.documentElement.dataset.theme === t', arg='light')
            _show(page, 't-own')
            page.locator('.chat-live-card[data-task-id="t-own"] > .chat-live-summary-button [data-live-disclosure]').click()
            page.wait_for_selector('.chat-live-card[data-task-id="t-own"][data-expanded="1"] .chat-live-facts')
            facts = page.evaluate("""() => {
                const rows = [...document.querySelectorAll('.chat-live-card[data-task-id="t-own"] .chat-live-fact')]
                    .map((r) => r.innerText.replace(/\\s+/g, ' ').trim());
                return { agent: rows.find((t) => t.startsWith('Agent model')) || '', processing: rows.find((t) => t.startsWith('Processing')) || '' };
            }""")
            agent_fact = facts['agent']
            assert 'OpenRouter' in agent_fact and KIMI in agent_fact and 'you chose it' in agent_fact, agent_fact
            assert 'Flex · last call: asked Flex · sent Flex · served Standard' in facts['processing'], facts
            page.screenshot(path=str(shots / f'22-details-provenance-{engine}-desk581-light.png'), animations='disabled')
        finally:
            browser.close()
        # Narrow 282px check with long Local fallback filename: must wrap inside capsule without horizontal overflow.
        stand.leads['t-fallback'] = {'model': 'Llama-3.3-70B-Instruct-Q4_K_M.gguf', 'use_local': True,
                                     'basis': 'fallback', 'role': 'fallback:0', 'primary': _lead(ASTRA, 'main'),
                                     'since': stand.leads['t-fallback']['since'], 'cause': 'quota_exhausted'}
        browser, page = _launch(pw, engine, viewport={'width': 360, 'height': 900})
        try:
            _serve(page, stand)
            _open(page, direct_server_with_data['url'], f'{engine}-longfb282', 282)
            _show(page, 't-fallback')
            wrap = page.evaluate("""() => {
                const id = document.querySelector('.chat-live-card[data-task-id="t-fallback"] .card-model-id');
                const fact = id?.closest('.card-model-fact');
                const caret = fact?.querySelector('.card-model-caret');
                return {
                    whiteSpace: id ? getComputedStyle(id).whiteSpace : '',
                    scrollW: id ? id.scrollWidth : 0,
                    clientW: id ? id.clientWidth : 0,
                    text: id?.innerText?.trim() || '',
                    caretInside: !!caret && caret.getBoundingClientRect().right <= fact.getBoundingClientRect().right + 0.5,
                    overflow: document.documentElement.scrollWidth > innerWidth,
                };
            }""")
            assert wrap['whiteSpace'] == 'normal' and wrap['scrollW'] <= wrap['clientW'] + 1, wrap
            assert 'Local · Llama-3.3-70B-Instruct-Q4_K_M.gguf' in wrap['text'] and wrap['caretInside'] and not wrap['overflow'], wrap
            for theme in ('light', 'dark'):
                page.evaluate('(t) => window.ouroTheme.set(t)', theme)
                page.wait_for_function('(t) => document.documentElement.dataset.theme === t', arg=theme)
                page.wait_for_timeout(120)
                page.screenshot(path=str(shots / f'23-long-local-fallback-{engine}-desk282-{theme}.png'), animations='disabled')
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_receipt_arriving_with_the_sheet_open_moves_nothing_and_a_long_ordinary_name_yields(
        direct_server_with_data, engine, tmp_path):  # noqa: F811
    """The regressions the reviews measured on the real page, without new frames.

    One: a work's first receipt may arrive with its Model sheet open on Standard too — the sheet's held line keeps
    every choice and the tier strip where they were (the defect was the rows and the modes shifting 20.2 px).
    Two: a long ordinary name yields on a narrow card after the source lead, keeping the mark, the tier pill and
    the caret, with the whole name still in the fact's accessible name.
    Three: a short remote model beside a server engine's long saved name — the device text yields into its own
    ellipsis while the short model itself stays whole (a proportional flex back would clip the model instead).
    """
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={"width": 1000, "height": 900})
        try:
            stand = Stand()
            page.unroute_all()
            _serve(page, stand)
            _open(page, url, f"{engine}-receipt-geometry", 581)
            geometry = """() => {
                const popup = document.querySelector('.ui-popup.model-sheet');
                const place = (node) => { const box = node.getBoundingClientRect();
                    return [Math.round(box.top * 10) / 10, Math.round(box.left * 10) / 10]; };
                return {
                    head: [place(popup.querySelector('.card-model-head'))],
                    served: [place(popup.querySelector('.card-model-served'))],
                    rows: [...popup.querySelectorAll('.chat-model-row')].map(place),
                    tiers: [...popup.querySelectorAll('.model-tier-seg')].filter((seg) => !seg.hidden).map(place),
                };
            }"""

            def moved(before: dict, after: dict) -> list:
                out = []
                for key in ("head", "served", "rows", "tiers"):
                    if len(before[key]) != len(after[key]):
                        out.append((key, len(before[key]), len(after[key])))
                        continue
                    out += [(key, one, two) for one, two in zip(before[key], after[key])
                            if abs(one[0] - two[0]) > 0.5 or abs(one[1] - two[1]) > 0.5]
                return out

            def open_before_receipt(task):
                page.click(_fact(task))
                # WebKit can still show the opening scale on a busy runner. Measure only
                # the fully open sheet, before the first receipt for this observation.
                page.wait_for_function("""() => {
                    const sheet = document.querySelector('.ui-popup.model-sheet');
                    return sheet?.querySelector('.chat-model-row') && sheet.getClientRects().length
                        && sheet.querySelector('.card-model-served')?.textContent === ''
                        && getComputedStyle(sheet).transform === 'none'
                        && !sheet.getAnimations().some(a => a.pending || a.playState === 'running');
                }""", timeout=10_000)
                return page.evaluate(geometry)

            for task in ("t-own", "t-follow"):  # a choice of the owner's, and an inherited one: the same held line
                _quiet(page)  # no toast sits over the next sheet when it opens
                _show(page, task)
                before = open_before_receipt(task)
                assert before["served"][0][0] > before["head"][0][0], (task, before)  # the held line is there
                assert page.evaluate(
                    "() => document.querySelector('.ui-popup.model-sheet .card-model-served').textContent") == ""
                # The work's first receipt arrives on the page's next read of the state, with the sheet still open:
                # the held line fills, and nothing below it moves.
                stand.processing[task] = {"choice": "", "source": "", "resolved": "standard",
                    "last": {"requested": "standard", "submitted": "standard", "observed": "standard"}}
                page.wait_for_function(
                    "(words) => document.querySelector('.ui-popup.model-sheet .card-model-served')?.textContent === words",
                    arg="asked Standard · sent Standard · served Standard", timeout=15_000)
                page.wait_for_timeout(150)
                after = page.evaluate(geometry)
                assert not moved(before, after), (task, before, after)
                page.keyboard.press("Escape")
                page.wait_for_function(_GONE)
            # On a phone (360 px) the receipt box is held at the longest ordinary receipt's height: a short Standard
            # receipt, then a long one that wraps to two lines there (R3 moved the first row 15.5 px), each lands with
            # the sheet open and nothing below its box moves; every word of it stays said in the sheet.
            page.set_viewport_size({"width": 360, "height": 800})
            page.wait_for_timeout(400)
            task = "t-own"
            stand.processing[task] = {"choice": "", "source": "", "resolved": "standard"}
            page.wait_for_function(
                "(sel) => document.querySelector(sel)?.getClientRects().length > 0", arg=_fact(task), timeout=15_000)
            _quiet(page)
            _show(page, task)
            before = open_before_receipt(task)
            for words, last in (
                    ("asked Standard · sent Standard · served Standard",
                     {"requested": "standard", "submitted": "standard", "observed": "standard"}),
                    ("asked Fast · sent Fast · served as the provider reported (auto)",
                     {"requested": "fast", "submitted": "fast", "observed": "unknown", "observedNative": ["auto"]})):
                stand.processing[task] = {"choice": "", "source": "", "resolved": "standard", "last": last}
                page.wait_for_function(
                    "(words) => document.querySelector('.ui-popup.model-sheet .card-model-served')?.innerText === words",
                    arg=words, timeout=15_000)
                page.wait_for_timeout(150)
                after = page.evaluate(geometry)
                assert not moved(before, after), (words, before, after)
            receipt = page.locator(".ui-popup.model-sheet .card-model-served")
            assert receipt.evaluate("el => el.scrollHeight <= el.clientHeight + 1")
            assert receipt.get_attribute("tabindex") is None
            lines = page.evaluate(
                "() => { const range = document.createRange();"
                " range.selectNodeContents(document.querySelector('.ui-popup.model-sheet .card-model-served'));"
                " return new Set([...range.getClientRects()].map((r) => Math.round(r.top))).size; }")
            assert lines >= 2, lines  # the long receipt's words do wrap here: the box held its height for them
            native = "sample-" * 40
            stand.processing[task]["last"]["observedNative"] = [native]
            page.wait_for_function("(word) => document.querySelector('.card-model-served').textContent.includes(word)",
                                   arg=native, timeout=15_000)
            assert not moved(before, page.evaluate(geometry))
            page.get_by_role("region", name="Call receipt", exact=True).wait_for(timeout=5_000)
            assert receipt.get_attribute("tabindex") == "0"
            assert receipt.evaluate("el => el.scrollHeight > el.clientHeight")
            page.locator(".ui-popup.model-sheet .chat-model-query").focus()
            page.keyboard.press("Shift+Tab")
            assert receipt.evaluate("el => el.ownerDocument.activeElement === el")
            # Prove native keyboard scrolling; WebKit need not give ArrowDown a line step in a two-line scrollport.
            page.keyboard.press("PageDown")
            page.wait_for_function("() => document.querySelector('.card-model-served').scrollTop > 0", timeout=5_000)
            page.keyboard.press("Escape")
            page.wait_for_function(_GONE)
        finally:
            browser.close()
        # A long ordinary name on a narrow card: the Local lead stays whole, the id takes the ellipsis, the mark,
        # the tier pill and the caret keep their sizes and their place, and the whole name stays accessible.
        stand = Stand()
        stand.leads["t-own"] = {"model": "Llama-3.3-70B-Instruct-Q4_K_M.gguf", "use_local": True, "basis": "owner"}
        stand.processing["t-own"] = {"choice": "economy", "source": "owner", "resolved": "economy"}
        browser, page = _launch(pw, engine, viewport={"width": 360, "height": 900})
        try:
            _serve(page, stand)
            _open(page, url, f"{engine}-longname282", 282)
            _show(page, "t-own")
            name = page.evaluate("""() => {
                const fact = document.querySelector('.chat-live-card[data-task-id="t-own"] .card-model-fact');
                const id = fact.querySelector('.card-model-id');
                const lead = fact.querySelector('.card-model-lead');
                const pill = fact.querySelector('.card-model-pill-tier');
                const caret = fact.querySelector('.card-model-caret');
                const mark = fact.querySelector('.card-model-mark');
                const box = fact.getBoundingClientRect();
                const inside = (node) => { const r = node.getBoundingClientRect(); return r.right <= box.right + 0.5; };
                return {
                    factH: Math.round(box.height * 10) / 10,
                    idStyle: [getComputedStyle(id).whiteSpace, getComputedStyle(id).textOverflow],
                    idCut: id.scrollWidth > id.clientWidth + 1,
                    // The lead's own words, not its clipped box: on a narrow card the source prefix yields before the
                    // model (DESIGN "One edge"), so innerText is engine-divergent there (WebKit: '' when fully
                    // clipped; Chromium: the words with their separator). textContent is the said whole, either way.
                    leadText: (lead.textContent || '').replaceAll('\\u00a0', ' ').trim(),
                    pillHidden: pill.hidden, pillInside: inside(pill), pillText: pill.innerText.trim(),
                    caretInside: inside(caret), caretW: Math.round(caret.getBoundingClientRect().width * 10) / 10,
                    markW: Math.round(mark.getBoundingClientRect().width * 10) / 10,
                    label: fact.getAttribute('aria-label'),
                    overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            }""")
            assert name["idStyle"] == ["nowrap", "ellipsis"], name
            assert name["idCut"], name  # the long name itself gave way, not its neighbours
            assert name["leadText"] == "Local ·", name  # the source lead is still said whole, its box may yield
            assert name["label"].startswith("Local · "), name  # and its words still lead the fact's accessible name
            assert (not name["pillHidden"]) and name["pillInside"] and "Flex" in name["pillText"], name
            assert name["caretInside"] and name["caretW"] > 0, name
            assert name["markW"] > 0, name
            assert "Llama-3.3-70B-Instruct-Q4_K_M.gguf" in name["label"], name  # the whole name stays accessible
            assert name["factH"] < 32 and not name["overflow"], name  # one capsule line, nothing wider than the screen
            # The same card, the same stand and the same cached catalog hold a short remote model beside a server
            # engine whose saved name is long: the device text is pressed into its own ellipsis while the short
            # model itself stays whole with the mark, the tier pill and the caret inside — the earlier proportional
            # flex between the name and the device clipped this short model instead, which these assertions catch.
            stand.leads["t-own"] = _lead(REMOTE_BOX, "owner")
            page.evaluate("() => window.dispatchEvent(new Event('focus'))")  # the next poll repaints the fact at once
            page.wait_for_function(
                f"""(model) => document.querySelector('{_fact("t-own")} .card-model-id')?.textContent.trim() === model""",
                arg="gpt-6-astra", timeout=15_000)
            _show(page, "t-own")
            device_name = REMOTE_BOX.split("@", 1)[1].split("::", 1)[0]
            remote = page.evaluate("""() => {
                const fact = document.querySelector('.chat-live-card[data-task-id="t-own"] .card-model-fact');
                const id = fact.querySelector('.card-model-id');
                const pill = fact.querySelector('.card-model-pill-tier');
                const computer = fact.querySelector('.card-model-computer');
                const device = computer?.querySelector('.computer-mark-name');
                const caret = fact.querySelector('.card-model-caret');
                const mark = fact.querySelector('.card-model-mark');
                const box = fact.getBoundingClientRect();
                const inside = (node) => {
                    const r = node?.getBoundingClientRect();
                    return Boolean(r && r.width > 0 && r.left >= box.left - 0.5 && r.right <= box.right + 0.5);
                };
                const clipped = (node) => node && node.scrollWidth > node.clientWidth + 1;
                return {
                    model: (id.textContent || '').trim(),
                    idStyle: [getComputedStyle(id).whiteSpace, getComputedStyle(id).textOverflow],
                    modelFits: id.scrollWidth <= id.clientWidth + 1, modelInside: inside(id),
                    computerShown: !computer.hidden && inside(computer.querySelector('.computer-mark svg')),
                    deviceText: (device?.textContent || '').trim(),
                    deviceYields: Boolean(device) && (clipped(device) || clipped(computer)),
                    markInside: inside(mark), caretInside: inside(caret), pillInside: inside(pill),
                    factH: Math.round(box.height * 10) / 10,
                    overflow: document.documentElement.scrollWidth > window.innerWidth,
                };
            }""")
            assert remote["model"] == "gpt-6-astra" and remote["idStyle"] == ["nowrap", "ellipsis"], remote
            assert remote["modelFits"] and remote["modelInside"], remote  # the short model stays whole on the device's card
            assert remote["computerShown"] and remote["deviceText"] == device_name, remote  # the device's said whole
            assert remote["deviceYields"], remote  # the long device text gives way, into its own ellipsis
            assert remote["markInside"] and remote["caretInside"] and remote["pillInside"], remote
            assert remote["factH"] < 32 and not remote["overflow"], remote  # one capsule line, nothing wider than the screen
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_proven_repeat_on_standard_is_one_short_mark_at_the_work_and_a_routine_receipt_is_not(direct_server_with_data, engine, tmp_path):  # noqa: F811
    """A proven repeat on Standard: one short mark at the work (live, in Details' Retry row, after a reload, on a paused root
    told by its own member state, on a still-Finalizing card by late proof); a routine receipt is not one. The walk and its
    data are ``tests/_standard_retry_browser.py``."""
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    shots = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR", str(tmp_path))) / "card-retry"
    shots.mkdir(parents=True, exist_ok=True)
    url = direct_server_with_data["url"]
    errors: list = []
    with sync_playwright() as pw:
        for tag, transcript, phone in LAYOUTS:
            context = ({"viewport": {"width": 390, "height": 844}, "is_mobile": True, "has_touch": True} if phone
                       else {"viewport": {"width": 1000 if transcript > 400 else 360, "height": 900}})
            browser, page = _launch(pw, engine, **context)
            page.on("pageerror", lambda error: errors.append(str(error)))
            try:
                _walk_standard_retry(page, url, shots, f"{engine}-{tag}", transcript)
            finally:
                browser.close()
    (shots / f"{engine}-errors.json").write_text(json.dumps(errors, indent=1), encoding="utf-8")
    assert errors == [], errors
