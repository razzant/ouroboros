"""QA probe for #4780, artifact only (task ef86f3e32a73e8b9): never part of the product or of a product PR.

The Main chat's first press on Fast, replayed from tests/test_model_sheet_browser.py
::test_the_main_chat_a_finger_and_the_keyboard up to that press (same server, catalog, page size and helpers; the
pointer comes from the capsule's head, as there). The press comes as there too: `page.click` right after the sheet
opens, with Playwright's own actionability waits only, so its timing is the consumer's. No force, retry, synthetic
event or added wait. Its one assertion is the consumer's: the real click on Fast posts Fast.

What it reads of the tier strip, in its phases:
- opened: just after the sheet opened, possibly mid-motion; never called rest;
- rest: the pointer's first arrival in the strip (its pointerover), read before the strip's own listener runs, so
  before any preview; Playwright's stability wait is over by then;
- hover: the first record after that arrival, so after the strip's pointerover listener, whatever order the engine
  dispatches the move's pointerover and pointermove in;
- the press: every pointer and mouse event, each with what a hit test (`elementFromPoint`) finds at that moment;
- after: two frames after the click.
Every pointerover, pointermove, pointerdown and pointerup record, and opened and after, carry the full geometry: the
boxes of the sheet, its list, the strip's row, scope, track, segments, explanation box, explanation, sizer and every
hidden copy with its text; the sheet's max-height and whether it stands at it; the sizer's computed display; the
explanation's text and line height; what lies under Fast's centre. A pointerout, mousedown, mouseup or click record
carries the boxes of the strip, track, Fast, explanation box and explanation, and the explanation's first words.

Its listeners sit on the document in the capture phase. Playwright's own hit check sits on the window before them,
and the page's listeners run after them, so a record is the layout at that moment of that event. A blocked event
never reaches them, and its absence is a finding. The reads are not free: each forces style and layout and takes
time (every record keeps its own `read_ms`), which delays the next input, and a forced flush can move the moment a
transition starts. A later hit test may therefore see a different layout than it would without them. The same probe
runs on every tree, so the trees compare like with like, and the fix's consumer case runs without it.
"""
from __future__ import annotations

import importlib.metadata
import json
import time

import pytest

from tests._model_choice_browser import _SHEET, _close_sheet, _open_sheet, _state
from tests.test_effort_range_browser import _launch
from tests.test_model_sheet_browser import (
    DESK,
    MAIN_CAPSULE,
    _LEGACY_OFFERED,
    _SEG,
    _evidence,
    _legacy_catalog,
    _load,
    _record,
    _serve,
)
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 -- fixture

pytestmark = [pytest.mark.ui_browser]

_PROBE = r"""() => {
    if (window.__qa4780) return;
    const name = (node) => (node instanceof Element ? node.tagName.toLowerCase()
        + [...node.classList].map((c) => '.' + c).join('')
        + (node.dataset && node.dataset.tier !== undefined ? `[data-tier="${node.dataset.tier}"]` : '')
        : node ? String(node.nodeName) : null);
    const box = (node) => { if (!node) return null; const b = node.getBoundingClientRect();
        return [b.x, b.y, b.width, b.height].map((v) => Math.round(v * 10) / 10); };
    const geom = (full) => {
        const sheet = document.querySelector('.ui-popup.model-sheet');
        if (!sheet) return { sheet: null };
        const q = (sel) => sheet.querySelector(sel);
        const means = q('.model-tier-means'), fast = q('.model-tier-seg[data-tier="fast"]');
        const out = { strip: box(q('.model-tier')), track: box(q('.model-tier-track')), fast: box(fast),
            meansbox: box(q('.model-tier-meansbox')), means: box(means), text: means ? means.textContent.slice(0, 60) : null };
        if (!full) return out;
        const style = getComputedStyle(sheet), strip = q('.model-tier'), sizer = q('.model-tier-sizer');
        const list = strip ? strip.previousElementSibling : null;
        Object.assign(out, {
            sheet: box(sheet), maxHeight: style.maxHeight,
            atCap: Math.abs(sheet.getBoundingClientRect().height - parseFloat(style.maxHeight)) < 0.5,
            list: list ? { name: name(list), box: box(list), client: list.clientHeight, scroll: list.scrollHeight } : null,
            row: box(q('.model-tier-row')), scope: box(q('.model-tier-scope')),
            scopeText: q('.model-tier-scope')?.textContent ?? null, meansText: means?.textContent ?? null,
            lineHeight: means ? getComputedStyle(means).lineHeight : null,
            segs: [...sheet.querySelectorAll('.model-tier-seg')].filter((seg) => !seg.hidden)
                .map((seg) => ({ tier: seg.dataset.tier, box: box(seg) })),
            sizer: sizer ? { display: getComputedStyle(sizer).display, box: box(sizer),
                copies: [...sizer.children].map((copy) => ({ box: box(copy), text: copy.textContent })) } : null,
        });
        if (fast) {
            const b = fast.getBoundingClientRect(), x = b.x + b.width / 2, y = b.y + b.height / 2;
            out.fastCentre = { at: [x, y].map((v) => Math.round(v * 10) / 10),
                hits: document.elementsFromPoint(x, y).slice(0, 3).map(name) };
        }
        return out;
    };
    const qa = window.__qa4780 = { armed: false, events: [], geom };
    const full = new Set(['pointerover', 'pointermove', 'pointerdown', 'pointerup']);
    for (const type of ['pointerover', 'pointerout', 'pointermove', 'pointerdown', 'mousedown', 'pointerup', 'mouseup', 'click'])
        document.addEventListener(type, (event) => {
            if (!qa.armed || qa.events.length >= 80) return;
            const x = event.clientX, y = event.clientY, start = performance.now();
            const record = { type, t: Math.round(start * 10) / 10, trusted: event.isTrusted, target: name(event.target),
                at: [x, y], hit: name(document.elementFromPoint(x, y)), ...geom(full.has(type)) };
            record.read_ms = Math.round((performance.now() - start) * 100) / 100;
            qa.events.push(record);
        }, true);
}"""
_FRAMES = "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"
_CHOSEN = """() => document.querySelector('.ui-popup.model-sheet .model-tier-seg[aria-checked="true"]')?.dataset.tier || ''"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_qa4780_main_chat_first_fast_press(direct_server_with_data, monkeypatch, engine, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright

    server = direct_server_with_data
    _serve(server, monkeypatch)
    evidence = _evidence(tmp_path)
    report: dict = {"engine": engine, "playwright": importlib.metadata.version("playwright")}
    with sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport=DESK)
        report["browser"] = browser.version
        writes = _record(page)
        posts: list = []
        page.on("request", lambda request: posts.append({"t": round(time.monotonic(), 3), "method": request.method,
                                                          "body": request.post_data})
                if request.url.endswith("/api/owner/chat-processing") else None)
        try:
            # As the consumer case: the legacy catalog, the page, one look at the Main chat's sheet, closed.
            _legacy_catalog(page)
            _load(page, server["url"])
            _open_sheet(page, MAIN_CAPSULE)
            page.evaluate(_SHEET)
            _close_sheet(page)
            _state(page)
            # Its first tier press: the sheet opened again from the capsule's head, where the pointer stays, and at
            # once the click, as in the consumer case.
            _open_sheet(page, MAIN_CAPSULE)
            assert page.evaluate(_SHEET)["offered"] == _LEGACY_OFFERED
            page.evaluate(_PROBE)
            report["opened"] = page.evaluate("() => ({ t: Math.round(performance.now() * 10) / 10, ...window.__qa4780.geom(true) })")
            page.evaluate("() => { window.__qa4780.armed = true; }")
            try:
                with page.expect_response(lambda r: r.url.endswith("/api/owner/chat-processing")) as reply:
                    page.click(_SEG.format("fast"))
                report["answer"] = {"status": reply.value.status, "body": reply.value.json()}
            except PlaywrightTimeoutError as exc:
                report["answer"] = {"none": f"{type(exc).__name__}: {str(exc)[:300]}"}
            finally:
                page.evaluate("() => { window.__qa4780.armed = false; }")
            page.evaluate(_FRAMES)
            report["after"] = page.evaluate("() => window.__qa4780.geom(true)")
            report["chosen"] = page.evaluate(_CHOSEN)
            report["events"] = page.evaluate("() => window.__qa4780.events")
            # Rest: the pointer's first arrival in the strip, read before the strip's own pointerover listener ran.
            # Hover: the first record after it, read after that listener, whichever event the engine sends next.
            arrival = next((at for at, event in enumerate(report["events"]) if event.get("type") == "pointerover"
                            and "model-tier" in (event.get("target") or "")), None)
            report["rest"] = report["events"][arrival] if arrival is not None else None
            report["hover"] = report["events"][arrival + 1] if arrival is not None and arrival + 1 < len(report["events"]) else None
        finally:
            report["writes"], report["posts"] = writes, posts
            (evidence / f"tier-probe-{engine}.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
            try:
                page.screenshot(path=str(evidence / f"tier-probe-{engine}.png"))
            except Exception:  # noqa: BLE001 - evidence only: the page may be gone
                pass
            browser.close()
    brief = [(event["type"], event["target"], event["hit"]) for event in report.get("events", [])]
    answer = (report.get("answer") or {}).get("body") or {}
    assert answer.get("ok") is True and answer.get("processing_choice") == "fast", (
        "the real click on Fast posted no Fast", brief, report.get("answer"))
