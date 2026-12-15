"""Composer refitting stays free of ResizeObserver error events in both browser engines.

The owner-controls observer used to mutate its observed row synchronously, which also
resized the ancestor composer. A width sweep and container-only resize exercise that
feedback path. Each rAF numbers a render update and observes the existing Effort ring once,
so its layout is read after the page's resize and rAF handlers without a timer. The ring is
below the observed composer boxes; the probe neither adds DOM nor writes during delivery.
From the first update at the requested width, require nine consecutive reads in their own
updates. These are layout samples, not screenshots or native WKWebView paint timestamps.
"""
from __future__ import annotations

import json

import pytest

from tests.test_effort_range_browser import _evidence_dir, _launch, _open_chat
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 - pytest fixture import

pytestmark = [pytest.mark.ui_browser]

ROW_SEL = "#page-chat .chat-toolbar-row"
# Window `error` events, recorded before any page script runs. `pageerror` is not a reliable carrier of this
# event in every engine, and the test is about the event the owner's webview would see.
WINDOW_ERRORS = "() => { window.__windowErrors = []; addEventListener('error', (e) => window.__windowErrors.push(String(e.message))); }"
# The CSS clamp is measured independently of the sidebar. Neither the clamp nor the start of a step depends on row fit.
FRAMES = f"""() => {{
    const probe = window.__frames = {{ step: -1, width: 0, clamp: null, n: 0, pending: null, samples: [] }};
    const clamp = document.createElement('div');
    clamp.style.cssText = 'position: fixed; top: 0; left: 0; height: 0; visibility: hidden; pointer-events: none; '
        + 'width: var(--sidebar-effective-width)';
    document.documentElement.append(clamp);
    const row = document.querySelector('{ROW_SEL}');
    const ring = row.querySelector('.chat-effort-head .chat-capsule-glyph > svg');
    const sidebar = document.querySelector('#primary-sidebar');
    probe.begin = (step, width, narrow = false) => {{
        probe.step = step; probe.width = width;
        probe.clamp = narrow ? Math.round(clamp.getBoundingClientRect().width) : null;
    }};
    let previous;
    const tick = () => requestAnimationFrame(() => {{
        tick();
        previous?.disconnect();  // a missing delivery stays a missing sample in its own slot
        probe.pending = null;
        if (probe.step < 0) return;
        const n = ++probe.n, want = probe.clamp, width = probe.width;
        const sample = {{ n, step: probe.step, atViewport: innerWidth === width }};
        probe.samples.push(sample);
        probe.pending = n;
        previous = new ResizeObserver((observerEntries, observer) => {{
            observer.disconnect();
            if (probe.pending === n) probe.pending = null;
            const box = row.getBoundingClientRect(), side = Math.round(sidebar.getBoundingClientRect().width);
            Object.assign(sample, {{ after: sample.atViewport && innerWidth === width && (want === null || Math.abs(side - want) <= 1),
                own: n === probe.n, sidebar: side, height: Math.round(box.height),
                shown: !!(box.width && box.height && observerEntries[0].target.isConnected) }});
        }});
        previous.observe(ring);
    }});
    tick();
}}"""
STATE = f"""() => {{ const row = document.querySelector('{ROW_SEL}'); const r = row.getBoundingClientRect();
    return {{ height: Math.round(r.height), width: Math.round(r.width), compact: row.dataset.ownerCompact || '' }}; }}"""
RESIZE_LOOP = "ResizeObserver loop"
# The original 150 ms window at 60 Hz, as actual render updates rather than time spent waiting for a fit.
FRAMES_AFTER = 9
FRAME_LIMIT_MS = 10_000
SAMPLES = "step => __frames.samples.filter((s) => s.step === step)"


def _after(page, label, step, change, record, *, container=False):
    """Judge all available updates from the first at the input width, including the mandatory first nine."""
    from playwright.sync_api import TimeoutError as PlaywrightTimeout

    first_at_input = "after" if container else "atViewport"
    snapshot = f"""step => {{ __frames.step = -1;
        return {{samples: ({SAMPLES})(step), pending: __frames.pending, state: ({STATE})()}}; }}"""
    change()
    try:
        page.wait_for_function(f"""step => {{ const s = ({SAMPLES})(step), first = s.findIndex(x => x.{first_at_input});
            return first >= 0 && s.length - first > {FRAMES_AFTER}; }}""", arg=step, timeout=FRAME_LIMIT_MS)
    except PlaywrightTimeout:
        record.update(page.evaluate(snapshot, step))
        raise AssertionError(f"{label}: geometry samples missing: {record['samples']}") from None
    record.update(page.evaluate(snapshot, step))
    samples = record["samples"]
    first = next(i for i, sample in enumerate(samples) if sample.get(first_at_input))
    # A missing delivery cannot identify the first sidebar frame. In the viewport case its input is known in rAF.
    # The last slot may still be between rAF and RO; once the next rAF started it is a gap, not a pending slot.
    end = len(samples) - (samples[-1]["n"] == record["pending"])
    seen = samples[first:end]
    assert len(seen) >= FRAMES_AFTER and (not container or all(sample.get("own") for sample in samples[:first])) and all(
        sample.get("after") and sample.get("shown") and sample.get("own") for sample in seen), \
        f"{label}: geometry samples missing or off the input width: {json.dumps(samples)}"
    return [sample["height"] for sample in seen]


def _loop_errors(page):
    return [m for m in page.evaluate("() => window.__windowErrors") if RESIZE_LOOP in m]


def _launch_with_recorders(pw, engine, url, width):
    browser, page = _launch(pw, engine, viewport={"width": width, "height": 900})
    page.add_init_script(f"({WINDOW_ERRORS})()")
    page_errors = []
    page.on('pageerror', lambda error: page_errors.append(str(error)))
    _open_chat(page, url, width=width)
    page.evaluate(FRAMES)
    return browser, page, page_errors


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_window_narrowing_refits_without_a_resize_observer_error(direct_server_with_data, engine, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        browser, page, page_errors = _launch_with_recorders(pw, engine, url, 1240)
        facts = {}
        try:
            one_line = page.evaluate(STATE)["height"]
            facts = {"one_line": one_line, "sequence": []}
            # Narrow through the width where the closed row first wraps, and back out; the loop of widths is the
            # original strict sequence (1240 .. 320) refined around the threshold.
            for step, width in enumerate((1240, 430, 400, 390, 380, 370, 360, 350, 340, 320, 300, 340, 390, 430, 1240)):
                def change(step=step, width=width):
                    page.evaluate("([step, width]) => __frames.begin(step, width)", [step, width])
                    page.set_viewport_size({"width": width, "height": 900})
                record = {"width": width}
                facts["sequence"].append(record)
                heights = _after(page, f"{engine} {width}px (step {step})", step, change, record)
                wrapped = [h for h in heights if h > one_line * 1.5]
                assert not wrapped, f"{engine} {width}px: a wrapped row was sampled ({wrapped}); the resize fit must be observable promptly"
                assert record["state"]["height"] <= one_line * 1.5, record
            crossed = [record["width"] for record in facts["sequence"] if record["state"]["compact"]]
            assert crossed, f"the sweep never made the row compact, so it proved nothing: {facts['sequence']}"
            errors = _loop_errors(page)
            facts["loop_errors"] = errors
            assert not errors, errors
            assert not page.evaluate('() => window.__windowErrors'), facts
            assert not page_errors, page_errors
        finally:
            facts['loop_errors'] = _loop_errors(page)
            facts['window_errors'] = page.evaluate('() => window.__windowErrors')
            facts['page_errors'] = page_errors
            (_evidence_dir(tmp_path) / f'composer-window-{engine}.json').write_text(json.dumps(facts, indent=1), encoding='utf-8')
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_container_only_narrowing_refits_the_row_without_a_resize_observer_loop_error(direct_server_with_data, engine, tmp_path):  # noqa: F811
    pytest.importorskip("playwright.sync_api", reason="Playwright is not installed")
    from playwright.sync_api import sync_playwright

    url = direct_server_with_data["url"]
    with sync_playwright() as pw:
        # The native window's minimum width; the sidebar's drag handle then narrows only the chat column.
        browser, page, page_errors = _launch_with_recorders(pw, engine, url, 800)
        facts = {}
        try:
            one_line = page.evaluate(STATE)["height"]
            facts = {"one_line": one_line, "sequence": []}
            for step, sidebar in enumerate((280, 340, 400, 460, 520, 560, 460, 340, 280)):
                def change(step=step, sidebar=sidebar):  # the width and the mark in one task: no frame falls between them
                    page.evaluate("""([step, width]) => {
                        document.documentElement.style.setProperty('--sidebar-width', width + 'px');
                        __frames.begin(step, innerWidth, true); }""", [step, sidebar])
                record = {"sidebar": sidebar}
                facts["sequence"].append(record)
                heights = _after(page, f"{engine} sidebar {sidebar}px (step {step})", step, change, record, container=True)
                # No window resize announced this, so the refit may land one frame later, never more.
                assert not [h for h in heights[1:] if h > one_line * 1.5], f"a wrapped row was sampled at {sidebar}px: {heights}"
                state = record["state"]
                assert state["height"] <= one_line * 1.5, (sidebar, state)
            assert facts["sequence"][5]["state"]["compact"], facts["sequence"][5]
            assert not facts["sequence"][-1]["state"]["compact"], "the names come back when the column widens again"
            errors = _loop_errors(page)
            facts["loop_errors"] = errors
            assert not errors, errors
            assert not page.evaluate('() => window.__windowErrors'), facts
            assert not page_errors, page_errors
        finally:
            facts['loop_errors'] = _loop_errors(page)
            facts['window_errors'] = page.evaluate('() => window.__windowErrors')
            facts['page_errors'] = page_errors
            (_evidence_dir(tmp_path) / f'composer-container-{engine}.json').write_text(json.dumps(facts, indent=1), encoding='utf-8')
            browser.close()
