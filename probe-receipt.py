"""One-shot Linux witness: a Project reader sees the completed-result Stop receipt once.

Copy unchanged into tests/ in each disposable checkout being compared. Use the
repository's safe_test UI environment. The real cascade, outbox replay, sender,
dialogue store, history HTTP and SPA run on synthetic data. We drop the original
in-memory queue entry and carry the native sender's exact frame into the browser
at the WebSocket ingress; no message is composed by the harness or history mocked.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys

import pytest

from ouroboros import cancel_intents, dialogue_store
from ouroboros.chat_references import projection_fields
from ouroboros.projects_registry import bind_task_to_project, create_project, get_project
from ouroboros.task_results import STATUS_COMPLETED, load_task_result, write_task_result
from ouroboros.test_evidence import diagnostic_directory
from ouroboros.utils import utc_now_iso
from supervisor import events_chat_delivery, terminal_delivery
from tests._cancel_intents_shared import local_answer_host, qenv as _qenv
from tests._dialogue import chat_rows
from tests.test_ui_smoke_playwright import direct_server_with_data as _direct_server_with_data
from tests.ui_chat_viewport_smoke import (
    _CAPTURE_TEST_SOCKET,
    _OBSERVE_STATE_READS,
    _emit_ws_frame,
    _wait_socket_open_quiescent,
    wait_drawer_closed,
)
from tests.ui_console_errors import PageErrors, record_console_errors, record_failed_loads, unexpected_console_errors

qenv = _qenv
direct_server_with_data = _direct_server_with_data
pytestmark = [pytest.mark.ui_browser, pytest.mark.skipif(sys.platform != "linux", reason="External Linux QA only")]

_PROJECT = "receipt-witness"
_FEED = f'[id="panel-pchat-{_PROJECT}"] .chat-messages'
_MAIN = '#chat-messages'
_RECEIPT = '[data-system-type="cancel_receipt"]'
_ANCHOR = "Check the saved report before clearing the temporary files."
_PREVIEW_LIMIT = 3500  # This is the consumer contract, not a value read from the code under test.
_SILENT = "Internal-only marker: violet-birch-twenty-eight."
_TAIL = "Hidden by the preview boundary: blue-slate-forty-seven."
_WHOLE = "    Two sample folders were checked. The report is ready.\t \n "
_LONG_HEAD = "    The field audit is complete. The archive is ready for the next shift.\n\n"
_LONG = (_LONG_HEAD + "The café register and the sample inventory agree. " * 90)[:_PREVIEW_LIMIT] + _TAIL
_CASES = (("whole", _WHOLE), ("long", _LONG), ("silent", _SILENT))


def _seed_project(root):
    room = create_project(root, _PROJECT, name="Field audit")
    dialogue_store.append(root, "chat", {"ts": utc_now_iso(), "chat_id": room["chat_id"],
                                        "direction": "in", "text": _ANCHOR})


def _produce_and_replay(qenv, root, chat_id, kind, result, patch):
    """Use the real Stop settle owner; simulate its lost in-memory enqueue only."""
    td, sender = terminal_delivery, events_chat_delivery
    tid = f"sample-{kind}"
    bind_task_to_project(root, tid, _PROJECT, chat_id, origin={"absent": "system"})
    write_task_result(root, tid, STATUS_COMPLETED, result=result, chat_id=chat_id,
                      project_id=_PROJECT, root_task_id=tid, delegation_role="root",
                      terminal_origin="model_final", wake_silent=kind == "silent")
    source = load_task_result(root, tid, strict=True)
    assert source["result"] == result
    # The fixture models a worker whose result has committed before Stop finishes.
    # There are no OS workers or external runs linked to any of these task IDs.
    intent = cancel_intents.request_cancel(root, tid, source="owner", reason="Stop the check",
                                           scope=cancel_intents.SCOPE_CASCADE, allow_settled_target=True)
    did = f"cascade:{tid}:{intent['request_id']}"
    host, frames = local_answer_host(root, patch)
    patch.setattr(qenv.q, "DRIVE_ROOT", root)
    patch.setattr(qenv.q, "cancel_task_by_id", qenv.tl.cancel_task_by_id)
    patch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0)  # Fast-forward only this in-process replay, not the HTTP server.
    assert qenv.tl.drive_cancel_intent_scope(tid) == qenv.tl.CANCEL_CANCELLED
    assert cancel_intents.active_intent(root, tid, strict=True) is None
    [owed] = [row for row in td.pending_deliveries(root, strict=True) if row["delivery_id"] == did]
    original = host.EVENT_Q.get_nowait()
    assert (original["type"], original["delivery_id"], original["text"]) == ("send_message", did, owed["text"])
    host.EVENT_Q.release_delivery(did)  # Discard, not consume, this one original enqueue.
    assert host.EVENT_Q.empty() and frames == []
    assert not [row for row in chat_rows(root) if row.get("delivery_id") == did]
    assert td.replay_pending_deliveries(root, event_queue=host.EVENT_Q) == [did]
    replay = host.EVENT_Q.get_nowait()
    assert replay["_delivery_replay"] is True and replay["delivery_id"] == did
    assert replay["text"] == owed["text"]
    assert sender._handle_send_message(replay, host)
    host.EVENT_Q.release_delivery(did)
    [wire] = [frame for frame in frames if frame.get("type") == "chat"]
    # The sender's live envelope still carries the outbox key. Neither the
    # ordinary System bubble nor its public history projection uses that key.
    assert wire["content"] == owed["text"] and wire["delivery_id"] == did
    # The native sender must have recorded delivery. Do not register on its behalf.
    assert td.already_delivered(root, did)
    receipt = load_task_result(root, tid, strict=True)["cancel_receipt"]
    assert (receipt["delivery_id"], receipt["delivered_chat_id"]) == (did, chat_id)
    # A late buffered original is not marked as a replay. Make it hit the durable
    # dedupe path, not the process-local deque or the withdrawn replay fast path.
    sender._DELIVERED_MESSAGE_IDS.clear()
    assert sender._handle_send_message(original, host)
    assert td.replay_pending_deliveries(root, event_queue=host.EVENT_Q) == []
    assert host.EVENT_Q.empty() and td.pending_deliveries(root, strict=True) == []
    assert [frame for frame in frames if frame.get("type") == "chat"] == [wire]
    [saved] = [row for row in chat_rows(root) if row.get("delivery_id") == did]
    assert (saved["chat_id"], saved["task_id"], saved["direction"], saved["type"], saved["text"]) == (
        chat_id, tid, "system", "cancel_receipt", wire["content"])
    assert wire["row_address"].startswith(f"row:{chat_id}@")
    assert wire["row_address"] == projection_fields(saved)["row_address"]
    return wire, saved, receipt


def _open_project(page):
    page.locator('#chat-messages[data-history-hydrated="true"]').wait_for(state="attached")
    if not page.locator(f'{_FEED}:visible').count():
        stack = page.locator("html").get_attribute("data-layout") == "stack"
        if stack:
            page.locator('#page-chat .chat-toolbar-row [data-mobile-nav-toggle]:visible').click()
            page.wait_for_function("() => window.__ouroLayers?.top() === 'drawer'")
        page.locator(f'.nav-project-row[data-project-id="{_PROJECT}"]').click()
        if stack:
            wait_drawer_closed(page, timeout=10_000)
    page.locator(f'{_FEED}[data-history-hydrated="true"]').wait_for(state="attached")
    page.wait_for_function("() => !document.querySelector('.chat-instance-panel[data-leaving]')")
    page.locator(_FEED).get_by_text(_ANCHOR, exact=True).wait_for()
    _wait_socket_open_quiescent(page)


def _history(page, url, chat_id):
    res = page.request.get(f"{url}/api/chat/history", params={"chat_id": chat_id}, timeout=10_000)
    assert res.ok, (res.status, res.text())
    return res.json()["messages"]


def _bubble(page, address, feed=_FEED):
    return page.locator(f'{feed} .chat-bubble[data-row-address="{address}"]')


def _task_bubbles(page, task_id, feed=_FEED):
    return page.locator(f'{feed} .chat-bubble[data-task-id="{task_id}"]')


def _assert_receipt_counts(page, wires):
    # Count all typed receipts as well as bubbles with each expected identity:
    # a duplicate with a changed address, type or task must not pass a single locator.
    assert page.locator(f'{_FEED} {_RECEIPT}').count() == len(wires)
    assert page.locator(f'{_MAIN} {_RECEIPT}').count() == 0
    for wire in wires.values():
        address, tid = wire["row_address"], wire["task_id"]
        assert _bubble(page, address).count() == _task_bubbles(page, tid).count() == 1, (address, tid)
        assert _bubble(page, address, _MAIN).count() == _task_bubbles(page, tid, _MAIN).count() == 0, (address, tid)


# Read/scroll only. A 3500-character receipt is taller than the phone viewport;
# verify all lines horizontally, and visit/capture the first and last cues.
_MEASURE = r"""async (bubble, part) => {
    const feed = bubble.closest('.chat-messages');
    const sender = bubble.querySelector(':scope > .sender');
    const body = bubble.querySelector(':scope > .message');
    if (!feed || !sender || !body) throw new Error('Missing the native chat row');
    await document.fonts.ready;
    const fragments = r => [...r.getClientRects()].filter(x => x.width > 1 && x.height > 1);
    function rangeIn(el, start, length) {
        const range = document.createRange(), walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
        let at = 0, started = false;
        for (let node = walker.nextNode(); node; node = walker.nextNode()) {
            const next = at + node.length;
            if (!started && start < next) {
                range.setStart(node, start - at);
                started = true;
            }
            if (started && start + length <= next) {
                range.setEnd(node, start + length - at);
                return range;
            }
            at = next;
        }
        throw new Error('Receipt text range did not resolve');
    }
    const note = /^\[[^\n]+\]/m.exec(body.textContent);  // On the red control, visit the actual old note too.
    const bodyRange = rangeIn(body, 0, body.textContent.length);
    const noteRange = () => note ? fragments(rangeIn(body, note.index, note[0].length)) : fragments(bodyRange).slice(-2);
    const samples = () => {
        if (part === 'tail') return noteRange().map(r => [r, body]);
        const name = fragments(rangeIn(sender, 0, sender.textContent.length));
        const heading = fragments(bodyRange).slice(0, 2);
        return [...name.map(r => [r, sender]), ...heading.map(r => [r, body])];
    };
    const first = samples()[0]?.[0];
    if (!first) throw new Error('No rendered text at the capture point');
    const band = feed.getBoundingClientRect();
    const middle = (Math.max(0, band.top) + Math.min(innerHeight, band.bottom)) / 2;
    const delta = (first.top + first.bottom) / 2 - middle;
    // Keep any active column above the floating composer, without changing markup or CSS.
    feed.scrollTop += delta;
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const viewport = feed.getBoundingClientRect(), box = body.getBoundingClientRect();
    const everyLine = fragments(bodyRange);
    const cues = samples();
    if (part === 'head' && bubble.getBoundingClientRect().height < (viewport.bottom - viewport.top) / 2) {
        cues.push(...(note ? noteRange() : everyLine.slice(-1)).map(r => [r, body]));
    }
    const uncovered = (r, el) => [0.15, 0.5, 0.85].every(fraction => {
        const top = document.elementFromPoint(r.left + r.width * fraction, (r.top + r.bottom) / 2);
        return top !== null && el.contains(top);
    });
    const horizontally = r => r.left >= Math.max(0, box.left, viewport.left) - 1 &&
        r.right <= Math.min(innerWidth, box.right, viewport.right) + 1;
    return {css: [innerWidth, innerHeight], dpr: devicePixelRatio, topLevel: bubble.parentElement === feed,
        role: bubble.className, sender: sender.textContent, text: body.textContent,
        fontPx: parseFloat(getComputedStyle(body).fontSize), ink: getComputedStyle(body).color,
        background: getComputedStyle(bubble).backgroundColor,
        overflow: [feed, bubble, body].map(el => el.scrollWidth - el.clientWidth),
        horizontal: everyLine.length > 0 && everyLine.every(horizontally),
        cueVisible: cues.length > 0 && cues.every(([r, el]) => r.top >= Math.max(0, viewport.top) - 1 &&
            r.bottom <= Math.min(innerHeight, viewport.bottom) + 1 && uncovered(r, el))};
}"""


def _snap(page, out, file):
    png = page.screenshot(path=str(out / file), animations="disabled", scale="device")
    return list(struct.unpack(">II", png[16:24]))


def _capture(page, out, seen, kind, phase, wire, view, failures):
    from playwright.sync_api import expect

    css, dpr, physical = view
    address = wire["row_address"]
    row = _bubble(page, address)
    expect(row).to_have_count(1, timeout=10_000)
    expect(row).to_be_visible()
    # Retain images before semantic assertions, including the known red control.
    parts = ("head", "tail") if kind == "long" else ("head",)
    for part in parts:
        geometry = row.evaluate(_MEASURE, part)
        image = f"{phase}-{kind}-{part}.png"
        pixels = _snap(page, out, image)
        seen.append({"phase": phase, "kind": kind, "image": image, "pixels": pixels, **geometry})
        if not (geometry["css"] == list(css) and abs(geometry["dpr"] - dpr) < 0.02
                and all(abs(got - want) <= 1 for got, want in zip(pixels, physical))
                and max(geometry["overflow"]) <= 2 and geometry["horizontal"] and geometry["cueVisible"]
                and geometry["fontPx"] >= 16):
            failures.append(f"{phase}/{kind}/{part}: text or capture geometry")
    classes = set(geometry["role"].split())
    if not (geometry["sender"] == "System" and "system" in classes and not classes & {"user", "assistant"}
            and geometry["topLevel"] and geometry["text"] == wire["content"]
            and row.get_attribute("data-system-type") == "cancel_receipt"
            and row.get_attribute("data-task-id") == wire["task_id"]):
        failures.append(f"{phase}/{kind}: authorship, identity, text or placement")
    return row


def _contents(kind, result, wire, body, receipt, failures):
    omitted = len(result) - _PREVIEW_LIMIT if kind == "long" else 0
    if kind == "silent":
        correct = ("its output stays in the task details" in body and _SILENT not in body
                   and _SILENT not in json.dumps(wire) and "completed result is preserved below" not in body)
    else:
        note = (f"{omitted} chars omitted from this preview; the full answer is in the task result"
                if omitted else "nothing omitted; this is the completed answer")
        words = wire["content"].split("\n\n", 1)[1] if "\n\n" in wire["content"] else ""
        # Long preview includes a paragraph break; keep exact leading/trailing whitespace at the wire.
        expected_preview = result[:_PREVIEW_LIMIT]
        correct = (words.startswith(expected_preview + "\n\n") and note in body
                   and expected_preview in body and _TAIL not in body and _TAIL not in wire["content"])
    if not (correct and (wire["role"], wire.get("system_type")) == ("system", "cancel_receipt")
            and receipt["settled_status"] == "completed" and receipt["preview_omitted_chars"] == omitted
            and receipt["salvage"] == {"path": "", "preserved": False}
            and hashlib.sha256(result.encode("utf-8")).hexdigest() not in wire["content"]):
        failures.append(f"{kind}: wrong completion, omission count, answer location or internal text exposure")


@pytest.mark.parametrize("direct_server_with_data", [_seed_project], indirect=True, ids=["project"])
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("device,view", [
    ("desktop-110", ((909, 619), 1.1, (1000, 681))),
    ("phone", ((390, 844), 1, (390, 844))),
], ids=["desktop-110", "phone"])
def test_boot_receipt_browser(direct_server_with_data, qenv, monkeypatch, tmp_path, engine, theme, device, view):
    from playwright.sync_api import expect, sync_playwright

    server = direct_server_with_data
    root, url = server["data_dir"], server["url"]
    # History receives the Project's numeric room address, not the navigation slug.
    room = get_project(root, _PROJECT, strict=True)
    chat_id = room["chat_id"]
    css, dpr, _ = view
    out = diagnostic_directory(tmp_path / "boot-receipt", "boot-receipt", publish=True) / engine / theme / device
    out.mkdir(parents=True, exist_ok=True)
    seen, failures, facts, emitted = [], [], {}, {}
    try:
        with sync_playwright() as pw:
            browser = getattr(pw, engine).launch()
            context = browser.new_context(viewport={"width": css[0], "height": css[1]}, device_scale_factor=dpr,
                                          has_touch=device == "phone", color_scheme=theme, locale="en-US")
            try:
                page = context.new_page()
                errors = PageErrors(page, engine)
                console = record_console_errors(page, page_errors=False)
                failed_loads = record_failed_loads(page)
                page.add_init_script(f"({_CAPTURE_TEST_SOCKET})(); ({_OBSERVE_STATE_READS})();")
                page.goto(url, wait_until="domcontentloaded")
                expect(page.locator("html")).to_have_attribute("data-theme", theme)
                _open_project(page)
                _assert_receipt_counts(page, emitted)
                _snap(page, out, "before-arrival.png")
                before_reload = {}
                for kind, result in _CASES:
                    with monkeypatch.context() as patch:
                        wire, saved, receipt = _produce_and_replay(qenv, root, chat_id, kind, result, patch)
                    address, tid = wire["row_address"], wire["task_id"]
                    assert address not in {other["row_address"] for other in emitted.values()}
                    facts[kind] = {"delivery_id": wire["delivery_id"], "row_address": address,
                                   "task_id": tid, "room": wire["chat_id"], "store_type": saved["type"],
                                   "preview_omitted": receipt["preview_omitted_chars"],
                                   "actual_placed_room": receipt["delivered_chat_id"], "durable_rows_after_duplicate": 1}
                    assert wire["chat_id"] == chat_id and wire.get("project_thread") is True
                    _assert_receipt_counts(page, emitted)
                    assert not _bubble(page, address).count(), "history painted before the live witness"
                    _emit_ws_frame(page, wire)
                    row = _capture(page, out, seen, kind, "live", wire, view, failures)
                    wire_body = row.locator(":scope > .message").text_content()
                    emitted[kind] = wire
                    _assert_receipt_counts(page, emitted)
                    # Re-deliver the same native frame at client ingress as well.
                    _emit_ws_frame(page, wire)
                    _assert_receipt_counts(page, emitted)
                    assert row.locator(":scope > .message").text_content() == wire_body
                    before_reload[kind] = wire_body
                    _contents(kind, result, wire, wire_body, receipt, failures)
                for feed in (_FEED, _MAIN):
                    shown = page.locator(feed).text_content()
                    if _SILENT in shown or _TAIL in shown:
                        failures.append(f"live: non-preview text reached {feed}")
                page.reload(wait_until="domcontentloaded")
                _open_project(page)
                history = _history(page, url, chat_id)
                main = _history(page, url, 1)
                assert sum(entry.get("system_type") == "cancel_receipt" for entry in history) == len(_CASES)
                assert not any(entry.get("system_type") == "cancel_receipt" for entry in main)
                for kind, result in _CASES:
                    wire = emitted[kind]
                    address, tid = wire["row_address"], wire["task_id"]
                    [persisted] = [entry for entry in history if entry.get("row_address") == address or entry.get("task_id") == tid]
                    assert not any(entry.get("row_address") == address or entry.get("task_id") == tid for entry in main)
                    assert (persisted["row_address"], persisted["task_id"], persisted["role"],
                            persisted["system_type"], persisted["text"]) == (
                        address, tid, wire["role"], wire["system_type"], wire["content"])
                    row = _capture(page, out, seen, kind, "reloaded", wire, view, failures)
                    assert persisted["history_id"] and row.get_attribute("data-history-id") == persisted["history_id"]
                    facts[kind]["history_id"] = persisted["history_id"]
                    assert row.locator(":scope > .message").text_content() == before_reload[kind]
                    stored = load_task_result(root, wire["task_id"], strict=True)
                    assert (stored["result"], stored["status"]) == (result, STATUS_COMPLETED)
                replayed = json.dumps([history, main])
                shown = page.locator(_FEED).text_content() + page.locator(_MAIN).text_content()
                if any(marker in shown or marker in replayed for marker in (_SILENT, _TAIL)):
                    failures.append("reloaded: non-preview text reached Project or Main history")
                long_detail = page.request.get(f'{url}/api/tasks/{emitted["long"]["task_id"]}')
                assert long_detail.ok and long_detail.json()["result"] == _LONG
                _assert_receipt_counts(page, emitted)
                assert not errors.unexpected() and not unexpected_console_errors(console, failed_loads)
            except Exception:
                _snap(page, out, "incomplete.png")
                raise
            finally:
                context.close()
                browser.close()
    finally:
        (out / "checkpoints.json").write_text(json.dumps({"views": seen, "delivery": facts, "failures": failures},
                                                         ensure_ascii=False, indent=2), encoding="utf-8")
    assert len(seen) == 8 and not failures, failures
