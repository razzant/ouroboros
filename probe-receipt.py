"""One-shot Linux witness: read a Stop receipt live and after a page reload.

Copy this file unchanged to tests/test_boot_receipt_browser.py in the disposable
checkout. Use the repository's safe UI test fixture. All rows and result bytes
are synthetic. The native cascade, outbox, sender, history HTTP and UI are real.
The test orders browser history reads around injection of the captured native
frame; it never replaces a response. Reload reads through the normal client.
The visible results are seeded as owner turns born in the Project. The silent
result is a local scheduled work taking the ordinary silent-finish path.
"""
from __future__ import annotations

import hashlib
import json
import struct
import sys

import pytest

from ouroboros import cancel_intents, dialogue_store
from ouroboros.chat_references import projection_fields
from ouroboros.project_dialogue import build_owner_message_ref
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
    _SETTLE_TWO_FRAMES,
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
_RECEIPT_TYPE = "cancel_receipt"
_RECEIPT = f'[data-system-type="{_RECEIPT_TYPE}"]'
_ANCHOR = "Check the saved report before clearing the temporary files."
_LONG_PROMPT = "Describe the full field audit, including the last cabinet."
_MAIN_ANCHOR = "Keep the delivery check in its original room."
_PREVIEW_LIMIT = 3500  # Independently pin how much of the completed answer reaches the feed.
_SILENT = "Internal-only marker: violet-birch-twenty-eight."
_TAIL = "Hidden by the preview boundary: blue-slate-forty-seven."
_WHOLE = "    Two sample folders were checked. The report is ready.\t \n "
_LONG_HEAD = "The field audit is complete. The archive is ready for the next shift."
_LONG_END = "The north cabinet is the last entry in this preview."
_LONG_PREFIX = ("    " + _LONG_HEAD + "\n\n" + "The café register and the sample inventory agree. " * 90)
_LONG = _LONG_PREFIX[:_PREVIEW_LIMIT - len(_LONG_END) - 2] + "\n\n" + _LONG_END + _TAIL
_CASES = (("whole", _WHOLE), ("long", _LONG), ("silent", _SILENT))


def _seed_project(root):
    room = create_project(root, _PROJECT, name="Field audit")
    chat_id = room["chat_id"]
    dialogue_store.append(root, "chat", {"ts": utc_now_iso(), "chat_id": 1,
                                        "direction": "in", "text": _MAIN_ANCHOR})
    # Bind before history reads its first cursor. A direct turn starts from a
    # real Project-row identity, so the ordinary Main mirror has no Main ingress.
    for kind, result in _CASES:
        tid = f"sample-{kind}"
        if kind == "silent":
            origin = {"absent": "system"}
            facts = {"wake_silent": True, "metadata": {"schedule_occurrence": {
                "schedule_id": "field-audit-local", "token": "field-audit-first-run",
            }}}
        else:
            prompt = _ANCHOR if kind == "whole" else _LONG_PROMPT
            cmid, ts = f"request-{tid}", utc_now_iso()
            dialogue_store.append(root, "chat", {"ts": ts, "chat_id": chat_id, "direction": "in",
                                                "text": prompt, "client_message_id": cmid})
            ref = build_owner_message_ref(chat_id=chat_id, client_message_id=cmid, ts=ts, text=prompt)
            origin = {"ref": ref, "text": prompt}
            facts = {"_is_direct_chat": True, "origin_message_ref": ref, "origin_message_text": prompt}
        bind_task_to_project(root, tid, _PROJECT, chat_id, origin=origin)
        write_task_result(root, tid, STATUS_COMPLETED, result=result, chat_id=chat_id,
                          project_id=_PROJECT, root_task_id=tid, delegation_role="root",
                          terminal_origin="model_final", **facts)


def _produce_and_replay(qenv, root, chat_id, kind, result, patch):
    """Drive the native Stop settle/replay and simulate loss of only the original enqueue."""
    td, sender = terminal_delivery, events_chat_delivery
    tid = f"sample-{kind}"
    source = load_task_result(root, tid, strict=True)
    assert (source["status"], source["result"]) == (STATUS_COMPLETED, result)
    intent = cancel_intents.request_cancel(root, tid, source="owner", reason="Stop the check",
                                           scope=cancel_intents.SCOPE_CASCADE, allow_settled_target=True)
    did = f"cascade:{tid}:{intent['request_id']}"
    host, frames = local_answer_host(root, patch)
    patch.setattr(qenv.q, "DRIVE_ROOT", root)
    patch.setattr(qenv.q, "cancel_task_by_id", qenv.tl.cancel_task_by_id)
    patch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0)
    assert qenv.tl.drive_cancel_intent_scope(tid) == qenv.tl.CANCEL_CANCELLED
    assert cancel_intents.active_intent(root, tid, strict=True) is None
    [owed] = [row for row in td.pending_deliveries(root, strict=True) if row["delivery_id"] == did]
    original = host.EVENT_Q.get_nowait()
    assert (original["type"], original["delivery_id"], original["text"]) == ("send_message", did, owed["text"])
    host.EVENT_Q.release_delivery(did)
    assert host.EVENT_Q.empty() and not frames
    assert not [row for row in chat_rows(root) if row.get("delivery_id") == did]
    assert td.replay_pending_deliveries(root, event_queue=host.EVENT_Q) == [did]
    replay = host.EVENT_Q.get_nowait()
    assert replay["_delivery_replay"] is True and replay["delivery_id"] == did and replay["text"] == owed["text"]
    assert sender._handle_send_message(replay, host)
    host.EVENT_Q.release_delivery(did)
    [wire] = [frame for frame in frames if frame.get("type") == "chat"]
    assert (wire["content"], wire["delivery_id"]) == (owed["text"], did)
    assert wire["chat_id"] == chat_id and wire.get("project_thread") is True
    assert td.already_delivered(root, did)
    receipt = load_task_result(root, tid, strict=True)["cancel_receipt"]
    assert (receipt["delivery_id"], receipt["delivered_chat_id"]) == (did, chat_id)
    # A late buffered original must hit the durable, not in-memory, dedupe path.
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


# Hold *new calls* at browser fetch while one native frame is produced. Finish
# earlier calls before the write, then release the queue unchanged after the
# live and duplicate observations. This neither mocks history nor moves the
# native sender's durable append after broadcast.
_HISTORY_WITNESS = r"""() => {
    let openGate, gate = null;
    const nativeFetch = window.fetch.bind(window);
    const watch = window.__receiptHistory = {
        entries: [], inFlight: 0,
        hold() {
            if (gate) throw new Error('History gate already held');
            gate = new Promise(resolve => { openGate = resolve; });
        },
        release() {
            if (!gate) throw new Error('History gate not held');
            gate = null;
            openGate();
        },
    };
    window.fetch = async (input, init) => {
        const raw = typeof input === 'string' || input instanceof URL ? input : input.url;
        const url = new URL(raw, location.href);
        if (url.origin !== location.origin || url.pathname !== '/api/chat/history') return nativeFetch(input, init);
        const q = url.searchParams;
        const entry = {room: q.get('chat_id') || '1', mode: q.get('mode'), reason: q.get('reason'),
            decision: q.get('decision'), cursor: q.has('cursor'), held: Boolean(gate)};
        watch.entries.push(entry);
        if (gate) await gate;
        watch.inFlight++;
        try {
            const response = await nativeFetch(input, init);
            entry.status = response.status;
            const json = response.json.bind(response);
            response.json = async () => {
                try {
                    const body = await json();
                    if (!response.ok) {
                        entry.reason_code = body?.reason_code;
                        entry.detail = body?.detail;
                        entry.stream = body?.stream;
                    }
                    return body;
                } catch (error) {
                    entry.failure = error.name;
                    throw error;
                } finally { watch.inFlight--; }
            };
            return response;
        } catch (error) {
            entry.failure = error.name;
            watch.inFlight--;
            throw error;
        }
    };
}"""
_HISTORY_IDLE = "() => window.__receiptHistory.inFlight === 0"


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
    page.wait_for_function(_HISTORY_IDLE, timeout=10_000)
    page.evaluate(_SETTLE_TWO_FRAMES)


def _history(page, url, chat_id):
    res = page.request.get(f"{url}/api/chat/history", params={"chat_id": chat_id}, timeout=10_000)
    assert res.ok, (res.status, res.text())
    return res.json()["messages"]


def _address_bubbles(page, address, feed=_FEED):
    return page.locator(f'{feed} .chat-bubble[data-row-address="{address}"]')


def _receipt_bubble(page, address, task_id, feed=_FEED):
    return page.locator(f'{feed} .chat-bubble{_RECEIPT}[data-row-address="{address}"][data-task-id="{task_id}"]')


def _assert_main_history(main, wires):
    assert [row.get("text") for row in main if row.get("role") == "user"] == [_MAIN_ANCHOR]
    addresses = {wire["row_address"] for wire in wires.values()}
    task_ids = {f"sample-{kind}" for kind, _ in _CASES}
    assert not any(row.get("system_type") == _RECEIPT_TYPE or row.get("row_address") in addresses for row in main)
    # A host lifecycle summary may refer to the same task; the completion
    # mirror or any other message from these Project-only works may not.
    assert not [row for row in main if row.get("system_type") != "task_summary" and (
        row.get("task_id") in task_ids
        or row.get("delivery_id") in {f"project-completion:{tid}" for tid in task_ids}
    )]
    assert not any(marker in json.dumps(main, ensure_ascii=False)
                   for marker in (_WHOLE.strip(), _LONG_HEAD, _LONG_END, _SILENT, _TAIL))


def _assert_history(page, url, chat_id, wires):
    project, main = _history(page, url, chat_id), _history(page, url, 1)
    assert [row.get("text") for row in project if row.get("role") == "user"] == [_ANCHOR, _LONG_PROMPT]
    _assert_main_history(main, wires)
    expected = [(wire["row_address"], wire["task_id"]) for wire in wires.values()]
    assert [(r.get("row_address"), r.get("task_id")) for r in project if r.get("system_type") == _RECEIPT_TYPE] == expected
    assert not any(marker in json.dumps(project, ensure_ascii=False) for marker in (_SILENT, _TAIL))
    by_kind = {}
    for kind, wire in wires.items():
        address, tid = wire["row_address"], wire["task_id"]
        [row] = [r for r in project if r.get("system_type") == _RECEIPT_TYPE
                 and r.get("row_address") == address and r.get("task_id") == tid]
        assert sum(r.get("row_address") == address for r in project) == 1
        assert (row["role"], row["text"]) == ("system", wire["content"])
        assert row["history_id"]
        by_kind[kind] = row
    return by_kind


def _assert_receipt_order(page, wires):
    expected = [(w["row_address"], w["task_id"]) for w in wires.values()]
    order = page.locator(_FEED).evaluate("""(feed, anchor) => [...feed.children].flatMap(row => {
        if (row.dataset.systemType === 'cancel_receipt') return [[row.dataset.rowAddress, row.dataset.taskId]];
        if (row.classList.contains('user') && row.querySelector(':scope > .message')?.textContent === anchor) {
            return [[anchor, null]];
        }
        return [];
    })""", _ANCHOR)
    assert order == [[_ANCHOR, None], *map(list, expected)], (order, expected)
    assert page.locator(f'{_FEED} {_RECEIPT}').count() == len(expected)
    assert page.locator(f'{_MAIN} {_RECEIPT}').count() == 0
    for address, tid in expected:
        assert _address_bubbles(page, address).count() == _receipt_bubble(page, address, tid).count() == 1, (address, tid)
        assert _address_bubbles(page, address, _MAIN).count() == 0, (address, tid)


def _notice(kind, result):
    if kind == "silent":
        return "(its output stays in the task details)"
    if kind == "whole":
        return "[nothing omitted; this is the completed answer]"
    return f"[{len(result) - _PREVIEW_LIMIT} chars omitted from this preview; the full answer is in the task result]"


def _contents(kind, result, wire, receipt):
    head, separator, remainder = wire["content"].partition("\n\n")
    assert separator and "completed before the stop (result preserved)" in head
    notice = _notice(kind, result)
    if kind == "silent":
        assert "Its completed result is preserved below." not in head
        preview = notice
    else:
        assert "Its completed result is preserved below." in head
        preview = result[:_PREVIEW_LIMIT] + "\n\n" + notice
    assert remainder.startswith(preview + "\n\nFiles rescued:"), (kind, remainder)
    assert (wire["role"], wire.get("system_type")) == ("system", "cancel_receipt")
    assert receipt["settled_status"] == "completed"
    assert receipt["preview_omitted_chars"] == max(0, len(result) - _PREVIEW_LIMIT)
    assert receipt["salvage"] == {"path": "", "preserved": False}
    assert hashlib.sha256(result.encode("utf-8")).hexdigest() not in wire["content"]
    assert not any(marker in json.dumps(wire) for marker in (_SILENT, _TAIL))


# Measure ink-bearing ranges, excluding hanging whitespace. The Project header
# is outside the chat instance. Its tint and the composer edge can paint over
# text even when hit testing sees through them. Scroll only the real feed.
_MEASURE = r"""async (bubble, { cue, scroll }) => {
    const feed = bubble.closest('.chat-messages'), panel = feed?.closest('.chat-instance-panel');
    const project = panel?.closest('.project-panel');
    const sender = bubble.querySelector(':scope > .sender'), body = bubble.querySelector(':scope > .message');
    const header = project?.querySelector(':scope > .project-panel-bar');
    const input = panel?.querySelector(':scope > .chat-input-area');
    const toolbar = input?.querySelector('.chat-toolbar-row'), field = input?.querySelector('.chat-field');
    if (!feed || !sender || !body || !header || !toolbar || !field) {
        throw new Error('Native receipt, Project bar or composer is missing');
    }
    const tint = host => host.querySelector(':scope > .room-edge[data-edge="tint"]');
    await document.fonts.ready;
    const paint = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
    const normalize = value => value.replace(/\s+/g, ' ').trim();
    const box = r => [r.left, r.top, r.right, r.bottom];
    function words(element) {
        const range = document.createRange(), walker = document.createTreeWalker(element, NodeFilter.SHOW_TEXT);
        let offset = 0;
        const groups = [];
        for (let node = walker.nextNode(); node; node = walker.nextNode()) {
            for (const word of node.data.matchAll(/\S+/gu)) {
                range.setStart(node, word.index);
                range.setEnd(node, word.index + word[0].length);
                const rects = [...range.getClientRects()].filter(r => r.width > 0 && r.height > 0);
                groups.push({start: offset + word.index, rects, element});
            }
            offset += node.length;
        }
        return groups;
    }
    function measure() {
        const bodyWords = words(body), name = words(sender), text = body.textContent;
        const start = cue.at ? text.indexOf(cue.at) : 0;
        const cuePresent = !cue.at || (start >= 0 && start === text.lastIndexOf(cue.at));
        const cut = cue.at ? start + (cue.through ? cue.at.length : 0) : text.length;
        const split = bodyWords.filter(w => w.start < cut).length;
        const [first, last] = cue.tail ? [split, bodyWords.length] : [0, split];
        const includeName = !cue.tail;
        const selected = [...(includeName ? name : []), ...bodyWords.slice(first, last)];
        const viewport = feed.getBoundingClientRect(), bodyBox = body.getBoundingClientRect();
        const projectBox = project.getBoundingClientRect(), headerBox = header.getBoundingClientRect();
        const toolbarBox = toolbar.getBoundingClientRect(), fieldBox = field.getBoundingClientRect();
        const headerTint = tint(header)?.getBoundingClientRect(), inputTint = tint(input)?.getBoundingClientRect();
        const rowBox = bubble.getBoundingClientRect();
        const left = Math.max(0, viewport.left, rowBox.left, projectBox.left);
        const right = Math.min(innerWidth, viewport.right, rowBox.right, projectBox.right);
        const top = Math.max(0, viewport.top, projectBox.top, headerBox.bottom, headerTint?.bottom ?? 0);
        // The folded row can be zero-height; in that case the input's tint
        // and field still define its occlusion. ↓ latest can sit above this
        // band in a narrow composer; each ink rect must also pass hit testing.
        const bottom = Math.min(innerHeight, viewport.bottom, projectBox.bottom,
            fieldBox.top, toolbarBox.height ? toolbarBox.top : Infinity, inputTint?.top ?? Infinity);
        const horizontal = bodyWords.length > 0 && bodyWords.every(w => w.rects.length && w.rects.every(r =>
            r.left >= Math.max(left, bodyBox.left) - 1 && r.right <= Math.min(right, bodyBox.right) + 1));
        const withinBody = bodyWords.length > 0 && bodyWords.every(w => w.rects.length && w.rects.every(r =>
            r.top >= Math.max(bodyBox.top, rowBox.top) - 1 && r.bottom <= Math.min(bodyBox.bottom, rowBox.bottom) + 1));
        const rects = selected.flatMap(w => w.rects);
        const cueBox = rects.length ? [Math.min(...rects.map(r => r.left)), Math.min(...rects.map(r => r.top)),
            Math.max(...rects.map(r => r.right)), Math.max(...rects.map(r => r.bottom))] : null;
        const inClearBand = r => r.left >= left - 1 && r.right <= right + 1 && r.top >= top - 1 && r.bottom <= bottom + 1;
        const uncovered = (r, el) => [0.2, 0.5, 0.8].every(fraction => {
            const hit = document.elementFromPoint(r.left + r.width * fraction, (r.top + r.bottom) / 2);
            return hit !== null && el.contains(hit);
        });
        const chromePresent = headerBox.width > 0 && headerBox.height > 0 && fieldBox.height > 0 && bottom > top;
        const cueVisible = chromePresent && cuePresent && first < last && (!includeName || name.length > 0)
            && !!cueBox && selected.every(w => w.rects.length && w.rects.every(r =>
            inClearBand(r) && uncovered(r, w.element)));
        return {css: [innerWidth, innerHeight], dpr: devicePixelRatio, topLevel: bubble.parentElement === feed,
            role: bubble.className, sender: sender.textContent, text, visibleText: normalize(body.innerText),
            type: bubble.dataset.systemType, task: bubble.dataset.taskId, address: bubble.dataset.rowAddress,
            fontPx: parseFloat(getComputedStyle(body).fontSize), senderPx: parseFloat(getComputedStyle(sender).fontSize),
            ink: getComputedStyle(body).color, senderInk: getComputedStyle(sender).color,
            background: getComputedStyle(bubble).backgroundColor,
            overflow: [feed, bubble, body].map(el => el.scrollWidth - el.clientWidth),
            verticalOverflow: [bubble, body].map(el => el.scrollHeight - el.clientHeight),
            horizontal, withinBody, cuePresent, cueVisible, cueBox, clearBand: [left, top, right, bottom],
            bodySpan: [first, last], bodyWordCount: bodyWords.length, includesSender: includeName,
            chrome: { layout: document.documentElement.dataset.layout, project: box(projectBox),
                header: box(headerBox), toolbar: box(toolbarBox), field: box(fieldBox),
                headerTint: headerTint ? box(headerTint) : null, inputTint: inputTint ? box(inputTint) : null },
            bounds: box(rowBox), scrollTop: feed.scrollTop};
    }
    let reading = measure();
    if (scroll) {
        for (let pass = 0; pass < 5; pass++) {
            if (!reading.cueBox || !reading.cuePresent) break;
            if (!reading.cueVisible) {
                const delta = (reading.cueBox[1] + reading.cueBox[3] - reading.clearBand[1] - reading.clearBand[3]) / 2;
                feed.scrollTo({ top: feed.scrollTop + delta, behavior: 'instant' });
            }
            await paint();
            const next = measure();
            const steady = reading.cueVisible && next.cueVisible && next.cueBox.every((v, i) => Math.abs(v - reading.cueBox[i]) <= 1);
            reading = next;
            if (steady) break;
        }
    }
    return reading;
}"""


def _snap(page, out, file):
    # Do not finish app animations as a side effect of taking evidence.
    png = page.screenshot(path=str(out / file), scale="device")
    return list(struct.unpack(">II", png[16:24]))


def _pixels_match(pixels, physical):
    return all(abs(got - want) <= 1 for got, want in zip(pixels, physical, strict=True))


def _capture(page, out, seen, kind, phase, wire, view, failures):
    from playwright.sync_api import expect

    css, dpr, physical = view
    row = _receipt_bubble(page, wire["row_address"], wire["task_id"])
    expect(row).to_have_count(1, timeout=10_000)
    expect(row).to_be_visible()
    if kind == "whole":
        marker = _notice(kind, _WHOLE)
        cues = (("head", {"at": marker}), ("tail", {"at": marker, "tail": True}))
    elif kind == "long":
        cues = (("head", {"at": _LONG_HEAD, "through": True}), ("tail", {"at": _LONG_END, "tail": True}))
    else:
        cues = (("head", {}),)
    spans = []
    for part, cue in cues:
        image = f"{phase}-{kind}-{part}.png"
        before = row.evaluate(_MEASURE, {"cue": cue, "scroll": True})
        pixels = _snap(page, out, image)
        geometry = row.evaluate(_MEASURE, {"cue": cue, "scroll": False})
        stable = bool(before["cueBox"] and geometry["cueBox"] and before["bodySpan"] == geometry["bodySpan"]
                      and all(abs(a - b) <= 1 for key in ("cueBox", "clearBand")
                              for a, b in zip(before[key], geometry[key], strict=True)))
        seen.append({"phase": phase, "kind": kind, "image": image, "pixels": pixels, **geometry,
                     "cueBeforeCapture": before["cueBox"], "cueVisibleBeforeCapture": before["cueVisible"],
                     "captureStable": stable})
        classes = set(geometry["role"].split())
        project_left, _, project_right, _ = geometry["chrome"]["project"]
        spans.append((geometry["bodySpan"], geometry["bodyWordCount"]))
        checks = {
            "scale": geometry["css"] == list(css) and abs(geometry["dpr"] - dpr) < 0.02 and _pixels_match(pixels, physical),
            "narrow Project at 110%": dpr != 1.1 or (geometry["chrome"]["layout"] == "docked"
                                                    and 0 < project_right - project_left < min(460, css[0] / 2)),
            "fit": max(geometry["overflow"]) <= 2 and max(geometry["verticalOverflow"]) <= 2
                   and geometry["horizontal"] and geometry["withinBody"],
            "visible cue": geometry["cuePresent"] and before["cueVisible"] and geometry["cueVisible"] and stable,
            "type size": geometry["fontPx"] >= 16 and geometry["senderPx"] == 12,
            "identity and voice": (geometry["address"], geometry["task"], geometry["type"], geometry["sender"])
                                  == (wire["row_address"], wire["task_id"], "cancel_receipt", "System")
                                  and "system" in classes and not classes & {"user", "assistant"} and geometry["topLevel"],
            "text": geometry["text"] == wire["content"]
                    and geometry["visibleText"] == " ".join(wire["content"].split()),
        }
        failures.extend(f"{phase}/{kind}/{part}: {name}" for name, passed in checks.items() if not passed)
    if kind == "whole":
        ([first, split], count), ([tail, last], total) = spans
        if not (first == 0 < split == tail < last == count == total):
            failures.append(f"{phase}/whole: head and tail did not cover the whole receipt: {spans}")


def _assert_unpublished_text(page, phase, failures):
    project = " ".join(page.locator(_FEED).text_content().split())
    main = " ".join(page.locator(_MAIN).text_content().split())
    if any(marker in project or marker in main for marker in (_SILENT, _TAIL)):
        failures.append(f"{phase}: non-preview text reached a feed")
    if any(marker in main for marker in (_WHOLE.strip(), _LONG_HEAD, _LONG_END)):
        failures.append(f"{phase}: Project answer text reached Main")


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
    chat_id = get_project(root, _PROJECT, strict=True)["chat_id"]
    css, dpr, physical = view
    out = diagnostic_directory(tmp_path / "boot-receipt", "boot-receipt", publish=True) / engine / theme / device
    out.mkdir(parents=True, exist_ok=True)
    seen, failures, facts, emitted, traffic = [], [], {}, {}, {}
    try:
        with sync_playwright() as pw:
            browser = getattr(pw, engine).launch()
            context = browser.new_context(viewport={"width": css[0], "height": css[1]}, device_scale_factor=dpr,
                                          has_touch=device == "phone", color_scheme=theme, locale="en-US")
            page = None
            errors, console, failed_loads = PageErrors(None, engine), [], []
            try:
                page = context.new_page()
                errors.watch(page)
                console = record_console_errors(page, page_errors=False)
                failed_loads = record_failed_loads(page)
                page.add_init_script(f"({_CAPTURE_TEST_SOCKET})(); ({_OBSERVE_STATE_READS})(); ({_HISTORY_WITNESS})();")
                page.goto(url, wait_until="domcontentloaded")
                expect(page.locator("html")).to_have_attribute("data-theme", theme)
                expect(page.locator(_MAIN).get_by_text(_MAIN_ANCHOR, exact=True)).to_be_visible()
                _open_project(page)
                _assert_receipt_order(page, emitted)
                _assert_history(page, url, chat_id, emitted)
                assert not any(row.get("type") == _RECEIPT_TYPE for row in chat_rows(root))
                if not _pixels_match(_snap(page, out, "before-arrival.png"), physical):
                    failures.append("before-arrival: physical viewport")
                for kind, result in _CASES:
                    page.evaluate("() => window.__receiptHistory.hold()")
                    try:
                        page.wait_for_function(_HISTORY_IDLE, timeout=10_000)
                        page.evaluate(_SETTLE_TWO_FRAMES)
                        _assert_receipt_order(page, emitted)
                        with monkeypatch.context() as patch:
                            wire, saved, receipt = _produce_and_replay(qenv, root, chat_id, kind, result, patch)
                        address, tid = wire["row_address"], wire["task_id"]
                        facts[kind] = {"delivery_id": wire["delivery_id"], "row_address": address, "task_id": tid,
                                       "room": wire["chat_id"], "store_type": saved["type"],
                                       "preview_omitted": receipt["preview_omitted_chars"],
                                       "actual_placed_room": receipt["delivered_chat_id"], "durable_rows_after_duplicate": 1}
                        try:
                            _contents(kind, result, wire, receipt)
                        except AssertionError as exc:
                            failures.append(f"{kind}: Stop receipt content contract: {exc}")
                        _assert_receipt_order(page, emitted)
                        assert not _address_bubbles(page, address).count(), (
                            "receipt already painted with pre-write history drained and new reads held", kind)
                        _emit_ws_frame(page, wire)
                        row = _receipt_bubble(page, address, tid)
                        expect(row).to_be_visible(timeout=10_000)
                        emitted[kind] = wire
                        _assert_receipt_order(page, emitted)
                        assert row.locator(":scope > .message").text_content() == wire["content"]
                        _emit_ws_frame(page, wire)
                        _assert_receipt_order(page, emitted)
                        assert row.locator(":scope > .message").text_content() == wire["content"]
                        _capture(page, out, seen, kind, "live", wire, view, failures)
                        _assert_receipt_order(page, emitted)
                    finally:
                        page.evaluate("() => window.__receiptHistory.release()")
                _assert_unpublished_text(page, "live", failures)
                page.wait_for_function(_HISTORY_IDLE, timeout=10_000)
                page.evaluate(_SETTLE_TWO_FRAMES)
                _assert_receipt_order(page, emitted)
                traffic["live_history"] = page.evaluate("() => window.__receiptHistory.entries")
                live = _assert_history(page, url, chat_id, emitted)
                page.reload(wait_until="domcontentloaded")
                expect(page.locator("html")).to_have_attribute("data-theme", theme)
                _open_project(page)
                reloaded = _assert_history(page, url, chat_id, emitted)
                _assert_receipt_order(page, emitted)
                saved = chat_rows(root)
                for kind, result in _CASES:
                    wire = emitted[kind]
                    address, tid = wire["row_address"], wire["task_id"]
                    history_id = reloaded[kind]["history_id"]
                    assert history_id == live[kind]["history_id"]
                    assert _receipt_bubble(page, address, tid).get_attribute("data-history-id") == history_id
                    # A lifecycle summary is expected to share this task ID.
                    [summary] = [row for row in saved if row.get("type") == "task_summary"
                                 and row.get("summary_id") == f"task-terminal:{tid}"]
                    assert (summary["chat_id"], summary["task_id"]) == (chat_id, tid)
                    summary_address = projection_fields(summary)["row_address"]
                    assert summary_address.startswith(f"row:{chat_id}@") and summary_address != address
                    facts[kind].update(history_id=history_id, neighboring_summary_address=summary_address)
                    _capture(page, out, seen, kind, "reloaded", wire, view, failures)
                    stored = load_task_result(root, tid, strict=True)
                    assert (stored["result"], stored["status"]) == (result, STATUS_COMPLETED)
                    detail = page.request.get(f'{url}/api/tasks/{tid}')
                    assert detail.ok and detail.json()["result"] == result, (kind, detail.status)
                _assert_unpublished_text(page, "reloaded", failures)
                _assert_receipt_order(page, emitted)
                page.wait_for_function(_HISTORY_IDLE, timeout=10_000)
                failures.extend(errors.unexpected())
                failures.extend(unexpected_console_errors(console, failed_loads))
                failures.extend(f"HTTP {status} {path}" for path, status in failed_loads if path == '/api/chat/history')
            except Exception as exc:
                failures.append(f"{type(exc).__name__}: {exc}")
                if page is not None:
                    try:
                        _snap(page, out, "incomplete.png")
                    except Exception as capture_error:
                        failures.append(f"Incomplete capture: {type(capture_error).__name__}: {capture_error}")
                raise
            finally:
                if page is not None:
                    try:
                        traffic["last_document_history"] = page.evaluate("() => window.__receiptHistory?.entries ?? []")
                    except Exception as read_error:
                        failures.append(f"History evidence read: {type(read_error).__name__}: {read_error}")
                traffic.update(console=console, page_errors=errors.report(), http_failures=failed_loads)
                context.close()
                browser.close()
    finally:
        (out / "checkpoints.json").write_text(json.dumps({"views": seen, "delivery": facts, "failures": failures,
                                                         "traffic": traffic}, ensure_ascii=False, indent=2), encoding="utf-8")
    assert [(v["phase"], v["image"]) for v in seen] == [
        (phase, f"{phase}-{kind}-{part}.png") for phase in ("live", "reloaded")
        for kind, parts in (("whole", ("head", "tail")), ("long", ("head", "tail")), ("silent", ("head",)))
        for part in parts
    ] and not failures, failures
