"""Saved task material through the real SPA Files row and artifact gateway.

The bridge, terminal receipt, history, detail and download handlers are real; all
work and model outputs are synthetic. No server runtime, provider or controls run.
"""
from __future__ import annotations

import json
import os
import re
import zipfile
from collections import deque
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

import pytest

from tests import test_subscription_setup_browser as setup
from tests.test_human_rows_browser import ROOM, _host, _push, _serve_history
from tests.test_sidebar_activity_browser import FRAMES, activity, mount_sidebar

subscription_ui = setup.subscription_ui
pytestmark = [pytest.mark.ui_browser]


def _files_ui(ui, root, monkeypatch, theme, task_id, *, viewport=(1100, 750)):
    from supervisor import events_chat_delivery, message_bus
    from tests.test_owner_stop_retained_work import _client

    page = ui["page"]
    _bridge, frames = _host(root, monkeypatch)
    monkeypatch.setattr(events_chat_delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    client = _client(root)
    ui["backend"]["task_gateway"] = client  # downloads use the fixture's HTTP server and real handler
    _serve_history(page, root, setup.PREVIEW_SCOPE)

    def task_response(route):
        url = urlsplit(route.request.url)
        if "/artifacts/" in url.path:
            route.continue_()  # the browser really downloads the gateway's response
            return
        response = client.get(url.path + ("?" + url.query if url.query else ""))
        route.fulfill(status=response.status_code, headers=dict(response.headers), body=response.content)

    page.route("**/api/tasks/**", task_response)
    width, height = viewport
    mounted = mount_sidebar(ui, width, theme, True, ROOM, [activity(task_id)])
    page.set_viewport_size({"width": width, "height": height})
    sender = SimpleNamespace(DRIVE_ROOT=root, task_registry={}, RUNNING={},
                             send_with_budget=message_bus.send_with_budget, append_jsonl=lambda *_a: None,
                             load_state=lambda: {"owner_chat_id": 1})
    return mounted, frames, sender, client


def _open_files(page, task_id):
    from playwright.sync_api import expect

    card = page.locator(f'.chat-live-card[data-task-id="{task_id}"]')
    card.wait_for()
    if card.get_attribute("data-expanded") != "1":
        card.locator(":scope > [data-live-summary-button] [data-live-disclosure]").click()
    expect(card).to_have_attribute("data-expanded", "1")
    # Files is not another disclosure. Its body becomes available on the card's Details.
    files = card.locator(":scope > [data-live-timeline] > [data-result-files]")
    expect(files).to_be_visible()
    return files


_FILES_GEOMETRY = """async (target, [place, hiddenLabel, exportName]) => {
    const timeline = target.closest('[data-live-timeline]'), feed = timeline.closest('#chat-messages');
    const {readBand} = await import('/modules/project_read_state.js');
    const room = feed.closest('#page-chat');
    const band = () => readBand(feed, room.querySelector('.chat-page-header'), room.querySelector('#chat-input-area'));
    const px = value => parseFloat(value) || 0;
    const port = node => {
        const rect = node.getBoundingClientRect();
        // Client/offset sizes are in layout CSS pixels, DOMRect is in viewport pixels at 110%.
        const sx = rect.width / (node.offsetWidth || 1), sy = rect.height / (node.offsetHeight || 1);
        const left = rect.left + node.clientLeft * sx, top = rect.top + node.clientTop * sy;
        return {left, top, right: left + node.clientWidth * sx, bottom: top + node.clientHeight * sy, sy};
    };
    const scroller = node => {
        const css = getComputedStyle(node), box = port(node), rect = node.getBoundingClientRect();
        const mask = css.maskImage || css.webkitMaskImage || 'none';
        const above = node.hasAttribute('data-scroll-above'), below = node.hasAttribute('data-scroll-below');
        const token = name => px(css.getPropertyValue('--scroll-fade-' + name));
        const inset = above ? Math.min(node.offsetHeight, token('top-clear')) : 0;
        const depth = Math.min(token('edge'), (node.offsetHeight - inset) * token('limit')) * box.sy;
        // The gradient is drawn on the border box, not the scrollport. At a settled edge
        // the corresponding fade is absent. Focus can also turn the computed mask off.
        return {box, mask, above, below, scroll: node.scrollTop, max: node.scrollHeight - node.clientHeight,
            fadeTop: mask !== 'none' && above ? rect.top + inset * box.sy + depth : null,
            fadeBottom: mask !== 'none' && below ? rect.bottom - depth : null};
    };
    const snapshot = () => ({target: target.getBoundingClientRect().toJSON(), band: band(),
        timeline: scroller(timeline), feed: scroller(feed),
        order: [timeline, feed].map(box => [...box.children].map(node => ({key: node.dataset.liveLineKey
            || node.dataset.historyId || node.dataset.taskId || node.className, top: node.getBoundingClientRect().top})))});
    if (place) {
        // This is download coverage, not a wheel-gesture test. Center the same target in each
        // actual scrollport in turn. Clamping can leave it at an end without a fade on that side.
        const center = (node, pane) => {
            const {top, bottom} = target.getBoundingClientRect();
            node.scrollTo({top: node.scrollTop + (top + bottom - pane.top - pane.bottom) / (2 * port(node).sy),
                behavior: 'instant'});
        };
        const before = snapshot();
        center(timeline, port(timeline));
        await new Promise(requestAnimationFrame);
        center(feed, band());
        await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
        return {before, after: snapshot()};
    }

    // One layout sample: the clip, live fades, hit testing and all ink use the same coordinates.
    const current = snapshot();
    const clip = {left: 0, top: Math.max(0, current.band.top), right: innerWidth,
        bottom: Math.min(innerHeight, current.band.bottom)};
    for (let node = target.parentElement; node && node !== document.documentElement; node = node.parentElement) {
        const css = getComputedStyle(node), box = port(node);
        if (css.overflowX !== 'visible') {
            clip.left = Math.max(clip.left, box.left);
            clip.right = Math.min(clip.right, box.right);
        }
        if (css.overflowY !== 'visible') {
            clip.top = Math.max(clip.top, box.top);
            clip.bottom = Math.min(clip.bottom, box.bottom);
        }
    }
    const faded = rect => [current.timeline, current.feed].some(({fadeTop, fadeBottom}) =>
        (fadeTop !== null && rect.top < fadeTop - .5) || (fadeBottom !== null && rect.bottom > fadeBottom + .5));
    const inspect = (node, text = true) => {
        if (!node || getComputedStyle(node).visibility !== 'visible') return [];
        const range = document.createRange();
        range.selectNodeContents(node);
        const rects = text ? [...range.getClientRects()].filter(r => r.width && r.height) : [node.getBoundingClientRect()];
        return rects.map(rect => {
            const l = Math.max(rect.left, clip.left), t = Math.max(rect.top, clip.top);
            const w = Math.max(0, Math.min(rect.right, clip.right) - l);
            const h = Math.max(0, Math.min(rect.bottom, clip.bottom) - t);
            const ratio = rect.width && rect.height ? w * h / (rect.width * rect.height) : 0;
            const points = text ? [[.1, .5], [.5, .5], [.9, .5]]
                : [[.5, .02], [.02, .5], [.5, .5], [.98, .5], [.5, .98]];
            const blocked = ratio ? points.flatMap(([x, y]) => {
                const hit = document.elementFromPoint(l + x * w, t + y * h);
                return node.contains(hit) ? [] : [hit?.getAttribute('class') || hit?.tagName || 'outside'];
            }) : ['clipped'];
            return {rect: rect.toJSON(), ratio, blocked, faded: text && faded(rect)};
        });
    };
    const rows = [...target.querySelectorAll(':scope > .chat-live-line-body > .md-li')];
    const title = target.querySelector(':scope > .chat-live-line-head > .chat-live-line-title');
    const fragments = hiddenLabel ? {row: inspect(target, false),
        title: title?.textContent === 'Files' ? inspect(title) : [],
        overflow: inspect(rows.find(node => node.textContent.trim() === hiddenLabel)),
        ...(exportName ? {export: inspect(rows.find(node => node.textContent.includes(exportName)))} : {})}
        : {text: inspect(target)};
    return {...current, clip, fragments};
}"""


def _show_files_in_read_band(page, target, out, prefix, *, hidden_label=None, export_name=None):
    trace = {}
    try:
        trace["position"] = target.evaluate(_FILES_GEOMETRY, [True, None, None])
        page.screenshot(path=str(out / f"{prefix}.png"), animations="disabled")
        trace["read"] = target.evaluate(_FILES_GEOMETRY, [False, hidden_label, export_name])
        for name, fragments in trace["read"]["fragments"].items():
            minimum = 0.98 if name == "row" else 0.95
            assert fragments and all(part["ratio"] >= minimum and not part["blocked"] and not part["faded"]
                                     for part in fragments), (name, trace["read"])
    finally:
        (out / f"{prefix}-scroll.json").write_text(json.dumps(trace), encoding="utf-8")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_saved_work_download_and_receipt_survive_real_chat_reload(subscription_ui, tmp_path, monkeypatch, theme):
    from playwright.sync_api import expect

    from ouroboros.artifacts import collect_task_artifact_records, store_task_artifact_bytes
    from ouroboros.task_finalization import prepare_terminal_send_event
    from ouroboros.task_results import write_task_result
    from supervisor import events_chat_delivery, message_bus
    from tests.test_owner_stop_retained_work import _capture, _child, _retained_long, _wrap_up

    ui, page = subscription_ui, subscription_ui["page"]
    out = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    mounted, frames, sender, _client = _files_ui(ui, tmp_path, monkeypatch, theme, "parent1")
    write_task_result(tmp_path, "parent1", "running", chat_id=1, result="working")
    _child(tmp_path, result="A saved helper answer.", terminal_origin="model_final")
    tail = "WRAP-UP-BROWSER-TAIL: all saved words are available."
    _retained_long(tmp_path, whole="saved line\n" * 110_000 + tail)
    _intent, stop = _wrap_up(tmp_path)
    _capture(tmp_path, "parent1", stop)
    for index in range(12):
        store_task_artifact_bytes(tmp_path, "parent1", f"report-{index}.txt", f"Report {index}".encode())
    artifacts = collect_task_artifact_records(tmp_path, "parent1")
    message_bus.send_with_budget(1, "Collecting the saved work.", is_progress=True,
                                 task_id="parent1", narration=True)
    _push(mounted, frames)
    write_task_result(tmp_path, "parent1", "failed", chat_id=1, result="Stopped with saved work.",
                      artifacts=artifacts, terminal_origin="model_final")
    event = prepare_terminal_send_event(
        tmp_path, {"id": "parent1", "chat_id": 1}, "Stopped with saved work.",
        {"terminal_origin": "model_final"},
        {"type": "send_message", "task_id": "parent1", "chat_id": 1,
         "text": "Stopped with saved work.", "progress_meta": {"task_terminal_status": "failed"}}, presence=False)
    events_chat_delivery._handle_send_message(event, sender)
    _push(mounted, frames, 1)
    mounted["refresh"](active_chat_activities=[])
    page.get_by_text("Stopped with saved work.", exact=True).wait_for()

    def check(phase):
        files = _open_files(page, "parent1")
        receipt_line = page.locator('.chat-live-line').filter(
            has=page.get_by_text("Work saved at Wrap up:", exact=True)).first
        expect(receipt_line).to_be_visible()
        if receipt_line.locator(".chat-live-line-toggle").count() and receipt_line.get_attribute("data-expanded") != "1":
            receipt_line.locator(".chat-live-line-toggle").click()
        bullets = receipt_line.locator(".chat-live-line-body .md-li")
        assert bullets.count() == 4, "child, run and the two guidance lines are distinct bullets"
        assert "Download “Work saved at Wrap up”" not in bullets.nth(1).inner_text()
        assert bullets.nth(2).inner_text().startswith("• Download “Work saved at Wrap up”")
        link = files.get_by_role("link", name="Work saved at Wrap up", exact=True)
        expect(link).to_be_visible()
        expect(files.locator(".chat-live-line-time")).to_have_text("12 files")
        assert "+4 more files" in files.inner_text(), "ordinary eight-row cap stays, the saved-work door does not vanish"
        page.evaluate(FRAMES)
        files.scroll_into_view_if_needed()
        page.screenshot(path=str(out / f"wrap-up-files-{theme}-{phase}.png"), animations="disabled")
        with page.expect_download() as download:
            link.click()
        destination = out / f"wrap-up-{theme}-{phase}.md"
        download.value.save_as(str(destination))
        assert download.value.failure() is None
        data = destination.read_bytes()
        assert data.endswith(("> " + tail + "\n").encode())
        assert data.count(b"> saved line\n") == 110_000
        assert b"Its answer, in its own words:" in data and b"A saved helper answer." in data
        assert b"source_handles" not in data and str(tmp_path).encode() not in data
        assert files.locator("a").first.get_attribute("download") == "work-saved-at-wrap-up-parent1.md"
        return data

    first = check("live")
    ui["errors"].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload(wait_until="domcontentloaded")
    page.wait_for_function("() => window.__ouroWs?.ws?.readyState === WebSocket.OPEN")
    second = check("replay")
    assert first == second, "replay opens the same saved sources, not a truncated preview"
    assert not ui["errors"].unexpected(), ui["errors"].report()
    (out / f"wrap-up-{theme}-checks.json").write_text(json.dumps({
        "bytes": len(first), "lines": 110_000, "tail": tail, "replay_equal": first == second,
        "theme": theme, "viewport": "1100x750"}), encoding="utf-8")


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("export_fails", [True, False], ids=["export-failed", "blank-explanation"])
def test_startup_history_download_survives_real_chat_reload(subscription_ui, tmp_path, monkeypatch, theme, export_fails):
    from playwright.sync_api import expect

    from ouroboros import headless
    from ouroboros.outcomes import normalize_outcome_axes
    from ouroboros.startup_task_files import recover_terminal_task_files
    from ouroboros.task_finalization import prepare_terminal_send_event, stamp_root_final_phase
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_store import patch_document
    from ouroboros.terminal_projection import live_terminal_event
    from ouroboros.utils import utc_now_iso
    from supervisor import events_chat_delivery, message_bus

    page = subscription_ui["page"]
    root, workspace, task_id = tmp_path.resolve(), tmp_path.resolve() / "shared-work", "earlier-files"
    out = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    # Same layout proxy as the interface-size suite; this does not exercise the desktop bridge.
    page.add_init_script("addEventListener('DOMContentLoaded', () => { document.documentElement.style.zoom = '1.1'; }, {once: true})")
    mounted, frames, sender, client = _files_ui(subscription_ui, root, monkeypatch, theme, task_id,
                                                viewport=(1000, 681))
    expect(page.locator("#chat-messages")).to_have_attribute("data-history-hydrated", "true")
    workspace.mkdir()
    (workspace / "answer.txt").write_text("Another task now writes here.", encoding="utf-8")
    base = headless.task_artifacts_dir(root, task_id)
    archive, manifest = base / "workspace-files.zip", base / "workspace_patch.json"
    with zipfile.ZipFile(archive, "w") as earlier:
        earlier.writestr("answer.txt", "Earlier work, not the folder as it stands now.")
    original = archive.read_bytes()
    missing = base / "workspace-files.manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "status": "ready_with_changes", "workspace_root": str(workspace),
        "file_outputs": [{"kind": "workspace_file_outputs", "name": archive.name, "path": str(archive),
                          "size": len(original), "sha256": sha256(original).hexdigest()},
                         {"kind": "workspace_file_outputs_manifest", "name": missing.name, "path": str(missing),
                          "size": 2, "sha256": sha256(b"{}").hexdigest()}]}), encoding="utf-8")
    original_manifest = manifest.read_bytes()
    versions = []
    for digit, text in (("1", "Earlier broken version."), ("2", "Earlier intact version.")):
        directory = base / "captures" / (digit * 32)
        directory.mkdir(parents=True)
        member = directory / archive.name
        with zipfile.ZipFile(member, "w") as saved:
            saved.writestr("answer.txt", text)
        data = member.read_bytes()
        capture = json.loads(original_manifest)
        capture["file_outputs"] = [{**capture["file_outputs"][0], "path": str(member),
                                     "size": len(data), "sha256": sha256(data).hexdigest()}]
        (directory / manifest.name).write_text(json.dumps(capture), encoding="utf-8")
        versions.append((member, data))
    reply = "The earlier work is saved."
    task = {"workspace_root": str(workspace), "workspace_mode": "external", "task_attempt": 1, "chat_id": 1}
    write_task_result(root, task_id, "completed", result=reply, terminal_origin="model_final", **task)
    if export_fails:
        child = headless.prepare_task_drive(root, task_id, "empty")
        assert child is not None
        write_task_result(child, task_id, "completed", result=reply, terminal_origin="model_final", **task)
        assert headless.adopt_child_drive(root, child, task_id)["artifact_status"] == "finalizing"

        def fail_export(*_args):
            raise OSError(f"cannot read {child}/private-memory")

        monkeypatch.setattr(headless, "build_memory_export", fail_export)
    recovery = recover_terminal_task_files(root, set())
    assert recovery["recovered"] == [task_id], recovery
    assert archive.read_bytes() == original and manifest.read_bytes() == original_manifest
    assert {path.name for path in base.iterdir()} == {archive.name, manifest.name, "captures"}
    assert {path.name for path in (base / "captures").iterdir()} == {file.parent.name for file, _ in versions}
    ordinary = []
    for index in range(12):
        report = base / f"report-{index:02}.txt"
        report.write_text(f"Report {index}", encoding="utf-8")
        ordinary.append(headless._file_artifact("task_artifact", report))

    def with_ordinary_files(row):
        row["artifacts"] = [*ordinary, *row["artifacts"]]
        if not export_fails:
            # Exercise an older/sparse result through the gateway, not a fabricated SPA response.
            row["artifact_error"] = ""
            row["artifact_bundle"] = {**row["artifact_bundle"], "errors": []}
        return row

    patch_document(root, task_id, with_ordinary_files)
    uri = f"/api/tasks/{task_id}"
    response = client.get(uri)
    assert response.status_code == 200
    detail = response.json()
    assert detail["status"] == "completed"
    assert detail["artifact_bundle"]["status"] == ("failed" if export_fails else "missing")
    assert detail["workspace_capture"]["status"] == "missing" and not detail["workspace_capture"]["manifest"]
    assert bool(detail["artifact_error"]) is export_fails
    reports = [row["name"] for row in ordinary]
    assert [row["name"] for row in detail["artifacts"] if row["kind"] == "task_artifact"] == reports
    export_name = "memory_export.json"
    exports = [row for row in detail["artifacts"] if row["kind"] == "memory_export"]
    assert len(exports) == int(export_fails)
    if export_fails:
        [export] = exports
        assert export["name"] == export_name and export["status"] == "failed"
        assert export["errors"] and not export.get("path") and not export.get("relpath")
        unavailable = client.get(f"{uri}/artifacts/{export_name}", params={"relpath": export_name})
        assert unavailable.status_code == 404
    historic = {row.get("relpath") or row["name"]: row for row in detail["artifacts"]
                if row["kind"] == "workspace_capture_history"}
    assert historic[archive.name]["sha256"] == sha256(original).hexdigest()
    assert historic[manifest.name]["measured"] is False
    assert historic[missing.name]["status"] == "missing"
    assert client.get(f"{uri}/artifacts/{missing.name}").status_code == 404
    assert detail["artifact_archives"]["captures"]["files"] == 4
    for member, data in versions:
        relpath = member.relative_to(base).as_posix()
        assert historic[relpath]["sha256"] == sha256(data).hexdigest()

    # Hold the actual read, not its debounce timer and not a substitute history response.
    # A completion can start a read while the live card is being inspected or clicked.
    history_pattern = "**/api/chat/history**"
    held = []

    def hold_history(route):
        held.append(route)

    page.route(history_pattern, hold_history)
    saved_reply = page.locator(f'#chat-messages .chat-bubble[data-task-id="{task_id}"][data-history-id]').filter(
        has=page.get_by_text(reply, exact=True))
    message_bus.send_with_budget(1, "Restoring saved files.", is_progress=True, task_id=task_id, narration=True)
    sent = _push(mounted, frames)
    turn = {"id": task_id, "chat_id": 1}
    send = {"type": "send_message", "task_id": task_id, "chat_id": 1, "text": reply}
    stamp_root_final_phase(send, turn, post_task_open=True, terminal_status=detail["status"])
    event = prepare_terminal_send_event(root, turn, reply, {"terminal_origin": "model_final"}, send, presence=False)
    events_chat_delivery._handle_send_message(event, sender)
    _push(mounted, frames, sent)
    page.get_by_text(reply, exact=True).wait_for()
    # An authored answer is not the artifact outcome. Carry the settled result on the
    # supervisor's terminal-log seam, so the live view and replay have comparable facts.
    settled = load_task_result(root, task_id, strict=True)
    done = {"type": "task_done", "task_id": task_id, "task_type": "task", "chat_id": 1,
            "ts": utc_now_iso(), "task_attempt": task["task_attempt"], "status": settled["status"],
            "outcome_axes": normalize_outcome_axes(settled), "artifact_bundle": settled["artifact_bundle"],
            "artifact_status": settled["artifact_bundle"]["status"], "terminal_origin": settled["terminal_origin"]}
    sent = len(frames)
    message_bus.get_bridge().push_log(live_terminal_event(root, done, settled))
    _push(mounted, frames, sent)
    mounted["refresh"](active_chat_activities=[])

    engine = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    case = "export-failed" if export_fails else "blank-explanation"
    shown_reports = 7 if export_fails else 8  # the failed export is one ordinary entry, not a historical member
    hidden_label = f"+{len(reports) - shown_reports} more files"
    card = page.locator(f'.chat-live-card[data-task-id="{task_id}"]')

    def check(phase):
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        assert page.viewport_size == {"width": 1000, "height": 681}
        assert float(page.locator("html").evaluate("el => getComputedStyle(el).zoom")) == pytest.approx(1.1)
        expect(card.locator(":scope > [data-live-summary-button] [data-live-phase]")).to_have_text("Done with warnings")
        files = _open_files(page, task_id)
        expect(card.get_by_text("Some result files are missing or could not be preserved.", exact=False).first).to_be_visible()
        prefix = f"earlier-files-{engine}-{theme}-{case}-{phase}"
        gap = files.get_by_text("The shared folder was not captured again.", exact=False)
        expect(gap).to_contain_text("may be incomplete")
        export_note = files.get_by_text("memory export could not be saved", exact=False)
        expect(export_note).to_have_count(int(export_fails))
        failed_export = files.get_by_text(export_name, exact=False)
        if export_fails:
            expect(failed_export).to_contain_text("failed")
            expect(failed_export).to_be_visible()
        else:
            expect(failed_export).to_have_count(0)
        expect(files.get_by_role("link", name=export_name, exact=True)).to_have_count(0)
        earlier_manifest = files.get_by_role("link", name=manifest.name, exact=True)
        expect(earlier_manifest.locator("xpath=..")).to_contain_text("earlier capture, unverified")
        expect(earlier_manifest).to_have_attribute("href", f"{uri}/artifacts/{manifest.name}")
        missing_row = files.get_by_text(missing.name, exact=False)
        expect(missing_row).to_contain_text("earlier capture, missing")
        expect(files.get_by_role("link", name=missing.name, exact=True)).to_have_count(0)
        expect(files.get_by_role("link", name=re.compile(r"^report-\d{2}\.txt$"))).to_have_text(reports[:shown_reports])
        expect(files.locator(".chat-live-line-time")).to_have_text(f"{20 if export_fails else 19} files")
        overflow = files.get_by_text(hidden_label, exact=True)
        expect(overflow).to_be_visible()
        assert str(root) not in files.inner_html() and "private-memory" not in files.inner_html()
        link = files.get_by_role("link", name=archive.name, exact=True)
        expect(link).to_have_attribute("href", f"/api/tasks/{task_id}/artifacts/{archive.name}")
        expect(link.locator("xpath=..")).to_contain_text("earlier capture, checked on download")

        _show_files_in_read_band(page, files, out, prefix, hidden_label=hidden_label,
                                 export_name=export_name if export_fails else None)
        expect(gap).to_be_in_viewport(ratio=0.95)
        expect(link).to_be_in_viewport(ratio=0.95)
        expect(missing_row).to_be_in_viewport(ratio=0.95)

        with page.expect_download() as download:
            link.click()
        assert download.value.failure() is None
        assert download.value.path().read_bytes() == original
        manifest_response = page.request.get(earlier_manifest.evaluate("link => link.href"))
        assert manifest_response.status == 200 and manifest_response.body() == original_manifest
        return files

    try:
        check("live")
        assert saved_reply.count() == 0, "the WS reply has not yet been adopted by saved history"
    finally:
        page.unroute(history_pattern, hold_history)
        for route in held:
            route.fallback()
    # A received HTTP response is not enough: replay stamps this exact live bubble
    # only when applying the canonical row. It draws the affected cards in the same batch.
    expect(saved_reply).to_have_count(1)
    saved_id = saved_reply.get_attribute("data-history-id")
    assert saved_id
    check("synced")
    ui = subscription_ui
    ui["errors"].watch(page)
    page.reload(wait_until="domcontentloaded")
    page.wait_for_function("() => window.__ouroWs?.ws?.readyState === WebSocket.OPEN")
    expect(saved_reply).to_have_attribute("data-history-id", saved_id)
    files = check("replay")
    (broken, before), (intact, intact_bytes) = versions
    broken.write_bytes(bytes([before[0] ^ 1]) + before[1:])  # stat still agrees; the digest does not
    zip_link = files.get_by_role("link", name="captures/", exact=True)
    refused_zip = page.request.get(zip_link.evaluate("link => link.href"))
    assert refused_zip.status == 404 and refused_zip.json()["reason_code"] == "artifact_archive_unverified"
    assert refused_zip.json()["member"] == broken.relative_to(base).as_posix()
    disclosure = files.locator("details.ui-disclosure")
    summary = disclosure.locator("summary")
    expect(summary).to_have_text("Files from earlier captures")
    expect(disclosure.locator("[download]").first).to_be_hidden()
    prefix = f"earlier-files-{engine}-{theme}-{case}-members"
    _show_files_in_read_band(page, summary, out, f"{prefix}-closed")
    expect(summary).to_be_in_viewport(ratio=0.95)
    summary.press("Enter")
    relpath = intact.relative_to(base).as_posix()
    member_link = disclosure.get_by_role("link", name=relpath, exact=True)
    expect(member_link).to_be_visible()
    expect(member_link).to_have_attribute("href", f"/api/tasks/{task_id}/artifacts/{intact.name}?relpath={quote(relpath, safe='')}")
    expect(member_link.locator("xpath=..")).to_contain_text("earlier capture, checked on download")
    _show_files_in_read_band(page, member_link, out, f"{prefix}-open")
    expect(member_link).to_be_in_viewport(ratio=0.95)
    with page.expect_download() as member_download:
        member_link.click()
    assert member_download.value.failure() is None
    assert member_download.value.path().read_bytes() == intact_bytes != original
    # A stable size does not corroborate the old digest: only the download checks it.
    archive.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    refused = client.get(f"/api/tasks/{task_id}/artifacts/{archive.name}")
    assert refused.status_code == 404 and refused.json()["reason_code"] == "artifact_unverified"
    assert not ui["errors"].unexpected(), ui["errors"].report()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_files_details_explains_a_retired_capture_source_even_when_no_files_remain(
        subscription_ui, tmp_path, monkeypatch, theme):
    from playwright.sync_api import expect

    from ouroboros import headless, task_custody
    from ouroboros.startup_task_files import recover_terminal_task_files
    from ouroboros.task_finalization import prepare_terminal_send_event
    from ouroboros.task_results import write_task_result
    from supervisor import events_chat_delivery, message_bus
    from tests._store_shared import release_store_handles

    root, task_id = tmp_path.resolve(), "lost-workspace-capture"
    page = subscription_ui["page"]
    mounted, frames, sender, client = _files_ui(subscription_ui, root, monkeypatch, theme, task_id, viewport=(1000, 681))
    workspace = root / "shared-work"
    workspace.mkdir()
    reply = "The work ended before the restart."
    task = {"workspace_root": str(workspace), "workspace_mode": "external", "task_attempt": 1, "chat_id": 1}
    write_task_result(root, task_id, "completed", result=reply, terminal_origin="model_final", **task)
    child = headless.prepare_task_drive(root, task_id, "empty")
    assert child is not None
    write_task_result(child, task_id, "completed", result=reply, terminal_origin="model_final", **task)
    assert headless.adopt_child_drive(root, child, task_id)["artifact_status"] == "finalizing"
    promotion = headless.retry_child_task_refs(root, child, task_id)["child_ref_promotion"]
    assert promotion["status"] == "complete" and not promotion["pending_refs"], promotion
    held = task_custody.settle_child_drive(root, task_id, child, live=lambda _: False)
    assert (held["status"], held["reason"]) == ("retained", "post_work_open"), held
    assert child.is_dir()
    # Recreate an older installation that lost its source before the first capture.
    release_store_handles(child.parent)
    child.parent.rename(root / "retired-before-upgrade")
    assert not child.exists()
    patch = headless.task_artifacts_dir(root, task_id) / "workspace.patch"
    patch.write_bytes(b"old file without a manifest")
    assert recover_terminal_task_files(root, set())["recovered"] == [task_id]
    patch.unlink()  # a subsequent read has no files at all; the gap is still the completed task's own fact
    detail = client.get(f"/api/tasks/{task_id}").json()
    assert detail["status"] == "completed" and detail["workspace_capture_gap"] == "retired_source"
    assert not detail["artifacts"] and not detail["workspace_capture"]["manifest"]

    message_bus.send_with_budget(1, "Restoring saved files.", is_progress=True, task_id=task_id, narration=True)
    sent = _push(mounted, frames)
    event = prepare_terminal_send_event(
        root, {"id": task_id, "chat_id": 1}, reply, {"terminal_origin": "model_final"},
        {"type": "send_message", "task_id": task_id, "chat_id": 1, "text": reply,
         "progress_meta": {"task_terminal_status": "completed"}}, presence=False)
    events_chat_delivery._handle_send_message(event, sender)
    _push(mounted, frames, sent)
    mounted["refresh"](active_chat_activities=[])
    page.get_by_text(reply, exact=True).wait_for()
    files = _open_files(page, task_id)
    gap = files.get_by_text("The shared folder was not captured again.", exact=False)
    expect(gap).to_be_visible()
    gap.scroll_into_view_if_needed()
    expect(gap).to_be_in_viewport(ratio=0.95)
    expect(files.get_by_role("link")).to_have_count(0)
    expect(files.locator(".chat-live-line-time")).to_have_text("")
    assert str(root) not in files.inner_html()
    out = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path)
    out.mkdir(parents=True, exist_ok=True)
    engine = os.environ.get("OUROBOROS_UI_BROWSER_ENGINE", "chromium")
    page.screenshot(path=str(out / f"retired-capture-source-{engine}-{theme}.png"), animations="disabled")
    assert not subscription_ui["errors"].unexpected(), subscription_ui["errors"].report()
