"""Storage: the mind's proposals to release heavy files of finished work, chosen by the owner in a real browser.

The page, its controller and the shared confirm dialog are the production ones; the Storage endpoints answer with
bodies shaped as ``payload_release`` and ``storage_free_view`` send them (``pool.manual.payloads``, ``payload_offer``,
``view=manual`` rows with ``payload_release``, excluded and outcome rows without ``manual``, ``manual`` +
``accept_loss``). This proves what the screen draws and sends at the owner's window and a phone, in both themes. A
separate case below drives the same UI against the real release API and result store, and holds the sizes it draws to
the file's own stat.
"""
from __future__ import annotations

import json
import os
import re
from urllib.parse import parse_qs, urlparse

import pytest

from tests._shell_navigation import close_place
from tests.test_emoji_free_browser import _browser, _open, _server
from tests.test_storage_manual_browser import COPIES, POOL, STORAGE_API, VOLUME, _no_overflow
from tests.ui_chat_viewport_smoke import wait_drawer_closed

direct_server_with_data = _server
pytestmark = [pytest.mark.ui_browser]

LONG = ("Compare sample catalog snapshots from two benchmark runs using a detailed experiment title long enough to "
        "wrap on a phone")
SAMPLE_LOSS = "The original sample dataset cannot be measured again; a fresh database is a different case."
SHARED = "Space shared with other files stays in use, so less may be freed."


def _proposal(ident, name, files, *, offer="payload-p1", consequence=SAMPLE_LOSS):
    return {"id": f"payload:{ident}+{offer}", "group": "stored_payloads", "kind": "payload", "name": name,
            "path": f"/data/task_results/artifacts/{ident}", "task_id": ident,
            "bytes": sum(size for _path, size, _blocks, _role in files),
            "bytes_complete": True, "eligible_after": None, "reason": "payload_offer", "outcome": None,
            "availability": "manual_discard", "manual": {
                "not_proven_saved_count": 0, "not_proven_saved_bytes": 0, "not_proven_saved": [], "omitted_count": 0,
                "keeps_commits": False, "payload_release": True, "proposed_at": "2024-02-03T12:00:00Z", "root_task_id": ident,
                "consequence": consequence,
                "files": [{"path": path, "bytes": size, "allocated_bytes": allocated, "role": role,
                           "loss": "the measurement cannot be rerun on these bytes"}
                          for path, size, allocated, role in files],
                "retained": [{"role": "report", "path": f"delegated_runs/r/evidence-{ident}/files/REPORT.md", "bytes": 9_000},
                             {"role": "method", "path": f"delegated_runs/r/evidence-{ident}/files/compare_catalogs.py", "bytes": 4_000},
                             {"role": "result", "path": "task_result", "bytes": None}]}}


PROPOSALS = [
    _proposal("fixture-task-a", LONG, [
        ("delegated_runs/fixture-run-a/evidence-fixture-generation-a/files/catalog/before.sqlite",
         12_300_000_000, 1_203_200_000, "frozen copy of before.sqlite taken for the measurement"),
        ("delegated_runs/fixture-run-a/evidence-fixture-generation-a/files/catalog/after.sqlite",
         14_100_000_000, 0, "frozen copy of after.sqlite taken for the measurement")]),
    _proposal("fixture-task-b", "VM smoke of the macOS lab image", [
        ("source_handles/test-evidence/run-7/disk.img", 9_900_000_000, None, "the lab VM's disk after the smoke run")]),
    # The first task's second proposal: its title, its own files and words; one reads zero, one has no reading.
    _proposal("fixture-task-a", LONG, [
        ("delegated_runs/fixture-run-a/evidence-fixture-generation-b/files/run.log", 2_100_000_000, 0, "the run's full log"),
        ("delegated_runs/fixture-run-a/evidence-fixture-generation-b/files/journal.sqlite-wal", 700_000_000, None,
         "the journal's write-ahead log")],
        offer="payload-p2", consequence="The run's journal cannot be replayed to the step that failed."),
]


def _entry(row, **changes):
    """A row as ``view=excluded`` and ``view=outcomes`` send it (``storage_free_view.entry``): no ``manual``; ``kind``
    alone names a proposal."""
    return {**{key: value for key, value in row.items() if key != "manual"}, **changes}


# The release the owner confirms below: its files moved aside, still being deleted, under the task's one title.
OUTCOME = _entry(PROPOSALS[0], reason=None, outcome="deleting")


class Stub:
    """One plan whose by-hand form holds three copies and three proposals, two of one task; one free request and its answer."""

    def __init__(self):
        self.phase, self.plan, self.posts, self.reads = "idle", 0, [], []

    def free(self):
        if self.phase == "idle":
            return {"state": "idle", "plan": None, "started_at": None, "finished_at": None, "done": 0, "total": 0, "groups": [],
                    "pool": None, "run": None, "error": None}
        offers = len(PROPOSALS)
        pool = {"count": 2, "bytes": 2_000_000_000, "bytes_complete": True, "kinds": {"work_folder": 2},
                "manual": {"count": 3 + offers, "bytes": 7_200_000_000 + sum(p["bytes"] for p in PROPOSALS), "bytes_complete": True,
                           "retained": 0, "payloads": offers},
                "excluded": [{"reason": "capture_unproven", "count": 3, "manual_count": 3},
                             {"reason": "payload_offer", "count": offers, "manual_count": offers}]}
        run = None
        if self.phase == "done":
            run = {"groups": [], "selected": 1, "done": 1, "removed": 0, "removed_bytes": 0, "deleting": 1, "deleting_bytes": PROPOSALS[0]["bytes"],
                   "stuck": 0, "failed": 0, "not_started": 0, "kept": [], "free_before": 140e9, "free_after": 140e9, "stopped": False,
                   "error": None, "outcomes_ready": True, "includes_payloads": True}
        return {"state": "done" if self.phase == "done" else "ready", "plan": f"p{self.plan}", "started_at": "2024-02-03T12:00:00Z",
                "finished_at": None, "done": 0, "total": 7, "groups": [], "pool": pool, "run": run, "error": None}

    def envelope(self, **extra):
        return {"count": None, "counting": None, "error": None, "volume": VOLUME, "retention_days": 7, "free": self.free(), "removers": {}, **extra}

    def answer(self, route):
        request, url = route.request, urlparse(route.request.url)

        def send(body, status=200):
            route.fulfill(status=status, content_type="application/json", body=json.dumps(body))

        if url.path.endswith("/free/items"):
            query = {key: values[0] for key, values in parse_qs(url.query).items()}
            self.reads.append(query["view"])
            items = {"pool": POOL, "manual": [*COPIES, *PROPOSALS], "excluded": [_entry(row) for row in (*COPIES, *PROPOSALS)],
                     "outcomes": [OUTCOME] if self.phase == "done" else []}[query["view"]]
            return send({"plan": query["plan"], "view": query["view"], "version": query["plan"], "total": len(items), "counts": {},
                         "next_cursor": None, "items": items})
        if url.path.endswith("/free/preview") and request.method == "POST":
            self.phase, self.plan = "ready", self.plan + 1
            return send(self.envelope(started=True), 202)
        if url.path.endswith("/api/storage/free") and request.method == "POST":
            self.posts.append(json.loads(request.post_data))
            self.phase = "done"
            return send(self.envelope(started=True), 202)
        if request.method == "GET" and url.path.endswith("/api/storage"):
            return send(self.envelope())
        return route.continue_()


def _show(page, width, height, scheme):
    """One window size and theme, settled: the theme applied, a phone's drawer closed, no transition running."""
    page.set_viewport_size({"width": width, "height": height})
    page.emulate_media(color_scheme=scheme)
    page.wait_for_function("theme => document.documentElement.dataset.theme === theme", arg=scheme)
    if width < 720:  # the stack layout (DESIGN "One layout switch")
        wait_drawer_closed(page)
    page.evaluate("""() => Promise.all(document.getAnimations()
        .filter(a => typeof CSSTransition === 'function' && a instanceof CSSTransition)
        .map(a => a.finished.catch(() => null))).then(() => true)""")


def _dialog_fits(page, label):
    """The open dialog lies inside the window, and none of its words is cut by its own box."""
    facts = page.locator('[role="dialog"]:not(#place-window):visible').evaluate("""dialog => {
        const box = dialog.getBoundingClientRect();
        const cut = [...dialog.querySelectorAll('[data-confirm-body], dt, dd')]
            .filter(node => node.scrollWidth > node.clientWidth + 1).map(node => node.textContent.slice(0, 60));
        return {left: box.left, right: box.right, window: innerWidth, cut};
    }""")
    assert facts["left"] >= -1 and facts["right"] <= facts["window"] + 1 and not facts["cut"], f"{label}: {facts}"


def _goes(dialog):
    """Each detail row of the open dialog: the host's count and sizes, then the title, consequence and files as written."""
    dialog.locator(".confirm-dialog-details > summary").click()
    authored = [text.split("\n") for text in dialog.locator("dd[data-i18n-authored]").all_inner_texts()]
    return list(zip(dialog.locator("dt").all_inner_texts(), authored))


def _said(offered, *sizes):
    """A proposal as the dialog writes it: its title, its consequence, then each file's exact path and its own sizes."""
    files = offered["manual"]["files"]
    assert len(files) == len(sizes)
    return [offered["name"], offered["manual"]["consequence"], *(f"{file['path']} · {size}" for file, size in zip(files, sizes))]


def _seen_in_dialog(node, label):
    """The node lies whole inside the dialog's scrolling body and the window, as the frame taken next shows it."""
    node.scroll_into_view_if_needed()
    facts = node.evaluate("""node => {
        const box = node.getBoundingClientRect(), body = node.closest('.ui-modal-body').getBoundingClientRect();
        return {top: box.top, bottom: box.bottom, from: Math.max(body.top, 0), to: Math.min(body.bottom, innerHeight)};
    }""")
    assert facts["top"] >= facts["from"] - 1 and facts["bottom"] <= facts["to"] + 1, f"{label}: {facts}"


def _in_view(locator, label):
    """The element lies whole inside the window, as the frame taken next shows it, and no word of it is cut."""
    facts = locator.evaluate("""node => {
        const box = node.getBoundingClientRect();
        return {top: box.top, bottom: box.bottom, window: innerHeight, cut: node.scrollWidth > node.clientWidth + 1};
    }""")
    assert facts["top"] >= 0 and facts["bottom"] <= facts["window"] and not facts["cut"], f"{label}: {facts}"


def drive(page, url, stub, evidence, errors):
    from playwright.sync_api import expect

    page.route(STORAGE_API, stub.answer)
    _open(page, url)
    close_place(page)
    page.locator('[data-nav-page="dashboard"]').click()
    page.wait_for_selector("#page-dashboard")
    page.locator('[data-dashboard-tab="storage"]').click()
    tray = page.locator("[data-storage-tray]")
    page.locator("[data-storage-door]").click()
    proposals = tray.locator(".storage-decision-row", has=page.locator("[data-free-payload-open]"))
    expect(proposals.locator(".storage-decision-label")).to_contain_text("3 proposals to release heavy files of finished work", timeout=10_000)
    expect(tray.locator(".storage-decision-row", has=page.locator("[data-free-manual-open]"))).to_contain_text("3 finished copies not verified saved")
    page.screenshot(path=str(evidence / "payload-door.png"))
    _show(page, 390, 844, "dark")  # the door on a phone
    _no_overflow(page, "door 390x844 dark")
    proposals.scroll_into_view_if_needed()
    page.screenshot(path=str(evidence / "payload-door-390-dark.png"), full_page=True)
    _show(page, 1232, 880, "dark")

    tray.locator("[data-free-payload-open]").click()
    rows = tray.locator("[data-free-payload-item]")
    expect(rows).to_have_count(3, timeout=10_000)
    assert tray.locator("[data-free-manual-pick]:checked").count() == 0, "nothing starts chosen"
    assert "Finished work, one note left" not in tray.inner_text(), "copies stay on their own screen"
    first, vm, second = (rows.nth(index) for index in range(3))  # the first task's two proposals bear its one title
    for row, offered in zip((first, vm, second), PROPOSALS):
        expect(row).to_have_attribute("data-free-payload-item", offered["id"])
        expect(row.locator(".storage-free-label")).to_have_text(offered["name"])
        expect(row.locator(".storage-free-risk")).to_have_text(offered["manual"]["consequence"])
        row.locator('details[data-key^="payload-files-"] > summary').click()
        row.locator('details[data-key^="payload-stays-"] > summary').click()
    expect(first.locator('details[data-key^="payload-files-"]')).to_contain_text("frozen copy of before.sqlite taken for the measurement")
    expect(first.locator('details[data-key^="payload-stays-"]')).to_contain_text("compare_catalogs.py")
    # Each size where it is drawn: every file, then the proposal; a zero is a reading, a missing one is said.
    sizes, meta = '[data-i18n-fmt="storage.free.payload.size"]', '[data-i18n-fmt="storage.free.payload.item"]'
    expect(first.locator(sizes)).to_have_text(["File size 12 GB · On disk 1.2 GB", "File size 14 GB · On disk 0 bytes"])
    expect(vm.locator(sizes)).to_have_text(["File size 9.9 GB · On-disk size unknown"])
    expect(second.locator(sizes)).to_have_text(["File size 2.1 GB · On disk 0 bytes", "File size 700 MB · On-disk size unknown"])
    expect(first.locator(meta)).to_contain_text("File size 26 GB · On disk 1.2 GB · 2 files")
    expect(vm.locator(meta)).to_contain_text("File size 9.9 GB · On-disk size unknown · 1 file")
    expect(second.locator(meta)).to_contain_text("File size 2.8 GB · On-disk size unknown · 2 files")
    expect(tray.locator('[data-i18n-fmt="storage.free.payload.disk"]')).to_have_text(SHARED)
    for width, height, scheme in ((1232, 880, "dark"), (1232, 880, "light"), (390, 844, "dark"), (390, 844, "light")):
        _show(page, width, height, scheme)
        _no_overflow(page, f"{width}x{height} {scheme}")
        tray.scroll_into_view_if_needed()
        page.screenshot(path=str(evidence / f"payload-list-{width}-{scheme}.png"), full_page=True)

    picked = tray.locator('[data-i18n-fmt="storage.free.picked"]')
    go = tray.locator("[data-free-payload-go]")
    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
    body = dialog.locator("[data-confirm-body]")
    # The chosen total before any dialog, in the window on a phone: every on-disk reading known, then one missing.
    first.locator("[data-free-manual-pick]").check()
    expect(picked).to_have_text("1 of 3 chosen · File size 26 GB · On disk 1.2 GB")
    expect(go).to_have_text("Release 2 files")
    picked.scroll_into_view_if_needed()
    _in_view(picked, "known total 390x844 light")
    page.screenshot(path=str(evidence / "payload-picked-known.png"))
    vm.locator("[data-free-manual-pick]").check()
    expect(picked).to_have_text("2 of 3 chosen · File size 36 GB · On-disk size unknown")
    picked.scroll_into_view_if_needed()
    _in_view(picked, "mixed total 390x844 light")
    page.screenshot(path=str(evidence / "payload-picked-mixed.png"))
    go.click()
    expect(body).to_contain_text("This deletes the 3 chosen files for good")
    expect(body).to_contain_text(f"File size 36 GB · On-disk size unknown. {SHARED}")
    first_files = ("File size 12 GB · On disk 1.2 GB", "File size 14 GB · On disk 0 bytes")
    assert _goes(dialog) == [("2 files · File size 26 GB · On disk 1.2 GB", _said(PROPOSALS[0], *first_files)),
                             ("1 file · File size 9.9 GB · On-disk size unknown",
                              _said(PROPOSALS[1], "File size 9.9 GB · On-disk size unknown"))]
    assert "is-stacked" in dialog.locator("dl").get_attribute("class"), "the paths take the dialog's whole measure"
    for scheme in ("light", "dark"):
        _show(page, 390, 844, scheme)
        _dialog_fits(page, f"dialog 390x844 {scheme}")
        page.screenshot(path=str(evidence / f"payload-dialog-390-{scheme}.png"))
    dialog.get_by_role("button", name="Cancel").click()

    # Two proposals of one task: two rows under its one title, the files counted and never the tasks.
    _show(page, 1232, 880, "dark")
    vm.locator("[data-free-manual-pick]").uncheck()
    second.locator("[data-free-manual-pick]").check()
    expect(picked).to_have_text("2 of 3 chosen · File size 29 GB · On-disk size unknown")
    go.click()
    expect(body).to_contain_text("This deletes the 4 chosen files for good")
    expect(body).not_to_contain_text(re.compile(r"\btasks?\b"))
    # One title, two proposals: each names the files it deletes, and the second's zero reading and missing one stand
    # together, path by path, in the frame taken next.
    second_files = ("File size 2.1 GB · On disk 0 bytes", "File size 700 MB · On-disk size unknown")
    assert _goes(dialog) == [("2 files · File size 26 GB · On disk 1.2 GB", _said(PROPOSALS[0], *first_files)),
                             ("2 files · File size 2.8 GB · On-disk size unknown", _said(PROPOSALS[2], *second_files))]
    _dialog_fits(page, "dialog 1232x880 dark")
    _seen_in_dialog(dialog.locator("dd[data-i18n-authored]").nth(1), "zero and unknown readings 1232x880 dark")
    page.screenshot(path=str(evidence / "payload-dialog-1232-dark.png"))
    dialog.get_by_role("button", name="Cancel").click()

    # Chosen again after Cancel: only what is chosen now goes, by its exact id.
    second.locator("[data-free-manual-pick]").uncheck()
    expect(picked).to_have_text("1 of 3 chosen · File size 26 GB · On disk 1.2 GB")
    _show(page, 1232, 880, "light")
    go.click()
    expect(body).to_contain_text("This deletes the 2 chosen files for good")
    expect(body).to_contain_text(f"File size 26 GB · On disk 1.2 GB. {SHARED}")
    _dialog_fits(page, "dialog 1232x880 light")
    page.screenshot(path=str(evidence / "payload-dialog-1232-light.png"))
    dialog.get_by_role("button", name="Cancel").click()
    assert stub.posts == []
    go.click()
    dialog.get_by_role("button", name="Release 2 files").click()
    expect(tray.locator('[data-i18n-fmt="storage.free.done.rest"]')).to_contain_text("1 is still being deleted.", timeout=10_000)
    assert stub.posts == [{"plan": "p1", "manual": ["payload:fixture-task-a+payload-p1"], "accept_loss": True}]

    # Its result bears the title its task's other proposal bears too: the labelled file size of what went says which.
    tray.locator('[data-free-disclosure="each"] > summary').click()
    result = tray.locator("[data-outcome]")
    expect(result).to_have_count(1, timeout=10_000)
    expect(result.locator(".storage-free-label")).to_have_text(LONG)
    expect(result.locator('[data-i18n-fmt="storage.free.payload.result"]')).to_have_text("Size of moved files: 26 GB")
    expect(result.locator(".storage-free-why")).to_have_text("Stored files of finished work · Moved aside; still being deleted.")
    _no_overflow(page, "result 1232x880 light")
    _show(page, 390, 844, "dark")
    _no_overflow(page, "result 390x844 dark")
    result.scroll_into_view_if_needed()
    _in_view(result, "result 390x844 dark")
    page.screenshot(path=str(evidence / "payload-outcome.png"))
    assert not errors, errors


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_payload_release_flow_in_a_real_browser(direct_server_with_data, request, engine):
    server = direct_server_with_data
    with _browser(server, request, engine) as (page, evidence, errors):
        drive(page, server["url"], Stub(), evidence, errors)


def _seed_saved_files(root):
    """The synthetic server owns this result store. Register exact bytes as a finished task would."""
    import hashlib

    from ouroboros import artifact_storage
    from tests._store_shared import as_install, seed_result

    task = "sample-count"
    directory = "delegated_runs/sample/evidence-final/files/"
    snapshot, report, method, control = [directory + name for name in
                                         ("rows.bin", "report.md", "measure.py", "control.bin")]
    files = {snapshot: b"r\n" * 24000, report: b"Counted 24000 rows.\n",
             method: b"print(len(rows))\n", control: b"another sample"}
    # Keep startup compression from changing the identities recorded by the offer.
    assert all(len(data) < artifact_storage.FLOOR_BYTES for data in files.values())
    result = "The sample contained 24000 rows."
    store = root / "task_results" / "artifacts" / task
    (store / directory).mkdir(parents=True)
    artifacts = []
    for path, data in files.items():
        address = store / path
        with address.open("wb") as handle:  # synced: the disk's reading of each file is settled before the server's
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        artifacts.append({"name": address.name, "path": str(address), "size": len(data),
                          "sha256": hashlib.sha256(data).hexdigest()})
    with as_install(root):
        seed_result(root, task, {"task_id": task, "root_task_id": task, "status": "completed", "task_type": "task",
                                 "title": "Count sample rows", "result": result, "artifacts": artifacts})
    retained = {"report": [report], "method": [method], "result": ["task_result"]}
    return task, store, files, snapshot, result, retained


def _offer_saved_file(root, task, snapshot, retained):
    from ouroboros.payload_release import propose
    from tests._store_shared import as_install

    with as_install(root):
        offer = propose(root, task, [{"path": snapshot, "role": "frozen input", "loss": "Cannot recount these rows."}],
                        retained, "The original rows cannot be examined again.", proposer="sample-author")
        assert offer["ok"], offer


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_owner_releases_one_saved_file_through_storage(direct_server_with_data, request, engine):
    from pathlib import PurePosixPath

    from playwright.sync_api import expect

    from tests.separate_ui_support import wait_until

    server = direct_server_with_data
    server["stop_server"]()
    task, store, files, snapshot, result, retained = _seed_saved_files(server["data_dir"])
    server["start_server"]()
    _offer_saved_file(server["data_dir"], task, snapshot, retained)
    base = server["url"]
    detail = f"{base}/api/tasks/{task}"
    free = f"{base}/api/storage/free"
    with _browser(server, request, engine) as (page, _evidence, errors):
        def assert_readable(paths):
            for path in paths:
                response = page.request.get(f"{detail}/artifacts/{PurePosixPath(path).name}", params={"relpath": path})
                assert response.status == 200 and response.body() == (store / path).read_bytes() == files[path]
            assert page.request.get(detail).json()["result"] == result

        def release_post(req):
            return req.method == "POST" and req.url == free

        sent = []
        page.on("request", lambda req: sent.append(req.post_data_json) if release_post(req) else None)
        _open(page, base)
        assert_readable(files)
        close_place(page)
        page.locator('[data-nav-page="dashboard"]').click()
        page.locator('[data-dashboard-tab="storage"]').click()
        page.locator("[data-storage-door]").click()
        tray = page.locator("[data-storage-tray]")
        opener = tray.locator("[data-free-payload-open]")
        expect(opener).to_be_visible(timeout=60_000)
        with page.expect_response(lambda answer: "/api/storage/free/items" in answer.url and "view=manual" in answer.url) as listed:
            opener.click()
        [offered] = listed.value.json()["items"]
        row = tray.locator("[data-free-payload-item]")
        expect(row).to_have_count(1)
        expect(row).to_contain_text("The original rows cannot be examined again.")
        pick = row.locator("[data-free-manual-pick]")
        expect(pick).not_to_be_checked()
        row.locator('details[data-key^="payload-files-"] > summary').click()
        row.locator('details[data-key^="payload-stays-"] > summary').click()
        for path in files:
            if path.endswith("control.bin"):
                expect(row).not_to_contain_text(path)
            else:
                expect(row).to_contain_text(path)
        expect(row).to_contain_text("Cannot recount these rows.")
        expect(row).to_contain_text("the task’s own answer")
        # The sizes the server read for the file are this file's own stat, whatever the platform reports (a Windows
        # stat has no block count), and the screen and the dialog draw them in the app's own format.
        [listed_file] = offered["manual"]["files"]
        observed = os.stat(store / snapshot)
        blocks = getattr(observed, "st_blocks", None)
        assert (listed_file["path"], listed_file["bytes"], listed_file.get("allocated_bytes")) == (
            snapshot, observed.st_size, None if blocks is None else blocks * 512), listed_file
        sizes = page.evaluate("""async ({ bytes, allocated }) => {
            const { formatBytes } = await import('/static/modules/storage_format.js');
            return `File size ${formatBytes(bytes)} · ${allocated === null ? 'On-disk size unknown' : `On disk ${formatBytes(allocated)}`}`;
        }""", {"bytes": listed_file["bytes"], "allocated": listed_file.get("allocated_bytes")})
        expect(row.locator('[data-i18n-fmt="storage.free.payload.size"]')).to_have_text(sizes)
        expect(row.locator('[data-i18n-fmt="storage.free.payload.item"]')).to_contain_text(f"{sizes} · 1 file")
        key = row.get_attribute("data-free-payload-item")
        plan = page.request.get(base + "/api/storage").json()["free"]["plan"]
        selection = {"plan": plan, "manual": [key]}
        pick.check()
        expect(tray.locator('[data-i18n-fmt="storage.free.picked"]')).to_have_text(f"1 of 1 chosen · {sizes}")
        go = tray.locator("[data-free-payload-go]")
        go.click()
        dialog = page.locator('[role="dialog"]:not(#place-window):visible')
        expect(dialog.locator("[data-confirm-body]")).to_contain_text("This deletes the chosen file for good; it cannot be checked again.")
        expect(dialog.locator("[data-confirm-body]")).to_contain_text(f"{sizes}. {SHARED}")
        assert _goes(dialog) == [(f"1 file · {sizes}", [offered["name"], "The original rows cannot be examined again.",
                                                         f"{snapshot} · {sizes}"])]
        dialog.get_by_role("button", name="Cancel", exact=True).click()
        expect(dialog).not_to_be_visible()
        assert sent == []
        refused = page.request.post(free, data=selection).json()
        assert refused["started"] is False and refused["reason"] == "loss_not_accepted"
        assert_readable(files)

        go.click()
        with page.expect_response(lambda response: release_post(response.request)) as receipt:
            dialog.get_by_role("button", name="Release 1 file", exact=True).click()
        assert receipt.value.status == 202 and receipt.value.json()["started"]
        assert sent == [{**selection, "accept_loss": True}]
        def poll_free_settled():
            response = page.request.get(base + "/api/storage")
            assert response.status == 200, f"GET /api/storage returned {response.status}"
            body = response.json()
            assert isinstance(body, dict) and isinstance(body.get("free"), dict), body
            free_state = body["free"]
            if free_state.get("plan") == plan and free_state.get("state") in {"done", "failed", "stopped"}:
                return free_state
            return None

        settled = wait_until(
            poll_free_settled,
            timeout=60,
            message=f"storage free plan {plan!r} did not reach a terminal state within 60s",
            interval=0.25,
        )
        assert settled["state"] == "done" and settled["run"]["done"] == 1 and settled["run"]["includes_payloads"] is True, settled
        assert not (store / snapshot).exists()
        # Its result row as the real outcome sends it (no `manual`): the moved file's own size, labelled, never bare.
        each = tray.locator('[data-free-disclosure="each"] > summary')
        expect(each).to_be_visible(timeout=60_000)
        each.click()
        outcome = tray.locator("[data-outcome]")
        expect(outcome).to_have_count(1, timeout=60_000)
        went = page.evaluate("""async (bytes) => (await import('/static/modules/storage_format.js')).formatBytes(bytes)""",
                             len(files[snapshot]))
        expect(outcome.locator('[data-i18n-fmt="storage.free.payload.result"]')).to_have_text(f"Size of moved files: {went}")
        expect(outcome.locator('[data-i18n-fmt="storage.size"]')).to_have_count(0)
        lost = page.request.get(f"{detail}/artifacts/{PurePosixPath(snapshot).name}", params={"relpath": snapshot})
        assert lost.status == 410 and lost.json()["reason_code"] == "artifact_released"
        assert_readable(files.keys() - {snapshot})
        assert not errors, errors
