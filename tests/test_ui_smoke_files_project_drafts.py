"""Real Files/Project consumers with deterministic gateway replies and no paid work."""

from __future__ import annotations

import base64
import json
import os
import pathlib
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse, urlsplit

import pytest

from ouroboros import projects_registry as registry
from tests._shell_navigation import HOLD_CLOSING, LET_CLOSE, close_place, open_nav, rest
from tests._shared import LINE_END_SCALES, press_native_clear, producer_evidence_dir
from tests.test_subscription_setup_browser import subscription_ui  # noqa: F401  pytest fixture: the real SPA over a static server
from tests.test_ui_document_reader_browser import set_glyph
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401
from tests.ui_console_errors import record_console_errors, record_failed_loads, unexpected_console_errors


pytestmark = [pytest.mark.ui_browser]


def _browser(pw, engine):
    try:
        return getattr(pw, engine).launch(headless=True)
    except Exception as exc:
        if "Executable doesn't exist" in str(exc):
            pytest.skip(f"Installed {engine} unavailable: {exc}")
        raise


def _capture(page, name):
    evidence = os.environ.get("OUROBOROS_BROWSER_EVIDENCE_OUT")
    if evidence:
        destination = Path(evidence)
        destination.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(destination / f"{name}.png"))


ORIGINAL = "Original file contents\nSecond line\n"


def _files_gateway(page, extra=()):
    page.on("pageerror", lambda error: print(f"Files browser error: {error}"))
    fixture = {
        "writes": [], "pending": [], "hold_write": False,
        "write_error": "", "list_error": "",
        "uploads": 0, "upload_error": "Upload refused.", "directories": [], "deleted": [],
        "hold_navigation": False, "pending_navigation": [],
        "hold_operation": "", "pending_operations": [], "transfers": [], "list_paths": [], "upload_paths": [],
        "created": [],  # each upload's folder, name and text; a new file's Save is one
        "taken": set(),  # names an upload finds in its folder and is refused for
        "content": {},  # a file's text as it was saved last, by this page or by another client meanwhile
        "links": {},  # an entry that is a link, and the file it leads to: a read answers with that one
        "sizes": {},  # explicit byte counts for cases that exercise units
        "folders": {"docs": []},
        "truncated": False,  # the folder listed holds only part of its entries
        "breadcrumb": [{"name": "Workspace", "path": "."}],  # the location every folder's reply carries
        "conflict": None,  # the 409 body a writer (mkdir, upload, transfer) answers with instead of its work
    }
    root = "/workspace/" + "long-project-name-" * 5
    names = ["sample.txt", "other.txt", "unreadable.txt", "picture.png", "paper.pdf", "archive.bin", "large.txt", *extra]

    def reply(route):
        url = urlparse(route.request.url)
        path = parse_qs(url.query).get("path", ["."])[0]
        if url.path.endswith("/list"):
            fixture["list_paths"].append(path)
            if fixture["list_error"]:
                route.fulfill(status=503, json={"error": fixture["list_error"]})
                return
            entries = ([{"name": name, "path": name, "type": "file", "size": fixture["sizes"].get(name, 31)} for name in names]
                       + [{"name": name, "path": name, "type": "dir"} for name in fixture["folders"]]
                       ) if path == "." else fixture["folders"].get(path, [])
            data = {
                "path": path, "parent_path": ".", "root_path": root,
                "display_path": root if path == "." else f"{root}/{path}",
                "breadcrumb": fixture["breadcrumb"], "entries": entries,
            }
            if fixture["truncated"]:
                data["truncated"] = True
            if fixture["hold_navigation"] and path == "docs":
                fixture["pending_navigation"].append((route, data))
            else:
                route.fulfill(json=data)
        elif url.path.endswith("/read"):
            path = fixture["links"].get(path, path)
            if path == "unreadable.txt":
                route.fulfill(status=403, json={"error": "File is unavailable."})
                return
            payload = {"path": path, "name": path, "size": fixture["sizes"].get(path, 31), "root_path": root,
                       "display_path": f"{root}/{path}", "is_text": True,
                       "content": fixture["content"].get(path, ORIGINAL)}
            if path in {"picture.png", "paper.pdf", "archive.bin"}:
                payload.update(is_text=False, content="")
            if path == "picture.png":
                payload.update(is_image=True, media_type="image/png", content_url="/api/files/content?path=picture.png")
            if path == "paper.pdf":
                payload.update(is_pdf=True, content_url="/api/files/content?path=paper.pdf")
            if path == "large.txt":
                payload.update(truncated=True)
            if fixture["hold_navigation"] and path == "other.txt":
                fixture["pending_navigation"].append((route, payload))
            else:
                route.fulfill(json=payload)
        elif url.path.endswith("/write"):
            payload = route.request.post_data_json
            stands = fixture["content"].get(payload["path"], ORIGINAL)
            if payload.pop("expected", stands) != stands != payload["content"]:
                route.fulfill(status=409, json={"error": "File was changed", "code": "file_changed", "name": payload["path"]})
                return
            fixture["writes"].append(payload)
            if fixture["hold_write"]:
                fixture["pending"].append(route)
            elif fixture["write_error"]:
                route.fulfill(status=400, json={"error": fixture["write_error"]})
            else:
                fixture["content"][payload["path"]] = payload["content"]
                route.fulfill(json={"path": payload["path"], "name": payload["path"].split("/")[-1],
                                    "display_path": f'{root}/{payload["path"]}', "size": len(payload["content"])})
        elif url.path.endswith("/mkdir"):
            fixture["directories"].append(route.request.post_data_json)
            if fixture["conflict"]:
                route.fulfill(status=409, json=fixture["conflict"])
            else:
                route.fulfill(json={"path": "created-dir", "name": "created-dir", "type": "dir"})
        elif url.path.endswith("/upload"):
            fixture["uploads"] += 1
            body = route.request.post_data_buffer.decode("utf-8")
            sent = dict(re.findall(r'name="(path|name)"\r\n\r\n([^\r]*)', body))
            text = re.search(r'filename="[^\r]*\r\n(?:[^\r]+\r\n)*\r\n(.*?)\r\n--', body, re.S).group(1)
            fixture["upload_paths"].append(sent["path"])
            fixture["created"].append({**sent, "content": text})
            if fixture["conflict"]:
                route.fulfill(status=409, json=fixture["conflict"])
            elif fixture["upload_error"]:
                route.fulfill(status=400, json={"error": fixture["upload_error"]})
            elif sent["name"] in fixture["taken"]:
                route.fulfill(status=409, json={"error": f'File already exists: {sent["name"]}',
                                                "code": "path_already_exists", "name": sent["name"]})
            else:
                landed = "upload.txt" if sent["name"] in names else sent["name"]  # one row more, whatever was dropped
                names.append(landed)
                data = {"path": landed, "name": landed, "size": len(text.encode("utf-8"))}
                if fixture["hold_write"]:
                    fixture["pending"].append(route)
                elif fixture["hold_operation"] == "upload":
                    fixture["pending_operations"].append((route, data))
                else:
                    route.fulfill(json=data)
        elif url.path.endswith("/transfer"):
            fixture["transfers"].append(route.request.post_data_json)
            data = {"path": "other-copy.txt", "name": "other-copy.txt", "type": "file"}
            if fixture["conflict"]:
                route.fulfill(status=409, json=fixture["conflict"])
            elif fixture["hold_operation"] == "transfer":
                fixture["pending_operations"].append((route, data))
            else:
                route.fulfill(json=data)
        elif url.path.endswith("/delete"):
            deleted = route.request.post_data_json["path"]
            fixture["deleted"].append(deleted)
            names.remove(deleted)
            data = {"path": deleted, "type": "file", "ok": True}
            if fixture["hold_operation"] == "delete":
                fixture["pending_operations"].append((route, data))
            else:
                route.fulfill(json=data)
        elif url.path.endswith("/content"):
            if path == "picture.png":
                route.fulfill(content_type="image/png", body=base64.b64decode(
                    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                ))
            else:
                route.fulfill(status=200, body="", content_type="application/pdf")
        else:
            route.fulfill(status=404, json={"error": "Unexpected file operation in this case."})

    page.route("**/api/files/**", reply)
    return fixture


def _same_draft(page, value, selection=None):
    assert page.evaluate("window.filesEditor === document.querySelector('.files-editor')")
    assert page.locator(".files-editor").input_value() == value
    if selection:
        assert page.locator(".files-editor").evaluate("el => [el.selectionStart, el.selectionEnd]") == selection


def _files_requests(page):
    """Every request the page makes to the Files API, as `METHOD path`, in order: a language change asks for none."""
    asked = []

    def take(request):
        path = urlparse(request.url).path
        if path.startswith("/api/files/"):
            asked.append(f"{request.method} {path}")

    page.on("request", take)
    return asked


def _drop_file(page, name="upload.txt"):
    page.evaluate("""(name) => {
        const transfer = new DataTransfer();
        transfer.items.add(new File(['upload body'], name, {type:'text/plain'}));
        document.querySelector('.files-layout').dispatchEvent(new DragEvent('drop', {
            bubbles:true, cancelable:true, dataTransfer:transfer,
        }));
    }""", name)


# What a person can name a file: markup, a placeholder of ours, a replacement pattern, another language's words.
MARKED = "Отчёт <b>x {name} {detail} $& $1.txt"
LEAKS = ("Отчёт", "<b>", "$&", "$1")  # in no key and no context a page reports: a report names a template, never a name
SENTINEL = "ПЕРЕПИСАНО ОВЕРЛЕЕМ"
# Words of Files an install in Russian knows. Left out on purpose: "File already exists: {name}",
# "Uploading {name} into {path}…" and COPY_OPENED (templates its memory lacks).
COPY_OPENED = "Opened a copy of {name}, saved to {path}. Changes made there stay in that copy."
RU = {
    "Request failed: {detail}": "Запрос не выполнен: {detail}",
    "Path already exists: {name}": "Путь уже существует: {name}",
    "Upload complete: {names} in {path}.": "Загружено: {names} в {path}.",
    'Delete "{name}"? This cannot be undone.': "Удалить «{name}»? Это нельзя отменить.",
    "File deleted: {name}.": "Файл удалён: {name}.",
    "{name} saved to {path}.": "{name} сохранён в {path}.",
    "Downloads": "Загрузки",
    "{count} bytes": "{count} байт",
    "editable": "можно править",
}


def _language_over(page):
    """The gateway's reading of the interface language answers what the returned dict holds when it is asked, so a read
    after a socket opens (app.js) never takes a choice back; `_say_in` writes the dict and has the page read it."""
    interface = {"language": "en", "english": True, "entries": {}}
    page.route(lambda url: urlparse(url).path == "/api/ui/i18n", lambda route: route.fulfill(json=interface))
    return interface


def _say_in(page, interface, tag, final_lines=(), scoped=None):
    """The language changes under the open page, which is not read again. The memory holds RU and, for each line as it
    is finally said, a sentinel: an overlay that read such a line again would paint the sentinel over it. `scoped` adds
    pins the memory keeps for one element (`word + "\\x1f" + selector`), as an import saved them."""
    entries = {**RU, **dict.fromkeys(final_lines, SENTINEL)} if tag != "en" else {}
    interface.clear()
    interface.update(language=tag, english=tag == "en", entries={key: {"text": text} for key, text in entries.items()})
    if tag != "en":
        interface["entries"].update({key: {"text": text, "provenance": "imported"} for key, text in (scoped or {}).items()})
    page.evaluate("() => import('/static/modules/i18n.js').then((i18n) => i18n.refreshDictionary())")
    page.wait_for_function("(tag) => document.documentElement.lang === tag", arg=tag)
    page.evaluate("() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))")


def _watch_misses(page):
    """The reports the page sends about words its translation memory lacks (POST /api/ui/i18n/missing), as posted."""
    posted = []

    def take(route):
        posted.append(route.request.post_data_json)
        route.fulfill(json={"ok": True})

    page.route("**/api/ui/i18n/missing", take)
    return posted


def _reported(page, posted):
    """Everything reported so far, after the page sends what it holds: (language, key, context) for each template."""
    page.evaluate("() => import('/static/modules/i18n.js').then((i18n) => i18n.flushMisses())")
    return [(sent["language"], item["key"], item["context"]) for sent in posted for item in sent["items"]]


def _asked_for(reported, *, leaks):
    """{template: its context without the page} — and no report of a template the memory knows or that holds a name."""
    asked = {key: {name: value for name, value in context.items() if name != "page"} for _, key, context in reported}
    assert not set(RU) & set(asked), "a template the memory knows was asked for again"
    assert not [row for row in reported if any(mark in json.dumps(row, ensure_ascii=False) for mark in leaks)]
    return asked


# The sample file's row as drawn, kept to see that a language change says its size where the row stands.
SAMPLE_ROW = "document.querySelector('#files-list [data-path=\"sample.txt\"]')"
MARK_SAMPLE_ROW = f"() => {{ window.sampleRow = {SAMPLE_ROW}; }}"
SAMPLE_ROW_KEPT = f"() => {SAMPLE_ROW} === window.sampleRow"
# What the page shows at this moment as the status line, the preview's meta line and the sample row's size, read from the
# document itself, which also answers while Files is put away.
FILES_WORDS = f"""() => [document.querySelector('#files-preview-status').textContent,
    document.querySelector('#files-preview-meta').textContent, {SAMPLE_ROW}.querySelector('.files-entry-size').textContent]"""
# An owner's or an import's pin for the status line alone: the sentence is fixed, the memory scopes its words to the line.
SAVED_ON_ITS_LINE = 'Saved.\x1f#files-preview-status[data-tone="ok"]'


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_an_edit_saves_every_byte_it_did_not_touch(direct_server_with_data, engine):  # noqa: F811
    """A table as Excel saves it: a mark at the start, rows that end in \\r\\n, a bare \\n inside a cell. A text field
    keeps only \\n, and what is typed first would land before the mark: one cell changed, everything else as it was. The
    row pressed is a link, and the text goes to the file it was read from."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            fixture = _files_gateway(page)
            fixture["links"]["sample.txt"] = "january.csv"
            fixture["content"]["january.csv"] = '\ufeffid;note\r\n1;"two\nlines"\r\n2;"y"\r\n'
            page.goto(direct_server_with_data["url"] + "/#files", wait_until="domcontentloaded")
            page.locator(".files-entry").filter(has_text="sample.txt").click()
            editor, save = page.locator(".files-editor"), page.locator("#files-save")
            expect(editor).to_have_value('id;note\n1;"two\nlines"\n2;"y"\n')
            editor.evaluate("el => { el.focus(); el.setSelectionRange(0, 0); }")
            page.keyboard.type("#")
            expect(save).to_be_enabled()
            page.keyboard.press("Backspace")
            expect(save).to_be_disabled()  # as it was: nothing to save
            page.keyboard.type("n")
            editor.evaluate("el => { const at = el.value.indexOf('lines'); el.setSelectionRange(at, at); }")
            page.keyboard.type("more")
            page.keyboard.press("Enter")
            editor.evaluate("el => { const at = el.value.length; el.setSelectionRange(at, at); }")
            page.keyboard.type("3")
            page.keyboard.press("Enter")
            # The cell with its own breaks deleted and brought back by the field's own undo, while the other edits stand.
            # Playwright's WebKit on a Mac takes back everything typed as one step, over a bare field too: not tried there.
            if (engine, sys.platform) != ("webkit", "darwin"):
                whole = editor.input_value()
                editor.evaluate("el => el.setSelectionRange(el.value.indexOf('two'), el.value.indexOf('lines') + 5)")
                page.keyboard.press("Delete")
                assert "two" not in editor.input_value()
                editor.evaluate("() => document.execCommand('undo')")
                expect(editor).to_have_value(whole)
            save.click()
            expect(page.locator("#files-preview-status")).to_have_text("Saved.")
            assert [(write["path"], write["content"]) for write in fixture["writes"]] == [
                ("january.csv", '\ufeffnid;note\r\n1;"two\nmore\nlines"\r\n2;"y"\r\n3\r\n')]
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_files_retains_document_and_submits_one_write(direct_server_with_data, engine):  # noqa: F811
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            fixture = _files_gateway(page)
            page.goto(direct_server_with_data["url"] + "/#files", wait_until="domcontentloaded")
            # A file's row wears the set's document and a folder's its folder, read as drawn; the folder's chevron
            # points to the line's end, mirrored right to left (DESIGN §10 "Icons").
            for name, glyph in (("sample.txt", "document-20-filled"), ("docs", "folder-20-filled")):
                drawn = page.locator(".files-entry").filter(has_text=name).locator(".files-entry-icon > svg > path")
                expect(drawn).to_have_attribute("d", set_glyph(glyph))
            chevron = page.locator(".files-entry").filter(has_text="docs").locator(".files-entry-chevron > svg")
            assert chevron.evaluate(LINE_END_SCALES) == ["none", "-1 1"], engine
            page.locator(".files-entry").filter(has_text="sample.txt").click()
            editor = page.get_by_role("textbox", name="File contents", exact=True)
            editor.fill("Draft before save\nKeep this text.")
            editor.evaluate("el => { window.filesEditor = el; el.setSelectionRange(2, 8); }")
            page.locator("#files-refresh").click()
            expect(page.locator(".files-entry.selected")).to_contain_text("sample.txt")
            _same_draft(page, "Draft before save\nKeep this text.", [2, 8])
            expect(page.locator("#files-save")).to_be_enabled()

            for action in ["copy", "move"]:
                page.locator(".files-entry").filter(has_text="other.txt").click(button="right")
                page.locator(f'#files-context-menu [data-action="{action}"]').click()
                expect(page.locator("#files-preview-status")).to_contain_text(f"{action.title()} ready")
                _same_draft(page, "Draft before save\nKeep this text.", [2, 8])
                expect(page.locator(".files-entry.selected")).to_contain_text("sample.txt")
                expect(page.locator("#files-save")).to_be_enabled()

            row = page.locator(".files-entry").filter(has_text="other.txt")
            row.focus()
            row.press("Shift+F10")
            expect(page.get_by_role("menuitem", name="Download", exact=True)).to_be_focused()
            page.keyboard.press("ArrowDown")
            expect(page.get_by_role("menuitem", name="Copy", exact=True)).to_be_focused()
            page.keyboard.press("End")
            expect(page.get_by_role("menuitem", name="Delete", exact=True)).to_be_focused()
            page.keyboard.press("Home")
            expect(page.get_by_role("menuitem", name="Download", exact=True)).to_be_focused()
            page.keyboard.press("Escape")
            expect(page.locator("#files-context-menu")).to_be_hidden()
            expect(row).to_be_focused()
            row.press("Shift+F10")
            page.keyboard.press("End")
            page.keyboard.press("Enter")
            page.get_by_role("button", name="Stay", exact=True).click()
            expect(row).to_be_focused()
            _same_draft(page, "Draft before save\nKeep this text.")

            close_place(page)
            page.locator("#nav-projects-add").click()
            page.locator("[data-np-name]").fill("Keep name")
            page.locator("[data-np-name]").press("Home")
            page.locator("[data-np-name]").press("Delete")
            expect(page.locator(".confirm-dialog-backdrop")).to_have_count(0)
            expect(page.locator(".new-project-backdrop")).to_be_visible()
            page.keyboard.press("Escape")
            open_nav(page, "files")
            _same_draft(page, "Draft before save\nKeep this text.")

            page.evaluate("""() => {
                window.downloadCalls = [];
                window.pywebview = {api: {download_file_to_downloads: async (...args) => {
                    window.downloadCalls.push(args); return {ok:true, path:'/Downloads/sample.txt'};
                }}};
                document.querySelector('.files-editor').dispatchEvent(new Event('input'));  // the page looks at its shell again
            }""")
            page.locator("#files-download").click()
            expect(page.locator("#files-preview-status")).to_contain_text("saved to /Downloads/sample.txt")
            page.locator("#files-open-external").click()
            expect(page.locator("#files-preview-status")).to_have_text(COPY_OPENED.format(name="sample.txt", path="/Downloads/sample.txt"))
            _same_draft(page, "Draft before save\nKeep this text.", [2, 8])
            assert page.evaluate("window.downloadCalls.map(call => call[2])") == [False, True]

            page.locator("#files-new-dir").click()
            page.locator("[data-confirm-input]").fill("created-dir")
            page.get_by_role("button", name="Create", exact=True).click()
            expect(page.locator("#files-preview-status")).to_contain_text("Folder created-dir created")
            _same_draft(page, "Draft before save\nKeep this text.", [2, 8])
            assert fixture["directories"] == [{"path": ".", "name": "created-dir"}]

            _drop_file(page)
            page.get_by_role("button", name="Discard", exact=True).click()
            expect(page.locator("#files-preview-status")).to_contain_text("Upload refused")
            _same_draft(page, "Draft before save\nKeep this text.")
            assert fixture["uploads"] == 1

            page.locator(".files-entry").filter(has_text="docs").click()
            page.get_by_role("button", name="Stay", exact=True).click()
            _same_draft(page, "Draft before save\nKeep this text.", [2, 8])
            expect(page.locator(".files-entry.selected")).to_contain_text("sample.txt")
            expect(page.locator("#files-save")).to_be_enabled()

            page.locator(".files-entry").filter(has_text="unreadable.txt").click()
            page.get_by_role("button", name="Discard", exact=True).click()
            expect(page.locator("#files-preview-status")).to_contain_text("File is unavailable")
            _same_draft(page, "Draft before save\nKeep this text.")
            expect(page.locator(".files-entry.selected")).to_contain_text("sample.txt")

            page.locator("#files-new-file").click()
            page.get_by_role("button", name="Discard", exact=True).click()
            name = page.get_by_role("textbox", name="File name", exact=True)
            name.fill("missing/notes.txt")
            editor.fill("New file draft")
            editor.evaluate("el => { window.filesEditor = el; el.setSelectionRange(3, 6); }")
            fixture["upload_error"] = "Path not found: ./missing"
            page.locator("#files-save").click()
            expect(page.locator("#files-preview-status")).to_contain_text("Path not found: ./missing")
            _same_draft(page, "New file draft", [3, 6])
            text = "New file draft" if engine == "chromium" else ""  # WebKit shows a request held here without its file's bytes
            assert fixture["created"][-1] == {"path": "./missing", "name": "notes.txt", "content": text}
            assert name.input_value() == "missing/notes.txt"
            expect(name).to_be_enabled()
            expect(page.locator("#files-save")).to_be_enabled()
            _capture(page, f"files-{engine}-failed-save")

            # A name another file has: said by its name, nothing written over it, the draft and its name kept.
            fixture.update(upload_error="", taken={"other.txt"})
            name.fill("other.txt")
            page.locator("#files-save").click()
            expect(page.locator("#files-preview-status")).to_have_text("File already exists: other.txt")
            _same_draft(page, "New file draft")
            assert (name.input_value(), fixture["writes"]) == ("other.txt", [])
            _capture(page, f"files-{engine}-taken-name")

            fixture["hold_write"] = True
            name.fill("notes.txt")
            editor.focus()
            editor.press("Control+s")
            expect(page.locator("#files-save")).to_be_disabled()
            expect(name).to_be_disabled()
            editor.press("Control+s")
            editor.evaluate("el => el.dispatchEvent(new KeyboardEvent('keydown', {key:'s', ctrlKey:true, repeat:true, bubbles:true, cancelable:true}))")
            editor.fill("Newer text typed while saving")
            assert len(fixture["pending"]) == 1
            assert fixture["created"][-1] == {"path": ".", "name": "notes.txt", "content": text}
            fixture["content"]["notes.txt"] = "New file draft"
            fixture["pending"].pop().fulfill(json={"path": "notes.txt", "name": "notes.txt", "size": 14})
            expect(page.locator("#files-preview-status")).to_contain_text("Newer edits are still unsaved")
            _same_draft(page, "Newer text typed while saving")
            expect(page.locator("#files-save")).to_be_enabled()
            assert name.count() == 0

            fixture["hold_write"] = False
            editor.press("Meta+s")
            expect(page.locator("#files-preview-status")).to_have_text("Saved.")
            expect(page.locator("#files-save")).to_be_disabled()
            assert fixture["writes"] == [{"path": "notes.txt", "content": "Newer text typed while saving"}]
            editor.press("Meta+s")
            assert len(fixture["writes"]) == 1
            _same_draft(page, "Newer text typed while saving")

            editor.fill("Draft survives list error")
            fixture["list_error"] = "Directory temporarily unavailable."
            page.locator("#files-refresh").click()
            expect(page.locator("#files-preview-status")).to_contain_text("Directory temporarily unavailable")
            _same_draft(page, "Draft survives list error")
            expect(page.locator("#files-save")).to_be_enabled()
            # Another page keeps the draft for the return (owner 2026-11-03): no question, the same draft.
            open_nav(page, "dashboard")
            expect(page.locator("#page-dashboard")).to_have_class(re.compile(r"\bactive\b"))
            expect(page.get_by_role("button", name="Stay", exact=True)).to_have_count(0)
            open_nav(page, "files")
            expect(page.locator("#page-files")).to_have_class(re.compile(r"\bactive\b"))
            _same_draft(page, "Draft survives list error")

            fixture["list_error"] = ""
            fixture["upload_error"] = ""
            _drop_file(page)
            page.get_by_role("button", name="Discard", exact=True).click()
            expect(page.locator("#files-preview-meta")).to_contain_text("Upload complete")
            uploaded = page.locator(".files-entry").filter(has_text="upload.txt")
            uploaded.click()
            expect(page.locator(".files-editor")).to_have_value("Original file contents\nSecond line\n")
            expect(page.locator("#files-save")).to_be_disabled()
            uploaded.focus()
            uploaded.press("Delete")
            page.get_by_role("button", name="Delete", exact=True).click()
            expect(uploaded).to_have_count(0)
            expect(page.locator("#files-preview-status")).to_contain_text("File deleted")
            expect(page.locator("#files-download")).to_be_hidden()
            expect(page.locator("#files-save")).to_be_hidden()
            assert [sent["name"] for sent in fixture["created"]] == ["upload.txt", "notes.txt", "other.txt", "notes.txt", "upload.txt"]
            assert fixture["deleted"] == ["upload.txt"]

            page.locator(".files-entry").filter(has_text="sample.txt").click()
            editor.fill("Draft before navigation")
            editor.evaluate("el => { window.filesEditor = el; }")
            fixture["hold_navigation"] = True
            for target in ["other.txt", "docs"]:
                page.locator(".files-entry").filter(has_text=target).click()
                page.get_by_role("button", name="Discard", exact=True).click()
                editor.fill(f"New edits while {target} loads")
                assert len(fixture["pending_navigation"]) == 1
                pending, payload = fixture["pending_navigation"].pop()
                pending.fulfill(json=payload)
                expect(page.locator("#files-preview-status")).to_contain_text("New edits kept")
                _same_draft(page, f"New edits while {target} loads")
                expect(page.locator(".files-entry.selected")).to_contain_text("sample.txt")
                expect(page.locator("#files-save")).to_be_enabled()
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_files_late_mutations_keep_newer_work(direct_server_with_data, engine):  # noqa: F811
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            for operation in ["upload", "transfer", "delete"]:
                for newer in ["typing", "selection", "directory"]:
                    page = browser.new_page(viewport={"width": 1280, "height": 800})
                    fixture = _files_gateway(page)
                    fixture.update(hold_operation=operation, upload_error="")
                    page.goto(direct_server_with_data["url"] + "/#files", wait_until="domcontentloaded")
                    page.locator(".files-entry").filter(has_text="sample.txt").click()
                    editor = page.locator(".files-editor")
                    editor.fill("Initial draft")
                    if operation == "upload":
                        _drop_file(page)
                    else:
                        page.locator(".files-entry").filter(has_text="other.txt").click(button="right")
                        if operation == "transfer":
                            page.locator('#files-context-menu [data-action="copy"]').click()
                            page.locator("#files-paste").click()
                        else:
                            page.locator('#files-context-menu [data-action="delete"]').click()
                    page.get_by_role("button", name="Discard", exact=True).click()
                    if operation == "delete":
                        page.get_by_role("button", name="Delete", exact=True).click()
                    expect(page.locator(".confirm-dialog-backdrop")).to_have_count(0)
                    assert len(fixture["pending_operations"]) == 1
                    if newer == "selection":
                        page.locator(".files-entry").filter(has_text="large.txt").click()
                        page.get_by_role("button", name="Discard", exact=True).click()
                        expect(page.locator("#files-preview-path")).to_contain_text("large.txt")
                    elif newer == "directory":
                        page.locator(".files-entry").filter(has_text="docs").click()
                        page.get_by_role("button", name="Discard", exact=True).click()
                        # The folder opened (its list starts with the way up); the preview keeps no header until a
                        # file is chosen.
                        expect(page.locator("#files-list .files-entry.parent-link")).to_have_count(1)
                        expect(page.locator(".files-preview-header")).to_be_hidden()
                    else:
                        editor.fill("Newer input while action is pending")
                        editor.evaluate("el => {window.filesEditor = el; el.setSelectionRange(4, 9);}")
                    page.locator("#files-preview-content").evaluate("el => {window.pendingPreview = el.firstChild;}")
                    expected_path = page.locator("#files-preview-path").inner_text()
                    list_count = len(fixture["list_paths"])
                    fixture["folders"]["came meanwhile"] = []
                    pending, data = fixture["pending_operations"].pop()
                    pending.fulfill(json=data)
                    expected_status = {"upload": "Upload complete", "transfer": "Copied", "delete": "File deleted"}[operation]
                    expect(page.locator("#files-preview-status")).to_contain_text(expected_status)
                    # The folder on screen learns what was done, and what was opened there stays; another folder is left alone.
                    expect(page.locator(".files-entry").filter(has_text="came meanwhile")).to_have_count(0 if newer == "directory" else 1)
                    assert page.locator("#files-preview-path").inner_text() == expected_path
                    assert page.evaluate("window.pendingPreview === document.querySelector('#files-preview-content').firstChild")
                    if newer == "typing":
                        _same_draft(page, "Newer input while action is pending", [4, 9])
                        expect(page.locator("#files-save")).to_be_enabled()
                    elif newer == "directory":
                        assert len(fixture["list_paths"]) == list_count, "Completion must not cancel/navigate the newer view"
                    if operation == "transfer":
                        assert fixture["transfers"] == [{"source_path": "other.txt", "destination_dir": ".", "mode": "copy"}]
                    if operation == "upload":
                        assert fixture["uploads"] == 1
                        assert fixture["upload_paths"] == ["."]
                    if operation == "delete":
                        assert fixture["deleted"] == ["other.txt"]
                    if operation == "upload" and newer == "typing":
                        _capture(page, f"files-{engine}-late-upload-draft")
                    page.close()
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_files_preview_modes_keep_write_capability_honest(direct_server_with_data, engine):  # noqa: F811
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            fixture = _files_gateway(page)
            page.goto(direct_server_with_data["url"] + "/#files", wait_until="domcontentloaded")
            for filename, selector in [("picture.png", ".files-preview-image"), ("paper.pdf", ".files-preview-frame"),
                                       ("archive.bin", "#files-preview-content"), ("large.txt", "#files-preview-content")]:
                page.locator(".files-entry").filter(has_text=filename).click()
                expect(page.locator("#files-preview-path")).to_contain_text(filename)
                expect(page.locator(selector)).to_be_visible()
                expect(page.locator("#files-save")).to_be_hidden()
                expect(page.locator("#files-download")).to_be_visible()
                expect(page.locator("#files-open-external")).to_be_hidden()  # a browser has no program to open it in
                assert page.locator(".files-editor").count() == 0
            assert fixture["writes"] == []
            assert "truncated" in page.locator("#files-preview-meta").inner_text()
        finally:
            browser.close()


def test_files_collisions_are_said_from_their_code_and_name_in_either_language(files_ui):
    from playwright.sync_api import expect

    page = files_ui["new_page"](viewport={"width": 1280, "height": 800})
    fixture = _files_gateway(page, extra=[MARKED])
    files_asked = _files_requests(page)
    interface, posted = _language_over(page), _watch_misses(page)
    page.goto(files_ui["url"] + "/", wait_until="domcontentloaded")
    page.locator('[data-nav-page="files"]').click()
    status, meta, rows = page.locator("#files-preview-status"), page.locator("#files-preview-meta"), page.locator(".files-entry")
    expect(rows.filter(has_text=MARKED)).to_be_visible()

    def new_folder():
        page.locator("#files-new-dir").click()
        page.locator("[data-confirm-input]").fill(MARKED)
        page.get_by_role("button", name="Create", exact=True).click()

    def copy_and_paste():
        rows.filter(has_text=MARKED).click(button="right")
        page.locator('#files-context-menu [data-action="copy"]').click()
        page.locator("#files-paste").click()

    def collision(sentence):
        fixture["conflict"] = {"error": f"{sentence}: {MARKED}", "code": "path_already_exists", "name": MARKED}

    # English: each writer answers 409 with its code and the name it met; the line is the sentence it always was.
    for sentence, act in (("Path already exists", new_folder), ("Path already exists", copy_and_paste),
                          ("File already exists", lambda: _drop_file(page, MARKED))):
        collision(sentence)
        act()
        expect(status).to_have_text(f"{sentence}: {MARKED}")
        assert status.locator("*").count() == 0, "markup in a name is text"
    assert (len(fixture["directories"]), len(fixture["transfers"]), fixture["uploads"]) == (1, 1, 1)

    # A draft open while the language changes: the lines are said again where they stand, nothing is read again,
    # and the draft keeps its words, selection and focus.
    draft = "Draft kept\nacross the language change."
    rows.filter(has_text="sample.txt").click()
    editor = page.get_by_role("textbox", name="File contents", exact=True)
    editor.fill(draft)
    collision("Path already exists")
    new_folder()
    expect(status).to_have_text(f"Path already exists: {MARKED}")
    expect(meta).to_have_text("31 bytes · editable")
    editor.evaluate("el => { window.filesEditor = el; el.focus(); el.setSelectionRange(2, 8); }")
    page.evaluate(MARK_SAMPLE_ROW)
    sample_size = rows.filter(has_text="sample.txt").locator(".files-entry-size")
    expect(sample_size).to_have_text("31 bytes")
    held = (len(fixture["list_paths"]), len(fixture["directories"]), len(fixture["writes"]))
    reads = list(files_asked)
    typed, unknown = f"Путь уже существует: {MARKED}", f"File already exists: {MARKED}"
    # "31 байт" is a size cell's words too: an overlay that read a row's size again would paint the sentinel over it.
    finals = [typed, unknown, "31 байт · можно править", "31 байт"]

    def stands_as_drawn():
        """A language change drew no row again and asked the Files API for nothing; the draft keeps its words, selection and focus."""
        assert page.evaluate(SAMPLE_ROW_KEPT), "the row is the one drawn before: nothing was drawn again"
        _same_draft(page, draft, [2, 8])
        expect(editor).to_be_focused()
        expect(page.locator("#files-save")).to_be_enabled()
        assert (len(fixture["list_paths"]), len(fixture["directories"]), len(fixture["writes"])) == held
        assert files_asked == reads, "no request to the Files API followed the language change"

    _say_in(page, interface, "ru", finals)
    expect(status).to_have_text(typed)
    expect(meta).to_have_text("31 байт · можно править")
    expect(sample_size).to_have_text("31 байт")  # the list's size is said again where the row stands
    _capture(page, f"files-{files_ui['engine']}-localized-collision")
    stands_as_drawn()
    # English and Russian again, each time over the same open draft: the same facts, said where they stand.
    _say_in(page, interface, "en")
    expect(status).to_have_text(f"Path already exists: {MARKED}")
    expect(meta).to_have_text("31 bytes · editable")
    expect(sample_size).to_have_text("31 bytes")
    stands_as_drawn()
    _say_in(page, interface, "ru", finals)
    expect(status).to_have_text(typed)
    expect(meta).to_have_text("31 байт · можно править")
    expect(sample_size).to_have_text("31 байт")
    stands_as_drawn()

    # An older core and an unknown code: the answer reads as it came inside the static wrapper, never parsed.
    for body in ({"error": f"Path already exists: {MARKED}"},
                 {"error": f"Entry present: {MARKED}", "code": "something_new", "name": MARKED}):
        fixture["conflict"] = body
        new_folder()
        expect(status).to_have_text(f"Запрос не выполнен: {body['error']}")
        assert status.locator("*").count() == 0

    # The upload's template is one this memory lacks: its sentence stays English around the name as given, and
    # the template (never the name) is what the page reports.
    collision("File already exists")
    _drop_file(page, MARKED)
    page.get_by_role("button", name="Discard", exact=True).click()
    expect(status).to_have_text(unknown)
    reported = _reported(page, posted)
    asked = _asked_for(reported, leaks=LEAKS)
    assert {tag for tag, _, _ in reported} == {"ru"}
    assert asked["File already exists: {name}"] == {"source": "File already exists: {name}", "params": ["name"]}

    # Back in English the same facts read as they did, and nothing more is reported.
    _say_in(page, interface, "en")
    expect(status).to_have_text(f"File already exists: {MARKED}")
    expect(sample_size).to_have_text("31 bytes")
    collision("Path already exists")
    new_folder()
    expect(status).to_have_text(f"Path already exists: {MARKED}")
    assert _reported(page, posted) == reported



def test_files_results_and_native_downloads_are_said_again_from_the_facts_they_hold(files_ui):
    from playwright.sync_api import expect

    page = files_ui["new_page"](viewport={"width": 1280, "height": 800})
    fixture = _files_gateway(page, extra=[MARKED])
    fixture["upload_error"] = ""
    interface, posted = _language_over(page), _watch_misses(page)
    page.goto(files_ui["url"] + "/", wait_until="domcontentloaded")
    page.locator('[data-nav-page="files"]').click()
    status, meta, rows = page.locator("#files-preview-status"), page.locator("#files-preview-meta"), page.locator(".files-entry")
    marked = rows.filter(has_text=MARKED)
    expect(marked).to_be_visible()
    done, ru_done = f"Upload complete: {MARKED} in ..", f"Загружено: {MARKED} в .."
    ru_body, ru_deleted = f"Удалить «{MARKED}»? Это нельзя отменить.", f"Файл удалён: {MARKED}."
    where = "/Users/me/Мои файлы {name} $& $1/sample copy.txt"  # the host's path: no part of it is the file's name
    saved = f"sample.txt сохранён в {where}."
    finals = [ru_done, ru_body, ru_deleted, saved, "sample.txt сохранён в Загрузки."]

    # A finished upload is one fact said on the status line and on the preview's meta line, and both are said again.
    _drop_file(page, MARKED)
    expect(rows.filter(has_text="upload.txt")).to_be_visible()
    for line in (status, meta):
        expect(line).to_have_text(done)
    held = len(fixture["list_paths"])
    _say_in(page, interface, "ru", finals)
    for line in (status, meta):
        expect(line).to_have_text(ru_done)
    expect(page.locator(".files-entry.selected")).to_contain_text("upload.txt")
    _say_in(page, interface, "en")
    for line in (status, meta):
        expect(line).to_have_text(done)
    assert len(fixture["list_paths"]) == held

    # Delete, opened as a person opens it: its question says the name as given, is said again while it is open
    # with its focus where it was, and deletes nothing until it is answered.
    marked.click()
    expect(page.locator("#files-preview-path")).to_contain_text(MARKED)
    marked.focus()
    marked.press("Delete")
    body, confirm = page.locator("[data-confirm-body]"), page.locator("[data-confirm-ok]")
    expect(body).to_have_text(f'Delete "{MARKED}"? This cannot be undone.')
    expect(confirm).to_be_focused()
    _say_in(page, interface, "ru", finals)
    expect(body).to_have_text(ru_body)
    _capture(page, f"files-{files_ui['engine']}-localized-delete")
    expect(confirm).to_be_focused()
    assert fixture["deleted"] == []
    confirm.click()
    expect(marked).to_have_count(0)
    expect(status).to_have_text(ru_deleted)
    assert fixture["deleted"] == [MARKED]
    # The listing after a delete leaves no file chosen: the meta line is empty, and a language change leaves it so.
    expect(meta).to_have_text("")
    expect(page.locator(".files-preview-header")).to_be_hidden()
    held = len(fixture["list_paths"])
    _say_in(page, interface, "en")
    expect(status).to_have_text(f"File deleted: {MARKED}.")
    expect(meta).to_have_text("")
    assert len(fixture["list_paths"]) == held and fixture["deleted"] == [MARKED]

    # The desktop shell's download bridge (a stub) answers the real handler: the file's name and the host's path are
    # two values, so a swapped or unfilled one cannot pass; a bridge that names no path says the fixed fallback.
    page.evaluate("""(path) => {
        window.hostReply = {ok: true, path};
        window.pywebview = {api: {download_file_to_downloads: async () => window.hostReply}};
    }""", where)
    rows.filter(has_text="sample.txt").click()
    expect(page.locator("#files-download")).to_be_visible()
    _say_in(page, interface, "ru", finals)
    page.locator("#files-download").click()
    expect(status).to_have_text(saved)
    _say_in(page, interface, "en")
    expect(status).to_have_text(f"sample.txt saved to {where}.")
    _say_in(page, interface, "ru", finals)
    page.evaluate("() => { window.hostReply = {ok: true}; }")
    page.locator("#files-download").click()
    expect(status).to_have_text("sample.txt сохранён в Загрузки.")
    page.locator("#files-open-external").click()
    expect(status).to_have_text(COPY_OPENED.format(name="sample.txt", path="Загрузки"))
    # An app that can opens the file itself, and saves no copy.
    page.evaluate("() => { window.pywebview.api = {open_listed_file: async (path) => ({ok: path === 'sample.txt'})}; }")
    page.locator("#files-open-external").click()
    expect(status).to_have_text("Opened sample.txt externally.")
    asked = _asked_for(_reported(page, posted), leaks=LEAKS + ("Мои файлы", "sample copy"))
    assert asked[COPY_OPENED] == {"source": COPY_OPENED, "params": ["name", "path"]}


def test_files_refresh_says_the_mounted_note_and_mobile_back_preserves_the_folder_name(files_ui):
    from playwright.sync_api import expect

    page = files_ui["new_page"](viewport={"width": 390, "height": 800}, has_touch=True)
    page.set_default_timeout(7000)
    fixture = _files_gateway(page)
    folder = 'Settings › Files'
    fixture['folders'][folder] = [{'name': 'sample.txt', 'path': f'{folder}/sample.txt', 'type': 'file', 'size': 31}]
    interface, posted = _language_over(page), _watch_misses(page)
    page.goto(files_ui['url'] + '/', wait_until='domcontentloaded')
    # Open Files through the same shell navigation event as the other phone fixtures.
    page.evaluate("() => document.querySelector('[data-nav-page=\"files\"]').click()")
    folder_row = page.locator('.files-entry').filter(has_text=folder)
    expect(folder_row).to_be_visible()
    fixture['breadcrumb'] = _crumbs(['Workspace', folder])
    folder_row.click()
    sample = page.locator('.files-entry').filter(has_text='sample.txt').and_(page.locator('[data-path^="Settings"]'))
    expect(sample).to_be_visible()
    sentence = 'Choose a file to preview it.'
    note = page.locator('#files-preview-content .files-choose')
    _say_in(page, interface, 'ru', scoped={sentence + '\x1f#files-preview-content .files-choose': 'Выберите файл здесь.',
             'Files': 'Файлы', 'Settings': 'Настройки', 'Back to {place}': 'Назад: {place}'})
    expect(note).to_have_text('Выберите файл здесь.')
    note.evaluate('el => { window.beforeFilesNote = el; }')
    page.locator('#files-refresh').click()
    page.wait_for_function('() => !window.beforeFilesNote.isConnected')
    expect(note).to_have_text('Выберите файл здесь.')
    assert sentence not in {key for _, key, _ in _reported(page, posted)}
    sample.click()
    back = page.locator('#page-files [data-shell-back]')
    expect(back).to_have_attribute('aria-label', f'Назад: Файлы › {folder}')
    expect(back).to_have_attribute('title', f'Назад: Файлы › {folder}')
    back.click()
    expect(sample).to_be_visible()


def test_files_put_away_keeps_its_words_and_says_them_once_on_return_in_the_language_then_in_force(files_ui):
    """The status line, the preview's meta line and each row's size are said from facts the page holds. A pin the memory
    scopes to the status line answers at a real save and at a language change; with Files put away a language change
    writes none of its words, and Files shown again says them once, as they stand now, asking the Files API only for the
    open file, which another program may have saved meanwhile."""
    from playwright.sync_api import expect

    page = files_ui["new_page"](viewport={"width": 1280, "height": 800})
    fixture = _files_gateway(page)
    fixture["sizes"]["other.txt"] = 2048
    files_asked = _files_requests(page)
    interface, posted = _language_over(page), _watch_misses(page)
    page.goto(files_ui["url"] + "/", wait_until="domcontentloaded")
    page.locator('[data-nav-page="files"]').click()
    status, meta = page.locator("#files-preview-status"), page.locator("#files-preview-meta")
    sample = page.locator(".files-entry").filter(has_text="sample.txt")
    sample_size = sample.locator(".files-entry-size")
    expect(sample).to_be_visible()
    first = "Saved draft\nacross the visits."
    second = first + "\nAnd once more."
    # What an install in Russian holds: no plain "Saved.", and one entry the status line alone owns (an import's pin).
    pin = {SAVED_ON_ITS_LINE: "Записано."}
    finals = ["Записано.", f"{len(first)} байт · можно править", f"{len(second)} байт · можно править", "31 байт"]

    def go(name):
        close_place(page) if name == "chat" else open_nav(page, name)
        expect(page.locator(f"#page-{name}")).to_have_class(re.compile(r"\bactive\b"))

    def save(text):
        """A real save through the Save button; done once the folder is listed again, which draws its rows anew."""
        editor.fill(text)
        page.evaluate(MARK_SAMPLE_ROW)
        page.locator("#files-save").click()
        page.wait_for_function(f"() => {SAMPLE_ROW} !== window.sampleRow")
        page.evaluate(MARK_SAMPLE_ROW)
        page.evaluate(FRAMES)

    sample.click()
    editor = page.get_by_role("textbox", name="File contents", exact=True)
    save(first)
    expect(status).to_have_text("Saved.")
    expect(meta).to_have_text(f"{len(first)} bytes · editable")
    expect(sample_size).to_have_text("31 bytes")

    # The language changes under the page: the saved sentence reads the entry scoped to its line, there being no plain one.
    _say_in(page, interface, "ru", finals, scoped=pin)
    expect(status).to_have_text("Записано.")
    expect(meta).to_have_text(f"{len(first)} байт · можно править")
    expect(sample_size).to_have_text("31 байт")
    assert page.evaluate(SAMPLE_ROW_KEPT), "the row is the one drawn before: nothing was drawn again"
    # A real save in that language paints the scoped entry as well, and the plain sentence is never asked for.
    save(second)
    expect(status).to_have_text("Записано.")
    expect(meta).to_have_text(f"{len(second)} байт · можно править")
    expect(sample_size).to_have_text("31 байт")
    assert "Saved." not in _asked_for(_reported(page, posted), leaks=LEAKS), "the line's own entry answered: the plain sentence was never asked for"

    # Put away, Files writes none of its words whatever the language does: they stay as it last said them.
    in_russian = ["Записано.", f"{len(second)} байт · можно править", "31 байт"]
    assert page.evaluate(FILES_WORDS) == in_russian
    editor.evaluate("el => { window.filesEditor = el; }")
    held = (len(fixture["list_paths"]), len(fixture["writes"]))
    away = list(files_asked)
    go("chat")
    for tag in ("en", "ru", "en"):
        _say_in(page, interface, tag, finals, scoped=pin)
        assert page.evaluate(FILES_WORDS) == in_russian, f"put away, after the change to {tag}"
    assert files_asked == away

    # Shown again, it says them once, in the language now in force, from what it holds; the open file read again is the same.
    go("files")
    expect(status).to_have_text("Saved.")
    expect(meta).to_have_text(f"{len(second)} bytes · editable")
    expect(sample_size).to_have_text("31 bytes")
    page.evaluate(FRAMES)
    assert page.evaluate(SAMPLE_ROW_KEPT), "the row is the one drawn before: nothing was drawn again"
    _same_draft(page, second)
    assert files_asked == [*away, "GET /api/files/read"], "shown again, Files looked at the open file and at nothing else"
    assert (len(fixture["list_paths"]), len(fixture["writes"])) == held
    # The old memory's number-aware fallback and the row's more specific exact pin both still answer.
    other = page.locator('.files-entry[data-path="other.txt"]')
    other_size = other.locator('.files-entry-size')
    other.click()
    expect(meta).to_have_text('2.0 KB · editable')
    expect(other_size).to_have_text('2.0 KB')
    sizes = {'{n} KB': '{n} кБ', '2.0 KB\x1f.files-entry-size': '2,0 кБ'}
    reads = list(files_asked)
    _say_in(page, interface, 'ru', scoped=sizes)
    expect(meta).to_have_text('2.0 кБ · можно править')
    expect(other_size).to_have_text('2,0 кБ')
    _say_in(page, interface, 'en')
    expect(meta).to_have_text('2.0 KB · editable')
    expect(other_size).to_have_text('2.0 KB')
    assert files_asked == reads


def test_files_asks_a_larger_sizes_unit_once_and_translates_only_a_nameless_drafts_placeholder(files_ui):
    """A size of a thousand bytes or more is asked for as `{n} KB` by the paint that draws it under a language, never by a
    language change's repaint. The nameless draft's `New file` and a partly listed folder's sentence follow the language;
    a file or a typed draft really named `New file` keeps its name."""
    from playwright.sync_api import expect

    page = files_ui["new_page"](viewport={"width": 1280, "height": 800})
    fixture = _files_gateway(page, extra=["New file"])
    fixture["sizes"]["other.txt"] = 2048
    interface, posted = _language_over(page), _watch_misses(page)
    page.goto(files_ui["url"] + "/", wait_until="domcontentloaded")
    page.locator('[data-nav-page="files"]').click()
    size = page.locator('.files-entry[data-path="other.txt"] .files-entry-size')
    path, meta = page.locator("#files-preview-path"), page.locator("#files-preview-meta")
    expect(size).to_have_text("2.0 KB")
    words = {"New file": "Новый файл", "Not saved yet": "Ещё не сохранено",
             "Only part of this folder is listed.": "Показана только часть папки."}

    def units_asked():
        return [key for _, key, _ in _reported(page, posted) if key == "{n} KB"]

    # The change repaints the row already drawn and asks for nothing; the folder listed again under it asks once.
    _say_in(page, interface, "ru", scoped=words)
    assert units_asked() == []
    fixture["truncated"] = True
    page.evaluate(MARK_SAMPLE_ROW)
    page.locator("#files-refresh").click()
    page.wait_for_function(f"() => {SAMPLE_ROW} !== window.sampleRow")
    expect(size).to_have_text("2.0 KB")
    expect(meta).to_have_text("Показана только часть папки.")
    assert units_asked() == ["{n} KB"]
    _say_in(page, interface, "en")
    _say_in(page, interface, "ru", scoped=words)
    assert units_asked() == ["{n} KB"]

    page.locator('.files-entry[data-path="New file"]').click()
    expect(path).to_have_text(re.compile(r"/New file$"))
    page.locator("#files-new-file").click()
    name = page.locator(".files-editor-name")
    expect(path).to_have_text("Новый файл")
    expect(meta).to_have_text("Ещё не сохранено")
    name.fill("New file")
    expect(path).to_have_text("New file")
    _say_in(page, interface, "en")
    _say_in(page, interface, "ru", scoped=words)
    expect(path).to_have_text("New file")
    name.fill("   ")
    expect(path).to_have_text("Новый файл")
    _say_in(page, interface, "en")
    expect(path).to_have_text("New file")
    expect(meta).to_have_text("Not saved yet")
    _say_in(page, interface, "ru", scoped=words)
    expect(path).to_have_text("Новый файл")


def test_files_says_the_editors_labels_again_and_a_stronger_size_pin_is_not_hidden_by_an_older_entry(files_ui):
    """A nameless draft's fixed labels and placeholder follow the language where the controls stand: nothing is read, and
    the typed text, selection, focus and the name's example stay. An import's `{count} bytes` also outranks a `{n} bytes`
    entry of no recorded source, as an earlier generation left it."""
    from playwright.sync_api import expect

    page = files_ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(page)
    files_asked = _files_requests(page)
    interface, _ = _language_over(page), _watch_misses(page)
    page.goto(files_ui["url"] + "/", wait_until="domcontentloaded")
    page.locator('[data-nav-page="files"]').click()
    size = page.locator('.files-entry[data-path="sample.txt"] .files-entry-size')
    expect(size).to_have_text("31 bytes")
    page.locator("#files-new-file").click()
    name, editor = page.locator(".files-editor-name"), page.locator(".files-editor")
    editor.fill("synthetic draft")
    editor.evaluate("el => { window.filesEditor = el; el.focus(); el.setSelectionRange(2, 7); }")
    reads = list(files_asked)
    words = {"File name": "Имя файла", "File contents": "Содержимое файла", "Start typing file contents...": "Начните вводить..."}

    _say_in(page, interface, "ru", final_lines=["{n} bytes"], scoped={**words, "{count} bytes": "{count} байт(а)"})
    expect(size).to_have_text("31 байт(а)")
    expect(name).to_have_attribute("aria-label", "Имя файла")
    expect(editor).to_have_attribute("aria-label", "Содержимое файла")
    expect(editor).to_have_attribute("placeholder", "Начните вводить...")
    expect(name).to_have_attribute("placeholder", "new-file.txt")
    _same_draft(page, "synthetic draft", [2, 7])
    assert page.evaluate("document.activeElement === window.filesEditor")
    _capture(page, f"files-{os.environ['OUROBOROS_UI_BROWSER_ENGINE']}-localized-editor")
    _say_in(page, interface, "en")
    expect(name).to_have_attribute("aria-label", "File name")
    expect(editor).to_have_attribute("aria-label", "File contents")
    expect(editor).to_have_attribute("placeholder", "Start typing file contents...")
    expect(size).to_have_text("31 bytes")
    _same_draft(page, "synthetic draft", [2, 7])
    assert files_asked == reads, "a language change reads and saves nothing"


@pytest.fixture(params=["webkit", "chromium"])
def files_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    ui = request.getfixturevalue("subscription_ui")
    ui["engine"] = request.param
    return ui


PREVIEW_FACTS = """() => {
    const el = document.querySelector('#files-preview-content'), active = document.activeElement;
    return {tabindex: el.getAttribute('tabindex'), role: el.getAttribute('role'), label: el.getAttribute('aria-label'),
            overflows: el.scrollHeight > el.clientHeight + 1, scrollTop: el.scrollTop,
            active: active === el ? 'preview' : active.classList.contains('files-editor') ? 'editor' : active.id || active.tagName};
}"""
FRAMES = "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"


def test_a_read_only_files_preview_is_a_keyboard_region_while_it_overflows_and_no_other_preview_is(files_ui):
    """A big file's truncated text is shown read-only: a scrollport with nothing in it to focus, which WebKit gives no
    keyboard entry. While its extra text overflows it is a named region the keyboard enters and scrolls (the shared
    binder's region, no second mechanism); once the window holds it all it is no stop. The editor keeps its one stop (its
    textarea) in a window too short for it, and an image, a PDF and a note gain none."""
    ui, engine = files_ui, files_ui["engine"]
    tab = "Alt+Tab" if engine == "webkit" else "Tab"
    page = ui["new_page"](viewport={"width": 1280, "height": 560})
    fixture = _files_gateway(page)
    fixture["content"]["large.txt"] = "\n".join(f"line {i:03d} of a read-only preview, longer than the box it is read in" for i in range(1, 29))
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.click('[data-nav-page="files"]')
    page.wait_for_selector("#page-files.active .files-entry")

    def facts(step):
        seen = page.evaluate(PREVIEW_FACTS)
        print(f"FILES_PREVIEW {engine} {step} {json.dumps(seen)}")
        return seen

    def choose(name, shows):
        page.locator(".files-entry").filter(has_text=name).click()
        page.wait_for_function("t => document.querySelector('#files-preview-path').textContent.includes(t)", arg=name)
        if shows:
            page.wait_for_function(shows)
        page.evaluate(FRAMES)

    # 1. The overflowing read-only text: Tab from the header's last action enters it, a key scrolls it, and it is named.
    choose("large.txt", "document.querySelector('#files-preview-content').textContent.startsWith('line 001')")
    assert facts("read-only")["overflows"], "the window is too short for the text"
    page.locator("#files-download").focus()
    page.keyboard.press(tab)
    entered = facts("entered")
    assert entered["active"] == "preview", ("the keyboard enters the overflowing read-only text", entered)
    _capture(page, f"files-{engine}-read-only-region-entered")
    page.keyboard.press("PageDown")
    page.wait_for_function("document.querySelector('#files-preview-content').scrollTop > 0")
    named = facts("scrolled")
    assert (named["tabindex"], named["role"], named["label"]) == ("0", "region", "File contents"), named

    # 2. The stop lasts while the text overflows: a window that holds it all has none, and the short one has it again.
    # It reads at the chat reader's size (owner decision 27.11.2026, #4375 item 3): wider than the reading measure, the
    # pane holds each line whole. The window of a place is 900 px at most: that much holds these lines, a short app does not.
    page.set_viewport_size({"width": 1600, "height": 1100})
    page.wait_for_function("(() => { const el = document.querySelector('#files-preview-content'); return el.scrollHeight <= el.clientHeight + 1; })()")
    page.evaluate(FRAMES)
    fits = facts("fits")
    assert not fits["overflows"] and (fits["tabindex"], fits["role"], fits["label"]) == (None, None, None), fits
    page.set_viewport_size({"width": 1280, "height": 420})
    page.wait_for_function("document.querySelector('#files-preview-content').getAttribute('tabindex') === '0'")

    # 3. The editor of a small file in the same short window: the page overflows around its textarea, which stays the one stop.
    choose("sample.txt", "document.querySelector('.files-editor')")
    editor = facts("editor")
    assert editor["overflows"], ("the short window overflows around the editor", editor)
    assert (editor["tabindex"], editor["role"], editor["label"]) == (None, None, None), ("no second stop around the textarea", editor)
    _capture(page, f"files-{engine}-editor-short-window")
    page.locator(".files-editor").focus()
    page.keyboard.press("Alt+Shift+Tab" if engine == "webkit" else "Shift+Tab")
    assert facts("before-editor")["active"] != "preview", "the textarea's stop is not preceded by a second one"
    page.locator("#files-download").focus()
    page.keyboard.press(tab)
    assert facts("into-editor")["active"] == "editor", "one Tab from the last header action reaches the textarea"

    # 4. The read-only text takes its stop back; an image, a PDF and a note never gain one.
    choose("large.txt", "document.querySelector('#files-preview-content').textContent.startsWith('line 001')")
    page.wait_for_function("document.querySelector('#files-preview-content').getAttribute('tabindex') === '0'")
    for name in ("picture.png", "paper.pdf", "archive.bin"):
        choose(name, None)
        other = facts(name)
        assert (other["tabindex"], other["role"], other["label"]) == (None, None, None), (name, other)
    assert fixture["writes"] == []


# A file's text as each reader draws it: Files' read-only text, and the same text opened in the chat reader (its Source).
SOURCE_FACES = """async () => {
    const files = document.querySelector('#files-preview-content > pre');
    const { createDocumentReader } = await import('/static/modules/document_reader.js');
    const reader = createDocumentReader();
    reader.open({filename: 'large.txt', kind: 'text', reader: {base64: btoa(files.textContent)}, size: files.textContent.length});
    let source = null;
    for (let tries = 0; tries < 100 && !source; tries += 1) {
        await new Promise((resolve) => setTimeout(resolve, 50));
        source = document.querySelector('dialog.document-reader .document-reader-source');
    }
    const face = (node) => { const style = getComputedStyle(node);
        return {family: style.fontFamily, size: style.fontSize, line: style.lineHeight, measure: style.maxWidth, ink: style.color}; };
    const seen = {theme: document.documentElement.dataset.theme, files: face(files), reader: source && face(source),
                  same: Boolean(source) && source.textContent === files.textContent};
    reader.destroy();
    return seen;
}"""


@pytest.mark.parametrize("scheme", ["dark", "light"])
def test_a_file_read_only_in_part_reads_as_the_chat_readers_source(files_ui, scheme):
    """Owner decision 27.11.2026 (#4375 item 3): in reading mode Files uses the same font, line length and line spacing
    as Source in the chat reader. Measured where each is drawn, in either theme: the Files text and the reader's Source of
    the same text have one face, size, line spacing, measure and ink, so a rule scoped to Files or to one theme that
    sets them apart fails here (the stylesheet test pins only the one token)."""
    ui, engine = files_ui, files_ui["engine"]
    page = ui["new_page"](viewport={"width": 1600, "height": 900}, color_scheme=scheme)
    fixture = _files_gateway(page)
    fixture["content"]["large.txt"] = "\n".join(f"line {i:03d} of a read-only preview\twith a tab" for i in range(1, 41))
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.click('[data-nav-page="files"]')
    page.wait_for_selector("#page-files.active .files-entry")
    page.locator(".files-entry").filter(has_text="large.txt").click()
    page.wait_for_selector("#files-preview-content > pre.document-reader-source")
    seen = page.evaluate(SOURCE_FACES)
    print(f"SOURCE_FACES {engine} {scheme} {json.dumps(seen)}")
    assert seen["theme"] == scheme and seen["reader"] and seen["same"], seen
    assert seen["files"] == seen["reader"], ("one face, size, line spacing, measure and ink in both readers", seen)


FADE_PROBE_INIT = """(() => {
    const probe = window.__fadeProbe = {records: [], seq: 0};
    const idOf = (el) => (el.__fadeProbeId === undefined ? (el.__fadeProbeId = ++probe.seq) : el.__fadeProbeId);
    for (const kind of ['ResizeObserver', 'MutationObserver']) {
        const Original = window[kind];
        if (!Original) continue;
        const Wrapped = function (callback) {
            const instance = new Original(callback);
            const record = {kind, targets: [], disconnected: false};
            probe.records.push(record);
            const observe = instance.observe.bind(instance), disconnect = instance.disconnect.bind(instance);
            instance.observe = (target, ...rest) => { record.targets.push(idOf(target)); return observe(target, ...rest); };
            instance.disconnect = () => { record.disconnected = true; return disconnect(); };
            return instance;
        };
        Wrapped.prototype = Original.prototype;
        window[kind] = Wrapped;
    }
})()"""
FADE_PROBE = """() => {
    const el = document.querySelector('#files-preview-content');
    return {previewId: el ? el.__fadeProbeId : null, above: el?.hasAttribute('data-scroll-above') || false,
            below: el?.hasAttribute('data-scroll-below') || false, role: el?.getAttribute('role') || null,
            label: el?.getAttribute('aria-label') || null,
            records: (window.__fadeProbe?.records || []).map((r, i) => ({i, kind: r.kind, targets: r.targets, disconnected: r.disconnected}))};
}"""


def test_a_page_really_going_releases_the_preview_binding_the_last_file_left(files_ui):
    """Files rebinds the preview's scroll decoration with every file shown, so at the end the binding live on it is
    never the one the shell was handed at boot. A page kept for its return (bfcache) keeps that live binding; a page
    really going releases it — the latest one — and the decoration stops publishing. Synthetic observers record which
    bindings followed the preview and whether each was disconnected: the evidence is those runtime facts."""
    ui, engine = files_ui, files_ui["engine"]
    page = ui["new_page"](viewport={"width": 1280, "height": 560})
    page.add_init_script(FADE_PROBE_INIT)
    fixture = _files_gateway(page)
    fixture["content"]["large.txt"] = "\n".join(f"line {i:03d} of a read-only preview, longer than the box it is read in" for i in range(1, 81))
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.click('[data-nav-page="files"]')
    page.wait_for_selector("#page-files.active .files-entry")

    def choose(name, shows):
        page.locator(".files-entry").filter(has_text=name).click()
        page.wait_for_function("t => document.querySelector('#files-preview-path').textContent.includes(t)", arg=name)
        if shows:
            page.wait_for_function(shows)
        page.evaluate(FRAMES)

    def probe(step):
        seen = page.evaluate(FADE_PROBE)
        followed = [r for r in seen["records"] if seen["previewId"] in r["targets"]]
        print(f"FILES_FADE {engine} {step} live={[(r['i'], r['kind']) for r in followed if not r['disconnected']]} "
              f"spent={[(r['i'], r['kind']) for r in followed if r['disconnected']]} above={seen['above']} "
              f"role={seen['role']} label={seen['label']}")
        return seen, followed

    # Three files in turn on the one preview: the boot binding Files swapped out and the two before the latest are
    # spent; the newest one — the read-only text, named as a region while it overflows — is live.
    choose("large.txt", "document.querySelector('#files-preview-content').textContent.startsWith('line 001')")
    choose("sample.txt", "document.querySelector('.files-editor')")
    choose("large.txt", "document.querySelector('#files-preview-content').textContent.startsWith('line 001')")
    page.wait_for_function("document.querySelector('#files-preview-content').getAttribute('tabindex') === '0'")
    seen, followed = probe("swapped")
    live = [r for r in followed if not r["disconnected"]]
    assert len(followed) >= 4, ("every binding that followed the preview is recorded", followed)
    assert sorted(r["kind"] for r in live) == ["MutationObserver", "ResizeObserver"], ("only the newest binding is live", followed)
    assert all(r["disconnected"] for r in followed[: -len(live)]), ("the boot and earlier bindings are spent", followed)

    # A page kept for its return keeps it: the decoration still follows a scroll and the region stands.
    page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide', {persisted: true}))")
    page.evaluate("document.querySelector('#files-preview-content').scrollTop = 12")
    page.evaluate(FRAMES)
    seen, followed = probe("kept")
    assert [r["i"] for r in followed if not r["disconnected"]] == [r["i"] for r in live], ("a kept page keeps its live binding", followed)
    assert seen["above"] and (seen["role"], seen["label"]) == ("region", "File contents"), seen

    # A page really going releases the live binding — the last file's, not the spent boot one — and the decoration
    # stops publishing even after another scroll.
    page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide', {persisted: false}))")
    page.evaluate(FRAMES)
    seen, followed = probe("gone")
    assert all(r["disconnected"] for r in followed), ("the page really going releases every binding that followed the preview", followed)
    assert not seen["above"] and not seen["below"] and (seen["role"], seen["label"]) == (None, None), seen
    page.evaluate("document.querySelector('#files-preview-content').scrollTop = 20")
    page.evaluate(FRAMES)
    seen, _ = probe("after-scroll")
    assert not seen["above"] and not seen["below"], ("a released binding no longer publishes edges", seen)
    assert fixture["writes"] == []


# The live Resize/Mutation observers FADE_PROBE_INIT recorded on the boxes Files watches for as long as its page lives.
FILES_OBSERVERS = """() => {
    const ids = ['.files-layout', '.files-band', '#files-breadcrumb', '.app-page-header', '.app-page-toolbar', '#files-preview-content']
        .map((selector) => document.querySelector(`#page-files ${selector}`).__fadeProbeId);
    const live = window.__fadeProbe.records.map((r, i) => ({i, targets: r.targets, disconnected: r.disconnected}))
        .filter((r) => !r.disconnected);
    return {boxes: ids.map((id) => live.filter((r) => r.targets.includes(id)).map((r) => r.i)),
            live: live.filter((r) => r.targets.some((target) => ids.includes(target))).map((r) => r.i)};
}"""


def test_a_page_really_going_releases_what_files_holds_outside_itself_and_a_kept_page_keeps_it(files_ui):
    """A page kept for its return (bfcache) keeps the dirty draft's unload guard, the header following the layout, the
    words' repaint and every observer on Files' boxes; a page really going releases each through the shell's `pagehide`.
    Synthetic events go to the running app, and the observers are recorded as they are made."""
    from playwright.sync_api import expect

    page = files_ui["new_page"](viewport={"width": 1280, "height": 800})
    page.add_init_script(FADE_PROBE_INIT)
    _files_gateway(page)
    interface = _language_over(page)
    page.goto(files_ui["url"] + "/", wait_until="domcontentloaded")
    page.locator('[data-nav-page="files"]').click()
    page.locator(".files-entry").filter(has_text="sample.txt").click()
    page.get_by_role("textbox", name="File contents", exact=True).fill("Unsaved words")
    meta = page.locator("#files-preview-meta")
    expect(meta).to_have_text("31 bytes · editable")
    page.evaluate(FRAMES)

    guarded = "() => !window.dispatchEvent(new Event('beforeunload', {cancelable: true}))"
    follows = """(layout) => { window.dispatchEvent(new CustomEvent('ouro:layout-changed', {detail: {layout}}));
        return document.querySelector('#page-files .app-page-header').hasAttribute('data-lead'); }"""
    held = page.evaluate(FILES_OBSERVERS)
    assert all(held["boxes"]), ("each box Files watches has a live observer", held)

    page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide', {persisted: true}))")
    assert page.evaluate(FILES_OBSERVERS)["live"] == held["live"]
    assert page.evaluate(guarded)
    assert page.evaluate(follows, "stack") is False and page.evaluate(follows, "docked") is True
    _say_in(page, interface, "ru")
    expect(meta).to_have_text("31 байт · можно править")

    page.evaluate("window.dispatchEvent(new PageTransitionEvent('pagehide', {persisted: false}))")
    assert page.evaluate(FILES_OBSERVERS)["live"] == []
    assert not page.evaluate(guarded)
    assert page.evaluate(follows, "stack") is True, "a released header no longer follows the layout"
    _say_in(page, interface, "en")
    expect(meta).to_have_text("31 байт · можно править")


# The rows as listed, their marks and ink against the theme's own two inks, the type size, the switch, the list's note,
# and the empty preview's sentence against its pane's centre.
FILES_ORDER = """() => {
    const ink = (token) => { const probe = document.createElement('span'); probe.style.color = `var(${token})`;
        document.body.append(probe); const value = getComputedStyle(probe).color; probe.remove(); return value; };
    const rows = [...document.querySelectorAll('#files-list .files-entry')];
    const pane = document.querySelector('#files-preview-content').getBoundingClientRect();
    const note = document.querySelector('#files-preview-content > .files-choose')?.getBoundingClientRect();
    const hidden = document.querySelector('#files-hidden'), field = hidden.closest('label').getBoundingClientRect();
    return {names: rows.map((row) => row.querySelector('.files-entry-name').textContent),
            marked: rows.map((row) => row.hasAttribute('data-hidden-entry')),
            ink: rows.map((row) => getComputedStyle(row).color), meta: ink('--text-meta'), primary: ink('--text-primary'),
            size: rows.length ? getComputedStyle(rows[0]).fontSize : null,
            note: document.querySelector('#files-list .ui-empty')?.textContent || null,
            centre: note ? [note.left + note.width / 2 - (pane.left + pane.width / 2), note.top + note.height / 2 - (pane.top + pane.height / 2)] : null,
            on: hidden.checked, words: hidden.closest('label').textContent.trim(),
            fieldRight: field.right, wide: document.documentElement.scrollWidth - window.innerWidth};
}"""


def test_files_opens_on_the_folders_own_entries_with_its_hidden_ones_after_them(files_ui):
    """Owner decision 27.11.2026: Files opens on the folder's own entries and its hidden (dot) ones follow in the meta
    ink, with a quiet Hidden files switch (on) that leaves them out; names read in the body face; nothing chosen, the
    preview's sentence stands in the middle of its pane. The read here sends the dot folders first, as an older host
    did: the order is the list's own."""
    ui, engine = files_ui, files_ui["engine"]
    page = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(page)
    folders = {".": [".cache/", ".config/", "Desktop/", "Documents/", "Projects/", ".zshrc", "notes.txt"],
               "Projects": [".git/", ".env"]}

    def listing(route):
        path = parse_qs(urlparse(route.request.url).query).get("path", ["."])[0]
        entries = [{"name": name.rstrip("/"), "path": name.rstrip("/") if path == "." else f"{path}/{name.rstrip('/')}",
                    "type": "dir" if name.endswith("/") else "file", "size": 3} for name in folders.get(path, [])]
        route.fulfill(json={"path": path, "parent_path": ".", "root_path": "/home/me", "display_path": "/home/me",
                            "breadcrumb": [{"name": "/home/me", "path": "."}], "entries": entries})

    page.route("**/api/files/list*", listing)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.click('[data-nav-page="files"]')
    page.wait_for_selector("#page-files.active .files-entry")
    seen = page.evaluate(FILES_ORDER)
    print(f"FILES_ORDER {engine} open {json.dumps(seen)}")
    assert seen["names"] == ["Desktop", "Documents", "Projects", "notes.txt", ".cache", ".config", ".zshrc"], seen
    assert seen["marked"] == [False] * 4 + [True] * 3, seen
    assert seen["ink"] == [seen["primary"]] * 4 + [seen["meta"]] * 3 and seen["meta"] != seen["primary"], seen
    assert seen["size"] == "14px", ("the body face, not the browser's button font", seen)
    assert seen["on"] and seen["words"] == "Hidden files", seen
    assert seen["centre"] and all(abs(delta) <= 1.5 for delta in seen["centre"]), ("the empty pane's sentence in its middle", seen)
    _capture(page, f"files-{engine}-own-entries-first")

    # Off: the hidden ones leave the list; a folder of hidden files says so under its way up, never "empty".
    page.locator(".ui-switch-field", has=page.locator("#files-hidden")).click()
    seen = page.evaluate(FILES_ORDER)
    assert not seen["on"] and seen["names"] == ["Desktop", "Documents", "Projects", "notes.txt"], seen
    page.locator(".files-entry").filter(has_text="Projects").click()
    page.wait_for_selector("#files-list .files-entry.parent-link")
    seen = page.evaluate(FILES_ORDER)
    assert seen["names"] == [".."] and seen["note"] == "Only hidden files here.", seen
    page.locator(".ui-switch-field", has=page.locator("#files-hidden")).click()
    seen = page.evaluate(FILES_ORDER)
    assert seen["names"] == ["..", ".git", ".env"] and seen["marked"] == [False, True, True] and seen["note"] is None, seen

    # A phone's width: the switch ends the header's row, which scrolls sideways to it (owner decision 27.11.2026, #4371
    # item 3); nothing is wider than the screen.
    page.set_viewport_size({"width": 390, "height": 844})
    page.evaluate(FRAMES)
    page.locator(".ui-switch-field", has=page.locator("#files-hidden")).scroll_into_view_if_needed()
    seen = page.evaluate(FILES_ORDER)
    assert seen["fieldRight"] <= 390 and seen["wide"] <= 0, seen
    _capture(page, f"files-{engine}-hidden-switch-phone")


# The filter's row: whether Hidden files wrapped under the filter, the field's height against the touch minimum, the
# switch's reach (its input) against the filter's box, a point just inside the straight part of the filter's bottom edge,
# the words' centre, the switch's state, and whether the filter's example fits its field whole (measured in its font).
TOOLBAR_REACH = """() => {
    const filter = document.querySelector('#files-search'), input = document.querySelector('#files-hidden');
    const field = input.closest('.ui-switch-field'), words = field.lastElementChild.getBoundingClientRect();
    const [f, l, r] = [filter, field, input].map((node) => node.getBoundingClientRect());
    const pen = document.createElement('canvas').getContext('2d');
    pen.font = getComputedStyle(filter).font;
    return {coarse: matchMedia('(pointer: coarse)').matches, wrapped: l.top >= f.bottom, field: l.height,
            whole: pen.measureText(filter.placeholder).width <= filter.clientWidth,
            minimum: parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--touch-target-min')),
            reachTop: r.top, filterBottom: f.bottom, filterEdge: [Math.max(r.left + r.width / 2, f.left + f.height / 2), f.bottom - 2],
            words: [words.left + words.width / 2, words.top + words.height / 2], on: input.checked,
            focus: document.activeElement?.id || null};
}"""


def test_hidden_files_under_a_finger_is_a_target_of_its_own_and_leaves_the_filter_whole(files_ui):
    """Hidden files (owner decision 27.11.2026, #4372 item 2) under a finger: where the filter's row wraps (a tablet's
    list column beside the preview), the switch's row is the touch minimum tall and its reach stays inside it, so a tap
    just inside the filter's bottom edge is the filter's and a tap on the words turns the switch (DESIGN "Touch and
    containment": a row that wraps gives its controls the minimum as their own height). Since the filter wears the one
    search capsule (owner decision 27.11.2026, #4374 item 6), the list column (360 px at most) cannot hold its words and
    the switch in one row under a mouse either: the switch takes the next line, as tall as its own words, and the filter's
    words stay whole."""
    ui, engine = files_ui, files_ui["engine"]
    tablet = ui["new_page"](viewport={"width": 1180, "height": 820}, has_touch=True)
    _files_gateway(tablet)
    tablet.goto(ui["url"] + "/")
    tablet.wait_for_selector("#page-chat")
    tablet.evaluate("() => document.querySelector('[data-nav-page=\"files\"]').click()")
    tablet.wait_for_selector("#page-files.active .files-entry")
    # The band's height reaches the filter's row through its own observer (files.js): measured once it has.
    tablet.wait_for_function("() => parseFloat(document.querySelector('#page-files').style.getPropertyValue('--files-band-h')) > 0")
    tablet.evaluate(FRAMES)
    seen = tablet.evaluate(TOOLBAR_REACH)
    assert seen["coarse"] and seen["wrapped"], ("the list column beside the preview puts Hidden files on the next line", seen)
    assert seen["field"] >= seen["minimum"], ("the wrapped row is a finger's target of its own", seen)
    assert seen["reachTop"] >= seen["filterBottom"], ("the switch's reach starts below the filter", seen)
    tablet.touchscreen.tap(*seen["filterEdge"])
    edge = tablet.evaluate(TOOLBAR_REACH)
    assert edge["on"] is seen["on"] and edge["focus"] == "files-search", ("the filter's own bottom edge is the filter's", edge)
    tablet.touchscreen.tap(*seen["words"])
    assert tablet.evaluate(TOOLBAR_REACH)["on"] is not seen["on"], "a tap on the words turns the switch"
    _capture(tablet, f"files-{engine}-hidden-switch-tablet")

    desk = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(desk)
    desk.goto(ui["url"] + "/")
    desk.wait_for_selector("#page-chat")
    desk.click('[data-nav-page="files"]')
    desk.wait_for_selector("#page-files.active .files-entry")
    desk.wait_for_function("() => parseFloat(document.querySelector('#page-files').style.getPropertyValue('--files-band-h')) > 0")
    desk.evaluate(FRAMES)
    seen = desk.evaluate(TOOLBAR_REACH)
    assert not seen["coarse"] and seen["wrapped"] and seen["field"] < seen["minimum"], \
        ("under a mouse the switch takes the next line at its own height rather than cutting the filter's words", seen)
    assert seen["whole"], ("the filter's words stay whole", seen)


# Files on a phone: where each control stands (the header's row, the band under it, the list's head, the desk's lead),
# the rows' boxes, the row's sideways travel and fade, and the filter's node, words and focus.
PHONE_ROWS = """() => {
    const page = document.querySelector('#page-files'), header = page.querySelector('.app-page-header');
    const row = header.querySelector('.app-page-toolbar'), band = page.querySelector('.files-band');
    const filter = document.querySelector('#files-search'), field = document.querySelector('#files-hidden').closest('label');
    const location = document.querySelector('#files-breadcrumb'), first = document.querySelector('#files-list .files-entry');
    const where = (el) => el.closest('.app-page-toolbar') ? 'row' : el.closest('.files-band') ? 'band'
        : el.closest('.files-toolbar') ? 'list' : el.closest('.app-page-lead') ? 'lead' : null;
    const box = (el) => el.getBoundingClientRect(), middle = (el) => (box(el).top + box(el).bottom) / 2;
    const ids = ['files-paste', 'files-new-file', 'files-new-dir', 'files-refresh', 'files-breadcrumb'];
    return {layout: document.documentElement.dataset.layout,
        places: {...Object.fromEntries(ids.map((id) => [id, where(document.getElementById(id))])), filter: where(filter), switch: where(field)},
        title: box(header.querySelector('.app-page-title')).width, bandBottom: box(band).bottom, firstTop: first ? box(first).top : null,
        inset: parseFloat(getComputedStyle(document.querySelector('#files-list')).paddingTop), line: Math.abs(middle(filter) - middle(location)),
        scrolls: row.scrollWidth > row.clientWidth + 1, fade: ['data-scroll-start', 'data-scroll-end'].filter((n) => row.hasAttribute(n)),
        shown: [filter, field].map((el) => el.getClientRects().length > 0), focus: document.activeElement?.id || null,
        words: filter.value, same: window.__filter === filter, wide: document.scrollingElement.scrollWidth - innerWidth};
}"""
# A control a row may hold beyond its fade, brought into the row's view: whole on the screen and the one a press there
# lands on.
PRESSABLE = """(el) => { el.scrollIntoView({block: 'nearest', inline: 'nearest'}); const r = el.getBoundingClientRect();
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    return r.width > 0 && r.left >= 0 && r.right <= innerWidth && (hit === el || el.contains(hit)); }"""
# The part of a sideways strip no fade covers, [left, right] on the screen: its box less each live edge's depth (ui.css
# .scroll-fade-x: the inline edge, at most a third of the box), the start on the right when it reads right to left.
CLEAR_PART = """(strip) => { const box = strip.getBoundingClientRect(), style = getComputedStyle(strip);
    const depth = Math.min(parseFloat(style.getPropertyValue('--scroll-fade-inline-edge')) || 0,
        box.width * (parseFloat(style.getPropertyValue('--scroll-fade-limit')) || 0));
    const [start, end] = ['data-scroll-start', 'data-scroll-end'].map((name) => (strip.hasAttribute(name) ? depth : 0));
    return style.direction === 'rtl' ? [box.left + end, box.right - start] : [box.left + start, box.right - end]; }"""
# A control where its row rests, nothing scrolled first: whole on the screen, inside the part of its row no fade covers,
# and the one a press at its centre lands on.
AT_REST = """(el) => { const r = el.getBoundingClientRect(), row = el.closest('.app-page-toolbar');
    const [left, right] = row ? (""" + CLEAR_PART + """)(row) : [0, innerWidth];
    const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
    return r.width > 0 && r.left >= Math.max(0, left - 0.5) && r.right <= Math.min(innerWidth, right + 0.5)
        && (hit === el || el.contains(hit)); }"""
# Hidden files' words in the header's row against the part of the row no fade covers, and where the focus is.
SWITCH_WORDS = """() => { const row = document.querySelector('#page-files .app-page-toolbar');
    const words = document.querySelector('#files-hidden').closest('label').lastElementChild.getBoundingClientRect();
    const [left, right] = (""" + CLEAR_PART + """)(row);
    return {focus: document.activeElement?.id || null, words: [words.left, words.right], clear: [left, right],
            whole: words.width > 0 && words.left >= left - 0.5 && words.right <= right + 0.5}; }"""


def test_files_on_a_phone_stands_two_rows_above_its_list(files_ui):
    """Files on a phone (owner decision 27.11.2026, #4371 item 3: two rows above the list instead of three): + File,
    + Folder and Refresh stand in the header's row beside the name Files with the Hidden files switch after them, the
    location and the filter share the band under it, and the first folder starts right under those two rows. Where the
    row's controls do not fit it scrolls sideways (the owner's accepted cost), so Paste (a copy waiting), Refresh and the
    switch are each reached in it and take a press there; a turned phone keeps the filter's node, words and focus;
    under Telegram's own row the sheet keeps the same two rows; a file shown alone has no filter over it."""
    ui, engine = files_ui, files_ui["engine"]
    page = ui["new_page"](viewport={"width": 390, "height": 844}, has_touch=True)
    _files_gateway(page)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.evaluate("() => document.querySelector('[data-nav-page=\"files\"]').click()")
    page.wait_for_selector("#page-files.active .files-entry")
    page.wait_for_function("() => parseFloat(document.querySelector('#page-files').style.getPropertyValue('--files-band-h')) > 0")
    page.evaluate("() => { window.__filter = document.querySelector('#files-search'); }")
    page.evaluate(FRAMES)
    seen = page.evaluate(PHONE_ROWS)
    print(f"PHONE_ROWS {engine} open {json.dumps(seen)}")
    phone = {"files-paste": "row", "files-new-file": "row", "files-new-dir": "row", "files-refresh": "row",
             "files-breadcrumb": "band", "filter": "band", "switch": "row"}
    assert seen["layout"] == "stack" and seen["places"] == phone, seen
    assert seen["title"] > 0 and seen["line"] <= 1, ("the name keeps its room; the location and the filter share a line", seen)
    assert abs(seen["firstTop"] - seen["bandBottom"] - seen["inset"]) <= 1, ("the list starts right under the band", seen)
    assert seen["scrolls"] and seen["fade"] == ["data-scroll-end"] and seen["wide"] <= 0, seen
    assert page.locator("#files-new-file").evaluate(AT_REST), "+ File is one press away where the row rests"
    # The header and the band pass their empty parts to the list under them; the filter's whole capsule (its magnifier
    # too) takes a press.
    assert page.locator("#page-files .files-band .ui-search > svg").evaluate(AT_REST), "a press on the magnifier is the filter's"
    _capture(page, f"files-{engine}-phone-two-rows")

    # The keyboard: Tab from Refresh reaches Hidden files with its words, whole and clear of the row's end fade where
    # the row rests after the focus (scroll_fade.js brings a focused control's label clear), nothing scrolled first.
    page.locator("#files-refresh").focus()
    page.keyboard.press("Tab" if engine == "chromium" else "Alt+Tab")  # WebKit's Tab alone reaches only fields
    page.evaluate(FRAMES)
    seen = page.evaluate(SWITCH_WORDS)
    assert seen["focus"] == "files-hidden" and seen["whole"], seen
    page.evaluate("() => { document.activeElement.blur(); document.querySelector('#page-files .app-page-toolbar').scrollLeft = 0; }")

    # A sideways swipe on a strip that travels is the strip's own: Files marks its strips for the drawer exactly while
    # they travel (scroll_fade.js `sideways`, drawer_drag.js SIDEWAYS_SELECTOR), so the row that scrolls is marked and
    # the location that fits is not (test_the_drawer_never_comes_out_over_files_and_a_long_location_keeps_its_own_finger). With a real finger (CDP touch,
    # Chromium) dragging the row back towards its start scrolls it and never opens the drawer.
    sideways = page.evaluate("""async () => { const { SIDEWAYS_SELECTOR } = await import('/static/modules/drawer_drag.js');
        return ['#page-files .app-page-toolbar', '#files-breadcrumb'].map((s) => document.querySelector(s).matches(SIDEWAYS_SELECTOR)); }""")
    assert sideways == [True, False], sideways
    if engine == "chromium":
        bar = page.locator("#page-files .app-page-toolbar")
        rest = bar.evaluate("el => { el.scrollLeft = el.scrollWidth; return el.scrollLeft; }")
        box = bar.bounding_box()
        x, y = box["x"] + box["width"] / 2 - 60, box["y"] + box["height"] / 2
        finger = page.context.new_cdp_session(page)
        for kind, dx in [("touchStart", 0), *(("touchMove", 10 * step) for step in range(1, 13)), ("touchEnd", 120)]:
            finger.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [] if kind == "touchEnd" else [{"x": x + dx, "y": y, "id": 1}]})
            page.wait_for_timeout(16)
        finger.detach()
        page.evaluate(FRAMES)
        swiped = bar.evaluate("el => ({left: el.scrollLeft, drawer: document.querySelector('#primary-sidebar').classList.contains('open')})")
        assert swiped["left"] < rest and not swiped["drawer"], (rest, swiped)
        bar.evaluate("el => { el.scrollLeft = 0; }")

    # A copy waiting: Paste joins the row's start; it, Refresh and the switch's words are each reached in the row.
    page.locator('#files-list .files-entry[data-path="sample.txt"]').click(button="right")
    page.locator('#files-context-menu [data-action="copy"]').click()
    words = page.locator(".ui-switch-field > span:last-child", has_text="Hidden files")
    for control in (page.locator("#files-paste"), page.locator("#files-refresh"), words):
        assert control.evaluate(PRESSABLE), control
    words.tap()
    assert not page.is_checked("#files-hidden"), "a tap on the switch's words in the row turns it"
    words.tap()
    assert page.is_checked("#files-hidden") and page.evaluate(PHONE_ROWS)["wide"] <= 0

    # A turned phone: the same filter keeps its words and focus, at the list's head on the landscape desk and back in
    # the band.
    page.locator("#files-search").focus()
    page.keyboard.type("sam")
    for width, height, layout, place in ((844, 390, "docked", "list"), (390, 844, "stack", "band")):
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_function(f"() => document.documentElement.dataset.layout === '{layout}'")
        page.evaluate(FRAMES)
        seen = page.evaluate(PHONE_ROWS)
        assert (seen["places"]["filter"], seen["focus"], seen["words"], seen["same"]) == (place, "files-search", "sam", True), seen

    # Under Telegram's own row, whose fullscreen the sheet shares with nobody, the two rows stay as they are.
    for mode, places in (("active", phone), ("expanded", phone)):
        page.evaluate("mode => { document.documentElement.dataset.telegramFullscreen = mode; window.dispatchEvent(new Event('ouro:host-chrome')); }", mode)
        page.evaluate(FRAMES)
        assert page.evaluate(PHONE_ROWS)["places"] == places, mode

    # A file shown alone has no folder filter over it; its folder again gives the filter and the switch back.
    page.fill("#files-search", "")
    page.locator('#files-list .files-entry[data-path="sample.txt"]').click()
    page.wait_for_function("() => document.querySelector('.files-layout').dataset.filesView === 'file'")
    assert page.evaluate(PHONE_ROWS)["shown"] == [False, False]
    page.locator("#page-files [data-shell-back]").click()
    page.wait_for_function("() => document.querySelector('.files-layout').dataset.filesView === 'list'")
    assert page.evaluate(PHONE_ROWS)["shown"] == [True, True]

    # Right to left: the name keeps its room, + File stays one press away where the row rests (its start, now on the
    # right) and Refresh and the switch are reached in the row.
    page.evaluate("() => { document.documentElement.dir = 'rtl'; }")  # as i18n.js writes it for an RTL language
    page.evaluate("() => { document.querySelector('#page-files .app-page-toolbar').scrollLeft = 0; }")
    page.evaluate(FRAMES)
    seen = page.evaluate(PHONE_ROWS)
    assert seen["title"] > 0 and seen["wide"] <= 0, seen
    assert page.locator("#files-new-file").evaluate(AT_REST), "+ File is one press away where the row rests"
    for control in (page.locator("#files-refresh"), words):
        assert control.evaluate(PRESSABLE), control
    _capture(page, f"files-{engine}-phone-two-rows-rtl")


def _crumbs(names):
    """A location as the gateway writes it (ouroboros/gateway/files.py): the root's name, then one crumb per folder."""
    return [{"name": name, "path": "/".join(names[1:index + 1]) or "."} for index, name in enumerate(names)]


def _files_at(ui, width, height, touch, names=None):
    """Files at a window's size under a finger or a mouse, on the location `names` when given, its band measured."""
    page = ui["new_page"](viewport={"width": width, "height": height}, has_touch=touch)
    fixture = _files_gateway(page)
    if names:
        fixture["breadcrumb"] = _crumbs(names)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.evaluate("() => document.querySelector('[data-nav-page=\"files\"]').click()")
    page.wait_for_selector("#page-files.active .files-entry")
    page.wait_for_function("() => parseFloat(document.querySelector('#page-files').style.getPropertyValue('--files-band-h')) > 0")
    page.evaluate(FRAMES)
    return page, fixture


def _show_location(page, fixture, names):
    """The folder's next reply carries the location `names`, shown by Refresh."""
    fixture["breadcrumb"] = _crumbs(names)
    page.locator("#files-refresh").click()
    page.wait_for_function("names => [...document.querySelectorAll('#files-breadcrumb .files-crumb')]"
                           ".map((el) => el.textContent).join('/') === names.join('/')", arg=names)
    page.evaluate(FRAMES)


# The folder you are in, in the band's location: whether its first and its last letter stand in the part of the strip
# no fade covers, whether its own box cuts its name, and the strip's travel and offset.
CURRENT_FOLDER = """() => { const strip = document.querySelector('#files-breadcrumb'), crumb = strip.lastElementChild;
    const letter = (at) => { const range = document.createRange(); range.setStart(crumb.firstChild, at);
        range.setEnd(crumb.firstChild, at + 1); return range.getBoundingClientRect(); };
    const [left, right] = (""" + CLEAR_PART + """)(strip), name = crumb.textContent;
    const clear = (r) => r.width > 0 && r.left >= left - 0.5 && r.right <= right + 0.5;
    const [first, last] = [letter(0), letter(name.length - 1)];
    return {name, first: clear(first), last: clear(last), cut: crumb.scrollWidth > crumb.clientWidth + 0.5,
            travel: strip.scrollWidth - strip.clientWidth, at: Math.abs(strip.scrollLeft), part: [left, right],
            letters: [first.left, first.right, last.left, last.right]}; }"""
# The band's location scrolled to its end, as a swipe would take it.
LOCATION_END = """() => { const strip = document.querySelector('#files-breadcrumb');
    strip.scrollLeft = (getComputedStyle(strip).direction === 'rtl' ? -1 : 1) * strip.scrollWidth; }"""


def test_the_band_location_keeps_every_folder_name_whole(files_ui):
    """A phone's band (C-6 review, Neon N3 and Astra A3): each folder keeps its whole name, so a swipe reads any of
    them, and the location rests on the folder you are in, whole when it fits (the folders above give way first) and,
    when its name is wider than the strip, with its first letters clear of the start fade and its end fading. A home
    folder at 320 px (one name, the root's path) and a long folder name at 390 px each read to their last letter at the
    strip's end; a path of several short folders still rests at the end of the one you are in. The desk's bar keeps its
    own cap (tests/test_header_question_a_browser.py)."""
    ui, engine = files_ui, files_ui["engine"]
    for width, height, names in ((320, 640, ["/Users/jordan-lee"]),
                                 (390, 844, ["Workspace", "notes", "quarterly-planning-notes-for-the-whole-team"])):
        page, fixture = _files_at(ui, width, height, True, names)
        rest = page.evaluate(CURRENT_FOLDER)
        assert rest["name"] == names[-1] and rest["travel"] > 0 and rest["first"], ("first letters clear at rest", width, rest)
        _capture(page, f"files-{engine}-band-location-{width}")
        page.evaluate(LOCATION_END)
        page.evaluate(FRAMES)
        end = page.evaluate(CURRENT_FOLDER)
        assert end["last"] and not end["cut"], ("the last letter whole at the strip's end", width, end)
    _show_location(page, fixture, ["Workspace", "notes", "drafts", "2026", "plan"])
    rest = page.evaluate(CURRENT_FOLDER)
    assert rest["travel"] > 0 and rest["at"] >= rest["travel"] - 1 and rest["first"] and rest["last"], rest


def test_the_band_location_rests_on_the_current_folder_when_the_direction_turns(files_ui):
    """A language that reads the other way (C-6 review, Astra A6): i18n.js writes the document's direction and then says
    the language changed (`ouro:language-changed`); Files rests the band's location on the folder you are in again, now
    at the strip's other end, where nothing resized to say so and the strip showed the folders above it."""
    ui, engine = files_ui, files_ui["engine"]
    page, _ = _files_at(ui, 390, 844, True, ["Workspace", "notes", "drafts", "2026", "plan"])
    rest = page.evaluate(CURRENT_FOLDER)
    assert rest["travel"] > 0 and rest["at"] >= rest["travel"] - 1 and rest["last"], rest
    page.evaluate("() => { document.documentElement.dir = 'rtl'; window.dispatchEvent(new CustomEvent('ouro:language-changed')); }")
    page.evaluate(FRAMES)
    turned = page.evaluate(CURRENT_FOLDER)
    # At the end of its travel the strip can leave the last fraction of a pixel past its edge (Chromium rounds a
    # right-to-left scroll range down): the first letter is read within a pixel of the clear part, as in the own-direction
    # case below.
    (left, right), first = turned["part"], turned["letters"][:2]
    assert turned["at"] >= turned["travel"] - 1 and left - 1 <= first[0] and first[1] <= right + 1 and turned["last"], (
        "the folder you are in shows", turned)
    _capture(page, f"files-{engine}-band-location-rtl")


def test_a_folder_name_wider_than_the_band_rests_by_its_own_reading_direction(files_ui):
    """A folder's name runs as its letters do (C-6 review, Astra A-R2-2): a Latin name in a right-to-left interface, or a
    right-to-left name in a left-to-right one, wider than the band's strip rests with its own first letter clear, as a
    name running the interface's way does (test_the_band_location_keeps_every_folder_name_whole)."""
    ui, engine = files_ui, files_ui["engine"]
    for direction, name in (("rtl", "quarterly-planning-notes-for-the-whole-team"),
                            ("ltr", "תוכניות-רבעוניות-לכל-הצוות-של-המחלקה-הגדולה")):
        page, fixture = _files_at(ui, 390, 844, True)
        page.evaluate("(dir) => { document.documentElement.dir = dir;"
                      " window.dispatchEvent(new CustomEvent('ouro:language-changed')); }", direction)
        _show_location(page, fixture, ["Workspace", "notes", name])
        rest = page.evaluate(CURRENT_FOLDER)
        # Resting at the end of its travel, a strip can leave the last fraction of a pixel of its content past its edge
        # (Chromium rounds a right-to-left scroll range down): the first letter is read within a pixel of the clear part.
        (left, right), first = rest["part"], rest["letters"][:2]
        assert rest["name"] == name and rest["travel"] > 0 and left - 1 <= first[0] and first[1] <= right + 1, (
            "its first letter clear at rest", direction, rest)
        _capture(page, f"files-{engine}-band-location-own-direction-{direction}")
        page.close()


# The filter's example against the room its input lays it in: the words measured in the input's own font, and the
# placeholder's box (an engine keeps its clear's room inside an empty search field unless told not to: there Chromium's
# box, and that of the WebKit these tests run, is 14 px narrower than the field at a desk's type size).
FILTER_EXAMPLE = """() => { const filter = document.querySelector('#files-search'), pen = document.createElement('canvas').getContext('2d');
    pen.font = getComputedStyle(filter).font;
    const room = Math.min(parseFloat(getComputedStyle(filter, '::placeholder').width) || Infinity, filter.clientWidth);
    return {where: filter.closest('.files-band') ? 'band' : 'list', words: pen.measureText(filter.placeholder).width, room,
            field: filter.clientWidth, font: getComputedStyle(filter).fontSize}; }"""


def test_the_filter_example_is_whole_at_either_type_size(files_ui):
    """The filter's example ("Filter current folder...") stands whole in the band at a mouse's 14 px as at a finger's
    16 px (C-6 review, Neon N4 and Astra's polish): the list's head and the band read one basis that counts the search
    capsule's own chrome (its magnifier, gap and insets), where a basis in the words' em alone left a narrow window's
    band 14 px short of the words. A wider face than the Mac's gets the room too (Linux's default sans needs 146.8 px at
    14 px): an empty field keeps no room for its clear (ui.css), so the placeholder's box is the whole field. The desk's
    list head keeps the switch on the next line rather than cutting them
    (test_hidden_files_under_a_finger_is_a_target_of_its_own_and_leaves_the_filter_whole)."""
    ui = files_ui
    for width, height, touch in ((600, 838, False), (420, 838, False), (390, 844, True)):
        page, _ = _files_at(ui, width, height, touch)
        seen = page.evaluate(FILTER_EXAMPLE)
        assert seen["where"] == "band" and seen["words"] <= seen["room"], (width, touch, seen)
        assert seen["room"] >= seen["field"] - 0.5, ("an empty field keeps no room for its clear", width, touch, seen)
        page.close()


# A local file (or, given `words`, those words) dragged to a point and dropped there, dispatched at what lies under the
# point as a desktop's drag reaches it: where that is, whether the enter, the move and the drop were taken (their
# defaults prevented), and whether the drop overlay showed meanwhile and left after the drop.
DROP_AT = """([x, y, words]) => { const target = document.elementFromPoint(x, y), transfer = new DataTransfer();
    if (words) transfer.setData('text/plain', words);
    else transfer.items.add(new File(['upload body'], 'upload.txt', {type: 'text/plain'}));
    const layout = document.querySelector('.files-layout');
    const fire = (type) => { const event = new DragEvent(type, {bubbles: true, cancelable: true, dataTransfer: transfer});
        target.dispatchEvent(event); return event.defaultPrevented; };
    const taken = ['dragenter', 'dragover'].map(fire), on = layout.classList.contains('drag-active');
    taken.push(fire('drop'));
    return {target: target.id || target.getAttribute('class') || target.tagName, on, taken,
            off: !layout.classList.contains('drag-active'),
            where: target.closest('.files-band') ? 'band' : layout.contains(target) ? 'list' : 'elsewhere'}; }"""


def test_a_file_dropped_over_the_band_uploads(files_ui):
    """A file dragged from the desktop onto Files uploads into the folder (C-6 review, Astra A2, a capability the band had
    lost): in the stack layout the filter and the location stand in the band, outside the list's layout, and the page
    takes the drag (files.js), so a drop on either uploads as one on the list's head did; docked, the list's head still
    takes it. Each drop is dispatched at what lies under the point, never at the layout itself."""
    ui = files_ui
    for width, height, touch, places in ((600, 838, False, {"#files-search": "band", "#files-breadcrumb .files-crumb": "band"}),
                                         (390, 844, True, {"#files-search": "band", "#files-breadcrumb .files-crumb": "band"}),
                                         (1280, 800, False, {"#files-search": "list"})):
        page, fixture = _files_at(ui, width, height, touch)
        for selector, where in places.items():
            box, before = page.locator(selector).last.bounding_box(), fixture["uploads"]
            seen = page.evaluate(DROP_AT, [box["x"] + box["width"] / 2, box["y"] + box["height"] / 2])
            assert seen["where"] == where and seen["taken"] == [True, True, True] and seen["on"] and seen["off"], (width, seen)
            for _ in range(200):
                if fixture["uploads"] > before:
                    break
                page.wait_for_timeout(25)
            assert fixture["uploads"] == before + 1, ("the drop asks for the upload", width, selector, fixture["uploads"])
        page.close()


@pytest.mark.parametrize("files_ui", ["chromium"], indirect=True)
def test_a_real_file_let_go_on_files_uploads_under_the_windows_file_drags(files_ui, tmp_path):
    """Files keeps its own drop while the window takes file drags for the rooms (window_file_drop.js): the page cancels
    the drag and names its drop effect before the event reaches the window, which then leaves both alone. A drop effect
    of "none" written there would make the engine refuse the drop, which a dispatched event cannot show, so Chromium's
    protocol drags a real file to the list's head (WebKit has no such door): the overlay shows while it is held, no
    room's field lights, and the drop asks for the upload."""
    dropped = tmp_path / "upload.txt"
    dropped.write_text("upload body", encoding="utf-8")
    page, fixture = _files_at(files_ui, 1280, 800, False)
    box, before = page.locator("#files-search").bounding_box(), fixture["uploads"]
    drag = page.context.new_cdp_session(page)

    def send(kind):
        drag.send("Input.dispatchDragEvent", {"type": kind, "x": box["x"] + box["width"] / 2, "y": box["y"] + box["height"] / 2,
                                              "data": {"items": [], "files": [str(dropped)], "dragOperationsMask": 1}})

    for kind in ("dragEnter", "dragOver"):
        send(kind)
    page.wait_for_selector(".files-layout.drag-active")
    held = page.evaluate("() => [document.querySelectorAll('.chat-input-area.drag-active, #chat-input-area.drag-active').length,"
                         " document.documentElement.dataset.fileDrop || null]")
    send("drop")
    drag.detach()
    for _ in range(200):
        if fixture["uploads"] > before:
            break
        page.wait_for_timeout(25)
    assert held == [0, None], ("no room's field lights over Files", held)
    assert fixture["uploads"] == before + 1, ("the real drop asks for the upload", fixture["uploads"])
    assert page.locator(".files-layout.drag-active").count() == 0, "the overlay leaves after the drop"
    page.close()


def test_words_dragged_onto_the_filter_stay_the_browsers_own_drop(files_ui):
    """Only a drag that carries files is Files' to take (C-6 review, Astra A-R2-1): the page leaves any other drag to the
    browser, so words dragged onto the filter edit it as in any field, with no drop overlay and no upload, in the band
    (a mouse window under 720 px) as at the list's head on a desk. In both engines the drag dispatched at the filter is
    not taken; Chromium also drives a real drag through its protocol, and the words land in the field."""
    ui, engine = files_ui, files_ui["engine"]
    for width, height, where in ((600, 838, "band"), (1280, 800, "list")):
        page, fixture = _files_at(ui, width, height, False)
        box, before = page.locator("#files-search").bounding_box(), fixture["uploads"]
        point = [box["x"] + 12, box["y"] + box["height"] / 2]
        seen = page.evaluate(DROP_AT, [*point, "notes"])
        assert seen["target"] == "files-search" and seen["where"] == where, (width, seen)
        assert seen["taken"] == [False, False, False] and not seen["on"] and seen["off"], ("not taken", width, seen)
        if engine == "chromium":
            drag = page.context.new_cdp_session(page)
            for kind in ("dragEnter", "dragOver", "drop"):
                drag.send("Input.dispatchDragEvent", {"type": kind, "x": point[0], "y": point[1], "data": {
                    "items": [{"mimeType": "text/plain", "data": "notes"}], "dragOperationsMask": 1}})
            drag.detach()
            for _ in range(200):
                if page.input_value("#files-search") == "notes":
                    break
                page.wait_for_timeout(25)
            assert page.input_value("#files-search") == "notes", ("the words land in the filter", width)
        else:
            page.wait_for_timeout(250)  # an upload the drop asked for would have reached the gateway by now
        assert fixture["uploads"] == before, ("nothing uploads", width, fixture["uploads"])
        page.close()


# Files' two sideways strips (the header's command row, the band's location): each one's travel, whether the drawer's
# drag reads it as its own (drawer_drag.js SIDEWAYS_SELECTOR) and its offset; whether the point is on the location and
# a drag starting there is the strip's; and whether the drawer is open.
STRIPS = """async ([x, y]) => { const { SIDEWAYS_SELECTOR } = await import('/static/modules/drawer_drag.js');
    const strip = (el) => ({travel: el.scrollWidth - el.clientWidth, marked: el.matches(SIDEWAYS_SELECTOR), at: Math.abs(el.scrollLeft)});
    const start = document.elementFromPoint(x, y);
    return {row: strip(document.querySelector('#page-files .app-page-toolbar')), location: strip(document.querySelector('#files-breadcrumb')),
            onLocation: Boolean(start?.closest('#files-breadcrumb')), startKept: Boolean(start?.closest(SIDEWAYS_SELECTOR)),
            drawer: document.querySelector('#primary-sidebar').classList.contains('open')}; }"""


def _long_drag(page, x, y):
    """A finger's long drag to the right from (x, y), the way a person opens the drawer (CDP touch, Chromium)."""
    finger = page.context.new_cdp_session(page)
    for kind, dx in [("touchStart", 0), *(("touchMove", 15 * step) for step in range(1, 16)), ("touchEnd", 225)]:
        finger.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": [] if kind == "touchEnd" else [{"x": x + dx, "y": y, "id": 1}]})
        page.wait_for_timeout(12)
    finger.detach()
    page.wait_for_timeout(500)


def test_the_drawer_never_comes_out_over_files_and_a_long_location_keeps_its_own_finger(files_ui):
    """While Files is open as a sheet the list cannot be pulled out over it: a finger's long drag on a location that fits
    moves nothing, one on a location wider than its strip scrolls it back towards its start. Files marks each of its strips
    exactly while it travels (scroll_fade.js `sideways`). The sheet closed, the same drag on the room opens the drawer. The
    marks in both engines, the drags with a real finger in Chromium (CDP touch)."""
    ui, engine = files_ui, files_ui["engine"]
    for names in (None, ["Workspace", "notes", "quarterly-planning", "drafts", "2026", "plan"]):
        page, _ = _files_at(ui, 600, 838, True, names)
        box = page.locator("#files-breadcrumb").bounding_box()
        point = [box["x"] + 4, box["y"] + box["height"] / 2]
        rest, travels = page.evaluate(STRIPS, point), bool(names)
        assert rest["onLocation"] and (rest["location"]["travel"] > 1) is travels, (names, rest)
        assert rest["location"]["marked"] is travels and rest["startKept"] is travels, ("marked exactly while it travels", rest)
        assert rest["row"]["marked"] is (rest["row"]["travel"] > 1), ("the command row too", rest)
        if engine == "chromium":
            _long_drag(page, *point)
            after = page.evaluate(STRIPS, point)
            assert not after["drawer"] and page.locator("html").get_attribute("data-place-open") == "files", after
            if travels:
                assert after["location"]["at"] < rest["location"]["at"], ("the strip's own", rest, after)
            close_place(page)
            _long_drag(page, 200, 400)
            assert page.evaluate(STRIPS, point)["drawer"], "the room gives the drawer its drag again"
        page.close()


# The filter: the layout, where it stands (the band, the list's head), whether it is shown, the focus and its value.
FILTER_STATE = """() => { const filter = document.querySelector('#files-search');
    return {layout: document.documentElement.dataset.layout, place: filter.closest('.files-band') ? 'band'
            : filter.closest('.files-toolbar') ? 'list' : null, shown: filter.getClientRects().length > 0,
            focus: document.activeElement?.id || null, value: filter.value}; }"""


@pytest.mark.parametrize("files_ui", ["chromium"], indirect=True)
def test_a_phone_turned_while_the_filter_composes_keeps_its_letters(files_ui):
    """A phone turned while the filter composes text (an input method's letters not yet committed; C-6 review, Astra
    A1): an engine ends the composition of a node it moves and keeps those letters before the committed text ("に日本"),
    so the header's binder moves nothing while a field it would move composes (page_header.js). Through the turn the
    filter stays shown and focused in the band with its letters; after the commit it takes the turned layout's place,
    the list's head, holding the committed text alone. Chromium alone: it composes through CDP, and Playwright's WebKit
    has no input method driver (the binder's own case is web/tests/page_header.test.js)."""
    ui = files_ui
    page, _ = _files_at(ui, 390, 844, True)
    page.locator("#files-search").focus()
    ime = page.context.new_cdp_session(page)
    ime.send("Input.imeSetComposition", {"text": "に", "selectionStart": 1, "selectionEnd": 1})
    page.set_viewport_size({"width": 844, "height": 390})
    page.wait_for_function("() => document.documentElement.dataset.layout === 'docked'")
    page.evaluate(FRAMES)
    held = page.evaluate(FILTER_STATE)
    assert held == {"layout": "docked", "place": "band", "shown": True, "focus": "files-search", "value": "に"}, held
    ime.send("Input.insertText", {"text": "日本"})
    ime.detach()
    page.wait_for_function("() => document.querySelector('#files-search').closest('.files-toolbar') !== null")
    page.evaluate(FRAMES)
    seen = page.evaluate(FILTER_STATE)
    assert seen == {"layout": "docked", "place": "list", "shown": True, "focus": "files-search", "value": "日本"}, seen
    _capture(page, "files-chromium-turned-while-composing")


SHOWN_ROWS = "() => [...document.querySelectorAll('#files-list .files-entry')].filter((row) => row.getClientRects().length).length"


def test_a_filled_filter_clears_with_one_press_on_its_clear(files_ui):
    """Each search field keeps its own clearing (owner decision 27.11.2026, #4374 item 6): the filter keeps the engine's
    clear, so with the folder filtered one press on the × at the field's end empties it and the whole folder is listed
    again. Find a project, whose own × stands beside its words, shows no second one inside its field."""
    ui = files_ui
    page = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(page)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    # WebKit can see the entries before the opening window accepts focus.
    open_nav(page, "files")
    page.wait_for_selector("#page-files.active .files-entry")
    whole = page.evaluate(SHOWN_ROWS)
    original = page.evaluate(LISTED)
    assert whole == len(original) == 8 and "sample.txt" in original, original
    field = page.locator("#files-search")

    def filter_to_sample():
        field.fill("sample")
        seen = page.evaluate(FILTER_STATE)
        assert seen["value"] == "sample" and seen["focus"] == "files-search", seen
        page.wait_for_function(f"() => ({SHOWN_ROWS})() === 1")
        assert page.evaluate(LISTED) == ["sample.txt"]
        assert page.locator('#files-list .files-entry[data-path="sample.txt"]').is_visible()

    # Locate this engine's native ×, then exercise it once on a freshly filled field.
    filter_to_sample()
    inset = press_native_clear(page, "#files-search")
    assert inset is not None, "the filled filter's own clear empties it"
    page.wait_for_function(f"() => ({SHOWN_ROWS})() === {whole}")
    filter_to_sample()
    box = field.bounding_box()
    page.mouse.click(box["x"] + box["width"] - inset, box["y"] + box["height"] / 2)
    assert field.input_value() == ""
    page.wait_for_function(f"() => ({SHOWN_ROWS})() === {whole}")
    assert page.evaluate(LISTED) == original
    close_place(page)  # The window covers the sidebar until it closes.
    page.locator("#primary-sidebar .nav-find-input").fill("no such project")
    assert page.locator("#primary-sidebar .nav-find-input").input_value() == "no such project"
    assert press_native_clear(page, "#primary-sidebar .nav-find-input") is None, "Find a project's × is its own"
    assert page.locator("#primary-sidebar .nav-find-clear").is_visible()


CAPSULE_MOTION = "() => getComputedStyle(document.querySelector('#files-search').closest('.ui-search')).transitionDuration"


def test_the_filter_capsule_changes_at_once_under_reduced_motion(files_ui):
    """The filter is the one search capsule (owner decision 27.11.2026, #4374 item 6): its focus paint takes the tone's
    time, and none for a reader who asked for reduced motion, as the field it replaced did."""
    ui = files_ui
    page = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(page)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.click('[data-nav-page="files"]')
    page.wait_for_selector("#page-files.active .files-entry")
    moving = page.evaluate(CAPSULE_MOTION)
    page.emulate_media(reduced_motion="reduce")
    still = page.evaluate(CAPSULE_MOTION)
    assert "0s" not in moving.split(", ") and set(still.split(", ")) == {"0s"}, (moving, still)


# The list's own sentence: its words, its ink beside the theme's meta ink, and its contrast on what is painted under it
# (the backgrounds of its ancestors laid over the page's).
LIST_NOTE = """() => {
    const rgba = (value) => { const [r, g, b, a = 1] = value.match(/[\\d.]+/g).map(Number); return {r, g, b, a}; };
    const over = (top, under) => ({r: top.r * top.a + under.r * (1 - top.a), g: top.g * top.a + under.g * (1 - top.a),
                                   b: top.b * top.a + under.b * (1 - top.a), a: 1});
    const lum = ({r, g, b}) => [r, g, b].map((v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; })
        .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
    const probe = document.createElement('span'); probe.style.color = 'var(--text-meta)'; document.body.append(probe);
    const meta = getComputedStyle(probe).color; probe.remove();
    const note = document.querySelector('#files-list .ui-empty');
    if (!note) return {theme: document.documentElement.dataset.theme, text: null};
    const layers = [];
    for (let node = note; node; node = node.parentElement) layers.unshift(rgba(getComputedStyle(node).backgroundColor));
    const light = document.documentElement.dataset.theme === 'light';
    const under = layers.reduce((base, layer) => over(layer, base), light ? {r: 255, g: 255, b: 255, a: 1} : {r: 0, g: 0, b: 0, a: 1});
    const text = over(rgba(getComputedStyle(note).color), under);
    const [high, low] = [lum(text), lum(under)].sort((x, y) => y - x);
    return {theme: document.documentElement.dataset.theme, text: note.textContent, ink: getComputedStyle(note).color, meta,
            contrast: Math.round(((high + 0.05) / (low + 0.05)) * 100) / 100};
}"""


@pytest.mark.parametrize("scheme", ["dark", "light"])
def test_what_the_list_says_in_place_of_rows_reads_in_the_meta_ink(files_ui, scheme):
    """The list's own sentences (what Hidden files leaves out, owner decision 27.11.2026, #4372 item 2, and an empty
    folder) read in the meta ink of either theme, at the reading contrast of 4.5:1 or more (DESIGN principle 5: air is
    spacing, never paleness); the review measured the disabled ink there at 3.1:1 on the light theme."""
    ui = files_ui
    page = ui["new_page"](viewport={"width": 1280, "height": 800}, color_scheme=scheme)
    _files_gateway(page)
    folders = {".": [".cache/", ".zshrc", "Dots/", "Empty/"], "Dots": [".git/", ".env"], "Empty": []}

    def listing(route):
        path = parse_qs(urlparse(route.request.url).query).get("path", ["."])[0]
        entries = [{"name": name.rstrip("/"), "path": name.rstrip("/") if path == "." else f"{path}/{name.rstrip('/')}",
                    "type": "dir" if name.endswith("/") else "file", "size": 3} for name in folders.get(path, [])]
        route.fulfill(json={"path": path, "parent_path": ".", "root_path": "/home/me", "display_path": "/home/me",
                            "breadcrumb": [{"name": "/home/me", "path": "."}], "entries": entries})

    page.route("**/api/files/list*", listing)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.click('[data-nav-page="files"]')
    page.wait_for_selector("#page-files.active .files-entry")
    page.locator(".ui-switch-field", has=page.locator("#files-hidden")).click()
    page.fill("#files-search", "zsh")
    seen = [page.evaluate(LIST_NOTE)]
    page.fill("#files-search", "")
    for folder in ("Dots", "Empty"):
        page.locator(".files-entry").filter(has_text=folder).click()
        page.wait_for_selector("#files-list .files-entry.parent-link")
        seen.append(page.evaluate(LIST_NOTE))
        page.locator(".files-entry.parent-link").click()
        page.wait_for_selector("#files-list .files-entry.parent-link", state="detached")
    assert [note["text"] for note in seen] == ["Only hidden files match.", "Only hidden files here.", "Folder is empty."], seen
    assert all(note["theme"] == scheme and note["ink"] == note["meta"] and note["contrast"] >= 4.5 for note in seen), seen


FAILED_READ = """() => ({status: document.querySelector('#files-preview-status').textContent,
    list: document.querySelector('#files-list').innerText.trim(), on: document.querySelector('#files-hidden').checked})"""


def test_a_folder_whose_first_read_failed_is_never_called_empty(files_ui):
    """A first read that fails says so in the status and the list concludes nothing: Hidden files (owner decision
    27.11.2026, #4372 item 2) or the filter changed then never makes it read "Folder is empty." or "No matches in this
    folder."; once a read answers, an empty folder says so."""
    ui = files_ui
    page = ui["new_page"](viewport={"width": 390, "height": 844}, has_touch=True)
    _files_gateway(page)
    failing = {"on": True}

    def listing(route):
        if failing["on"]:
            route.fulfill(status=503, json={"error": "Files are unavailable."})
            return
        route.fulfill(json={"path": ".", "parent_path": ".", "root_path": "/home/me", "display_path": "/home/me",
                            "breadcrumb": [{"name": "/home/me", "path": "."}], "entries": []})

    page.route("**/api/files/list*", listing)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.evaluate("() => document.querySelector('[data-nav-page=\"files\"]').click()")
    page.wait_for_function("() => document.querySelector('#files-preview-status').textContent.includes('Files are unavailable.')")
    page.locator(".ui-switch-field", has=page.locator("#files-hidden")).click()
    off = page.evaluate(FAILED_READ)
    page.fill("#files-search", "zsh")
    filtered = page.evaluate(FAILED_READ)
    assert not off["on"] and off["list"] == "" and filtered["list"] == "", (off, filtered)
    page.fill("#files-search", "")
    failing["on"] = False
    page.click("#files-refresh")
    page.wait_for_function("() => document.querySelector('#files-list').innerText.trim() === 'Folder is empty.'", timeout=5000)


LISTED = """() => [...document.querySelectorAll('#files-list .files-entry:not(.parent-link) .files-entry-name')].map((name) => name.textContent)"""


def test_a_hidden_folder_past_the_lists_cap_is_found_by_the_filter(files_ui):
    """Hidden entries come last (owner decision 27.11.2026, #4372 item 2: not lost, at the end), so where a folder is
    longer than the host's list its cap cuts them: the filter of such a list asks the host, which matches names before
    the cap, and finds the hidden folder past it (and says "No matches" only when the whole folder has none). A list that
    holds the whole folder is filtered in the page, with no request. The answers here keep the host's order and a cap of 3."""
    ui = files_ui
    page = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(page)
    folders = {".": ["Desktop/", "Documents/", "Projects/", "notes.txt", ".assets/"], "Projects": ["app.py", "readme.md"]}
    asked = []

    def listing(route):
        query = parse_qs(urlparse(route.request.url).query)
        path, needle = query.get("path", ["."])[0], query.get("filter", [""])[0].strip().lower()
        asked.append((path, needle))
        names = sorted((name for name in folders.get(path, []) if needle in name.rstrip("/").lower()),
                       key=lambda name: (name.startswith("."), not name.endswith("/"), name.lower()))
        entries = [{"name": name.rstrip("/"), "path": name.rstrip("/") if path == "." else f"{path}/{name.rstrip('/')}",
                    "type": "dir" if name.endswith("/") else "file", "size": 3} for name in names[:3]]
        route.fulfill(json={"path": path, "parent_path": ".", "root_path": "/home/me", "display_path": "/home/me",
                            "breadcrumb": [{"name": "/home/me", "path": "."}], "entries": entries,
                            "truncated": len(names) > 3, "filter": needle})

    page.route("**/api/files/list*", listing)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    open_nav(page, "files")
    page.wait_for_selector("#page-files.active .files-entry")
    assert page.evaluate(LISTED) == ["Desktop", "Documents", "Projects"], "the cap cuts the hidden folder first"
    page.fill("#files-search", ".ass")
    page.wait_for_selector('#files-list .files-entry[data-path=".assets"]', timeout=5000)
    assert page.evaluate(LISTED) == [".assets"] and asked[-1] == (".", ".ass"), asked
    page.fill("#files-search", "zzz")
    page.wait_for_function("() => document.querySelector('#files-list .ui-empty')?.textContent === 'No matches in this folder.'",
                           timeout=5000)
    page.fill("#files-search", "")
    page.wait_for_function("() => document.querySelectorAll('#files-list .files-entry').length === 3", timeout=5000)
    assert asked[-1] == (".", ""), asked

    # A folder its list holds whole: the filter narrows the rows in the page and asks the host nothing.
    page.locator(".files-entry").filter(has_text="Projects").click()
    page.wait_for_selector("#files-list .files-entry.parent-link")
    reads = len(asked)
    page.fill("#files-search", "app")
    assert page.evaluate(LISTED) == ["app.py"] and len(asked) == reads, asked[reads:]


def _held_folders(page, folders, cap=3):
    """The host for these cases: the host's order, the filter matched before a cap, every answer held until released."""
    asked, held = [], []

    def listing(route):
        query = parse_qs(urlparse(route.request.url).query)
        path, needle = query.get("path", ["."])[0], query.get("filter", [""])[0].strip().lower()
        names = sorted((name for name in folders.get(path, []) if needle in name.rstrip("/").lower()),
                       key=lambda name: (name.startswith("."), not name.endswith("/"), name.lower()))
        entries = [{"name": name.rstrip("/"), "path": name.rstrip("/") if path == "." else f"{path}/{name.rstrip('/')}",
                    "type": "dir" if name.endswith("/") else "file", "size": 3} for name in names[:cap]]
        asked.append((path, needle))
        held.append(lambda: route.fulfill(json={
            "path": path, "parent_path": ".", "root_path": "/home/me", "display_path": "/home/me",
            "breadcrumb": [{"name": "/home/me", "path": "."}], "entries": entries, "truncated": len(names) > cap, "filter": needle}))

    page.route("**/api/files/list*", listing)

    def answer(count=1):  # the next answers asked for, in the order asked, once each has been asked
        for _ in range(count):
            for _ in range(200):
                if held:
                    break
                page.wait_for_timeout(25)
            held.pop(0)()
        page.evaluate(FRAMES)
    return asked, held, answer


LIST_STATE = """() => ({names: [...document.querySelectorAll('#files-list .files-entry:not(.parent-link) .files-entry-name')]
    .map((name) => name.textContent), note: document.querySelector('#files-list .ui-empty')?.textContent || null,
    status: document.querySelector('#files-preview-status').textContent})"""


def test_a_folder_answer_that_comes_back_after_the_filter_changed_never_paints_over_it(files_ui):
    """The Files filter (owner decision 27.11.2026, #4372 item 2, and the delta review of its fixes): an answer that holds
    part of a folder answers only the filter it was asked with. In a whole folder, `notes` typed and Refresh pressed,
    then `plan` typed while that read is out: plan.txt shows at once, the answer for `notes` comes back and paints nothing
    over it, and the folder is read again with `plan`. An answer whose filter is still the typed one paints, once. In a
    folder longer than its list, a filter typed before the first answer is read after it, and finds the hidden folder."""
    ui = files_ui
    page = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(page)
    asked, held, answer = _held_folders(page, {".": ["notes.txt", "plan.txt"]})
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    open_nav(page, "files")
    answer()
    page.wait_for_selector("#page-files.active .files-entry")
    page.fill("#files-search", "notes")
    assert page.evaluate(LIST_STATE)["names"] == ["notes.txt"]
    page.click("#files-refresh")
    page.fill("#files-search", "plan")
    assert page.evaluate(LIST_STATE)["names"] == ["plan.txt"], "a whole folder's list is filtered at once"
    answer()  # the read asked with `notes` comes back
    for _ in range(200):  # the page reads the folder again with `plan` once it has read that answer: wait until it asks
        if asked[-1:] == [(".", "plan")]:
            break
        page.wait_for_timeout(25)
    late = page.evaluate(LIST_STATE)
    assert late["names"] == ["plan.txt"] and late["note"] is None, ("the late answer paints nothing", late)
    assert asked[-2:] == [(".", "notes"), (".", "plan")], asked
    answer()  # the folder read again with `plan`
    assert page.evaluate(LIST_STATE) == {"names": ["plan.txt"], "note": None, "status": ""}
    # An answer for the filter as it is now paints at once, read once.
    reads = len(asked)
    page.click("#files-refresh")
    answer()
    assert page.evaluate(LIST_STATE)["names"] == ["plan.txt"] and asked[reads:] == [(".", "plan")], asked[reads:]

    first = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(first)
    asked, held, answer = _held_folders(first, {".": ["Desktop/", "Documents/", "Projects/", "notes.txt", ".assets/"]})
    first.goto(ui["url"] + "/")
    first.wait_for_selector("#page-chat")
    open_nav(first, "files")
    for _ in range(200):
        if held:
            break
        first.wait_for_timeout(25)
    first.fill("#files-search", ".ass")  # typed before the folder's first answer
    answer()  # the first answer, asked with no filter and cut at the cap: not painted, the folder read again with `.ass`
    for _ in range(200):  # the page sends that read once it has read the first answer: wait until it is asked
        if len(asked) > 1:
            break
        first.wait_for_timeout(25)
    assert first.evaluate(LIST_STATE)["names"] == [] and asked == [(".", ""), (".", ".ass")], asked
    answer()
    assert first.evaluate(LIST_STATE)["names"] == [".assets"], asked

    # A folder being opened stays the one opened: in a filtered list, Projects pressed, the filter cleared while that read is
    # out. Its answer (asked with `pro`) paints nothing and Projects is read again with no filter; the folder left is not.
    opening = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(opening)
    asked, held, answer = _held_folders(opening, {".": ["Desktop/", "Documents/", "Projects/", "notes.txt", ".assets/"],
                                                  "Projects": ["app.py", "plan.txt", "readme.md", "zeta.md"]})
    opening.goto(ui["url"] + "/")
    opening.wait_for_selector("#page-chat")
    open_nav(opening, "files")
    answer()
    opening.wait_for_selector("#page-files.active .files-entry")
    opening.fill("#files-search", "pro")
    answer()
    opening.click('#files-list .files-entry[data-path="Projects"]')
    opening.fill("#files-search", "")
    answer(2)
    seen = opening.evaluate(LIST_STATE)
    assert asked[-2:] == [("Projects", "pro"), ("Projects", "")], asked
    assert seen["names"] == ["app.py", "plan.txt", "readme.md"] and opening.is_visible("#files-list .files-entry.parent-link"), seen

    # The other way round: a read that a file's opening superseded holds nothing back. In a folder longer than its list,
    # Refresh pressed, aa.txt opened while that read is out, `zz` typed once its preview shows: the filter is read at once,
    # the dropped read's answer paints nothing, zz.txt is listed and aa.txt stays open (the second review pass found the
    # filter never sent and aa, bb, cc kept for good).
    superseded = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(superseded)
    asked, held, answer = _held_folders(superseded, {".": ["aa.txt", "bb.txt", "cc.txt", "zz.txt"]})
    superseded.goto(ui["url"] + "/")
    superseded.wait_for_selector("#page-chat")
    open_nav(superseded, "files")
    answer()
    superseded.wait_for_selector("#page-files.active .files-entry")
    superseded.click("#files-refresh")
    superseded.click('#files-list .files-entry[data-path="aa.txt"]')
    superseded.wait_for_function("() => document.querySelector('#files-preview-path').textContent.includes('aa.txt')")
    superseded.fill("#files-search", "zz")
    answer()  # the Refresh read, dropped since the file opened
    for _ in range(200):
        if (".", "zz") in asked:
            break
        superseded.wait_for_timeout(25)
    assert asked[-2:] == [(".", ""), (".", "zz")], ("the filter is read, not held back by the dropped read", asked)
    answer()
    seen = superseded.evaluate(LIST_STATE)
    assert seen["names"] == ["zz.txt"] and seen["note"] is None, seen
    assert "aa.txt" in superseded.inner_text("#files-preview-path"), "the file opened stays open"


def test_a_filter_typed_in_a_folder_longer_than_its_list_keeps_the_status(files_ui):
    """A filter asks the host again in a folder longer than its list (the Files order, owner decision 27.11.2026, #4372
    item 2); with nothing chosen that read redraws the preview's note, and it keeps the folder's status as the filter
    did before (a copy waiting for Paste still says so). Opening another folder still clears it."""
    ui = files_ui
    page = ui["new_page"](viewport={"width": 1280, "height": 800})
    _files_gateway(page)
    asked, held, answer = _held_folders(page, {".": ["Desktop/", "Documents/", "Projects/", "notes.txt", ".assets/"]})
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat")
    page.click('[data-nav-page="files"]')
    answer()
    page.wait_for_selector("#page-files.active .files-entry")
    page.click('#files-list .files-entry[data-path="Projects"]', button="right")
    page.click('#files-context-menu [data-action="copy"]')
    waiting = page.evaluate(LIST_STATE)["status"]
    assert waiting.startswith("Copy ready: Projects"), waiting
    page.fill("#files-search", "pro")
    answer()
    assert page.evaluate(LIST_STATE) == {"names": ["Projects"], "note": None, "status": waiting}, asked
    page.click('#files-list .files-entry[data-path="Projects"]')
    answer()
    assert page.evaluate(LIST_STATE)["status"] == "", "opening a folder clears it, as before"


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_project_sources_keep_selected_target(direct_server_with_data, engine):  # noqa: F811
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.goto(direct_server_with_data["url"], wait_until="domcontentloaded")
            page.wait_for_selector("#nav-projects-add")
            page.evaluate("""async () => {
                window.projectModule = await import('/static/modules/project_create.js');
                window.projectPayloads = [];
                window.projectResult = 'pending';
                window.openTestProject = () => window.projectModule.openNewProjectDialog({
                    apiClient: {
                        fsDirs: async (path) => ({path: path || '/workspace', parent: path && path !== '/workspace' ? '/workspace' : '',
                            dirs: path && path !== '/workspace' ? [] : [{name:'Chosen folder', path:'/workspace/chosen'}, {name:'Other folder', path:'/workspace/other'}]}),
                        projectCreate: async payload => { window.projectPayloads.push(payload); return {project: {id:'created', name:payload.name}}; },
                    },
                }).then(value => { window.projectResult = value; });
            }""")
            for source in ["fileless", "genesis", "attach", "clone"]:
                opener = page.locator("#nav-projects-add")
                opener.focus()
                page.evaluate("window.openTestProject(); undefined")
                name = page.locator("[data-np-name]")
                expect(name).to_be_focused()
                # The foot's Cancel is the one way out (no head Close, U024); the focus still wraps inside the dialog.
                expect(page.locator('.new-project-dialog [aria-label="Close"]')).to_have_count(0)
                page.keyboard.press("Shift+Tab")
                expect(page.locator("[data-np-create]")).to_be_focused()
                page.keyboard.press("Tab")
                expect(name).to_be_focused()
                page.locator("[data-np-name]").fill("Scoped project")
                page.locator(f'input[name="np-source"][value="{source}"]').check()
                expected = {"name": "Scoped project"}
                if source == "fileless":
                    expected["no_folder"] = True  # the choice the dialog shows is the one it sends, never a default behind it
                elif source == "genesis":
                    expected["with_workspace"] = True
                elif source == "attach":
                    page.get_by_role("button", name="Chosen folder", exact=True).click()
                    page.get_by_role("button", name="Select this folder", exact=True).click()
                    page.get_by_role("button", name=".. (up)", exact=True).click()
                    page.get_by_role("button", name="Other folder", exact=True).click()
                    expect(page.locator("[data-np-path]")).to_contain_text("/workspace/other")
                    chosen_line = page.locator(".new-project-dialog .ui-modal-actions [data-np-selected]")
                    expect(chosen_line.locator('bdi[dir="ltr"]')).to_have_text("/workspace/chosen")
                    page.locator("[data-np-initgit]").check()
                    expected.update(path="/workspace/chosen", from_picker=True, init_git=True)
                    _capture(page, f"project-{engine}-selected-target")
                elif source == "clone":
                    page.locator("[data-np-giturl]").fill("https://example.com/repository.git")
                    expected["git_url"] = "https://example.com/repository.git"
                page.locator("[data-np-create]").click()
                expect(page.locator(".new-project-backdrop")).to_have_count(0)
                expect(opener).to_be_focused()
                assert page.evaluate("window.projectPayloads.at(-1)") == expected
            assert len(page.evaluate("window.projectPayloads")) == 4
            page.evaluate("window.openTestProject(); undefined")
            page.keyboard.press("Escape")
            expect(page.locator(".new-project-backdrop")).to_have_count(0)
            assert page.evaluate("window.projectResult") is None
            expect(opener).to_be_focused()
            assert len(page.evaluate("window.projectPayloads")) == 4
            page.evaluate("""() => window.projectModule.openProjectRowMenu({id:'example', name:'Scoped project'}, {
                anchorEl: document.querySelector('#nav-projects-add'), apiClient: {},
            })""")
            # The menu opens on its first item, Pin since the sidebar pins (#2006); the keyboard goes on to Rename.
            expect(page.get_by_role("menuitem", name="Pin", exact=True)).to_be_focused()
            page.keyboard.press("ArrowDown")
            expect(page.get_by_role("menuitem", name="Rename…", exact=True)).to_be_focused()
            page.keyboard.press("Enter")
            expect(page.locator("[data-confirm-input]")).to_be_focused()
            page.keyboard.press("Escape")
            expect(opener).to_be_focused()
        finally:
            browser.close()


@pytest.mark.parametrize("theme", ["dark", "light"])
def test_project_dialogs_share_server_folder_picker(direct_server_with_data, tmp_path, theme):  # noqa: F811
    sync_api = pytest.importorskip("playwright.sync_api")
    server = direct_server_with_data
    url = server["url"]
    selected = (tmp_path / "Field notes").resolve()
    selected.mkdir()
    alternate = tmp_path / "Second folder"
    alternate.mkdir()
    (selected / "Settings").mkdir()
    (selected / "Settings" / ".git").mkdir()
    (selected / "Orchard of Leases").mkdir()
    for index in range(12):
        (selected / f"Field survey {index + 1:02}").mkdir()
        (tmp_path / f"Sibling {index + 1:02}").mkdir()
    frames = producer_evidence_dir(tmp_path / "frames", f"project-picker-{theme}")
    with sync_api.sync_playwright() as pw:
        browser = _browser(pw, "chromium")
        try:
            viewport = {"width": 1280, "height": 900} if theme == "dark" else {"width": 390, "height": 844}
            page = browser.new_page(viewport=viewport, color_scheme=theme)
            page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
            errors, failed = record_console_errors(page), record_failed_loads(page)
            writes = []
            page.on("request", lambda req: writes.append(req.post_data_json) if req.method == "POST"
                    and urlparse(req.url).path in {"/api/projects", "/api/projects/repair/folder"} else None)
            assert page.request.post(f"{url}/api/projects", data={
                "id": "repair", "name": "Repair", "no_folder": True,
            }).ok
            page.goto(url, wait_until="domcontentloaded")
            page.wait_for_selector("#nav-projects-add", state="attached")
            page.evaluate("""async () => {
                const { apiClient } = await import('/static/modules/api_client.js');
                const { openNewProjectDialog } = await import('/static/modules/project_create.js');
                const { openProjectFolderDialog } = await import('/static/modules/project_folder.js');
                window.openNewProject = () => { openNewProjectDialog({apiClient}); };
                window.openWorkingFolder = () => {
                    openProjectFolderDialog({apiClient, project: {id: 'repair', name: 'Repair'}});
                };
            }""")
            expect = sync_api.expect
            address = page.get_by_role("textbox", name="Folder path")
            target = page.locator("[data-np-selected]")
            select = page.get_by_role("button", name="Select this folder", exact=True)
            at = page.locator("[data-np-path] strong")
            directory_list = page.locator("[data-np-dirs]")

            def open_path(path):
                address.fill(str(path))
                address.press("Enter")
                expect(at).to_have_text(str(path))

            def stage():
                address.fill(f'"{selected}"')
                address.press("Enter")
                expect(at).to_have_text(str(selected))
                expect(page.get_by_role("button", name="Field survey 01", exact=True)).to_be_visible()
                expect(directory_list).to_have_attribute("data-scroll-below", "")
                expect(directory_list).not_to_have_attribute("data-scroll-above", "")
                expect(target.locator("bdi")).to_have_count(0)  # opening a folder stages nothing
                select.click()
                expect(target).to_contain_text(str(selected))  # the staged folder reads at the confirmation
                expect(target).to_have_attribute("data-i18n-fmt", "Selected folder: {path}")
                expect(target.locator('bdi[dir="ltr"]')).to_have_text(str(selected))

            page.evaluate("window.openNewProject()")
            page.locator("[data-np-name]").fill("Field notes")
            page.locator('input[name="np-source"][value="attach"]').check()
            expect(page.locator("[data-np-help]")).to_contain_text("on the Ouroboros server")
            expect(page.locator("#new-project-init-git-help")).to_be_visible()
            start = page.request.get(f"{url}/api/fs/dirs").json()
            expect(at).to_have_text(start["path"])
            page.get_by_role("button", name=".. (up)", exact=True).click()
            expect(at).to_have_text(start["parent"])
            open_path(selected.anchor)
            expect(select).to_have_count(0)
            def use_spanish(translate_selection=False, opening="Abriendo carpeta…"):
                page.evaluate("""async ([translateSelection, opening]) => {
                    const i18n = await import('/static/modules/i18n.js');
                    window.folderPickerMisses = [];
                    // The page's own words. What the server said leaves marked, and the dictionary's door keeps a name out of it.
                    i18n.setMissTransport(({items}) => window.folderPickerMisses.push(
                        ...items.filter(({context}) => context.said !== 'server').map(({key}) => key)));
                    i18n.applyPayload({language: 'es', entries: {
                        Settings: {text: 'Configuración'}, 'Open folder': {text: 'Abrir carpeta'},
                        Drives: {text: 'Unidades'}, 'Opening folder…': {text: opening},
                        'Details': {text: 'Detalles'},
                        '{name} (Git repository)': {text: 'Repositorio Git: {name}'},
                        ...(translateSelection ? {'Selected folder: {path}': {text: 'Carpeta elegida: {path}'}} : {}),
                    }});
                    i18n.translateNow(document.querySelector('[role="dialog"][aria-modal="true"]'));
                }""", [translate_selection, opening])
                expect(page.get_by_role("button", name="Abrir carpeta")).to_be_visible()

            def use_english():
                page.evaluate("""async () => {
                    const i18n = await import('/static/modules/i18n.js');
                    i18n.applyPayload({language: 'en'});
                }""")

            if os.name == "nt":
                page.get_by_role("button", name=".. (up)", exact=True).click()
                expect(at).to_have_text("Drives")
                expect(page.get_by_role("button", name=selected.anchor, exact=True)).to_be_visible()
                page.screenshot(path=str(frames / "roots.png"))
                use_spanish()
                page.screenshot(path=str(frames / "roots-es.png"))
                expect(at).to_have_text("Unidades")
                use_english()
                expect(at).to_have_text("Drives")
            else:
                page.screenshot(path=str(frames / "roots.png"))
            stage()
            expect(page.locator(".new-project-dialog .ui-modal-actions [data-np-selected]")).to_be_visible()

            def check_error(result, detail, frame, *, already_revealed=False):
                expect(result.locator("[data-i18n-server]")).to_contain_text(detail)
                expect(result.get_by_text("Detalles", exact=True)).to_be_visible()
                misses = page.evaluate("""async () => {
                    const i18n = await import('/static/modules/i18n.js');
                    i18n.translateNow(document.querySelector('[role="dialog"][aria-modal="true"]'));
                    return [...window.folderPickerMisses, ...i18n.pendingMisses()];
                }""")
                assert not any(detail in key for key in misses)
                if already_revealed:
                    clear = result.locator("[data-i18n-server]").evaluate("""async line => {
                        await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
                        const body = line.closest('.ui-modal-body');
                        const area = body.getBoundingClientRect(), style = getComputedStyle(body);
                        const depth = Math.min(parseFloat(style.getPropertyValue('--scroll-fade-edge')) || 0,
                            area.height * (parseFloat(style.getPropertyValue('--scroll-fade-limit')) || 1));
                        const top = Math.max(0, area.top + (body.hasAttribute('data-scroll-above') ? depth : 0));
                        const bottom = Math.min(innerHeight, area.bottom - (body.hasAttribute('data-scroll-below') ? depth : 0));
                        const range = document.createRange();
                        range.selectNodeContents(line);
                        const lines = [...range.getClientRects()].map(rect => [rect.top, rect.bottom]);
                        return {top, bottom, lines, fits: lines.length > 0 &&
                            lines.every(([first, last]) => first >= top - 1 && last <= bottom + 1)};
                    }""")
                    assert clear["fits"], clear
                else:
                    result.scroll_into_view_if_needed()
                page.screenshot(path=str(frames / f"{frame}.png"))

            def fail_navigation(result, frame):
                missing = selected / "Missing address"
                address.fill(str(missing))
                address.press("Enter")
                check_error(result, str(missing), frame)
                expect(at).to_have_text(str(selected))
                expect(target).to_contain_text(str(selected))

            def fail_save(button, endpoint, result, detail, frame):
                page.route(f"**{endpoint}", lambda route: route.fulfill(status=400, json={
                    "error": f"This folder cannot be used: {detail}",
                }), times=1)
                button.click()
                check_error(result, detail, frame)
                expect(button).to_be_enabled()
                expect(target).to_contain_text(str(selected))

            def fail_folder_check(button, endpoint, result, frame, *, snapshot=False):
                # Start at the top with the action in the fixed footer. Nothing scrolls the result into view for the test.
                _resize(page, 390, 640)
                body = page.locator(".new-project-dialog .ui-modal-body")
                body.evaluate("el => { el.scrollTop = 0; }")
                if snapshot:
                    expect(page.locator("[data-np-name]")).to_be_in_viewport(ratio=1)
                    assert result.evaluate("el => el.getBoundingClientRect().top >= el.parentElement.getBoundingClientRect().bottom")
                expect(button).to_be_in_viewport(ratio=1)
                detail = "Git inspection has not confirmed exit"
                words = f"Project folder could not be checked: {detail}."
                if snapshot:
                    words = "A local Git snapshot may already exist. Check the folder before trying again. " + words
                page.route(f"**{endpoint}", lambda route: route.fulfill(status=503, json={
                    "error": words, "error_code": "project_folder_unsettled",
                }), times=1)
                button.click()
                expect(result.locator("[data-i18n-server]")).to_have_text(words)
                check_error(result, detail, frame, already_revealed=True)
                expect(button).to_be_enabled()
                expect(target).to_contain_text(str(selected))
                _resize(page, **viewport)

            use_spanish(translate_selection=True)
            settings = page.get_by_role("button", name="Repositorio Git: Settings", exact=True)
            expect(settings).to_contain_text("Settings")
            expect(settings).to_have_attribute("title", str(selected / "Settings"))
            expect(target).to_have_text(f"Carpeta elegida: {selected}")
            expect(target.locator('bdi[dir="ltr"]')).to_have_text(str(selected))
            expect(at).to_have_attribute("data-i18n-authored", "")
            assert not page.evaluate("""async (folder) => {
                const i18n = await import('/static/modules/i18n.js');
                return [...window.folderPickerMisses, ...i18n.pendingMisses()]
                    .some((key) => key.includes(folder) || key.includes('Orchard of Leases'));
            }""", str(selected))
            use_english()
            expect(page.get_by_role("button", name="Settings (Git repository)", exact=True)).to_be_visible()
            expect(target).to_contain_text(str(selected))
            page.screenshot(path=str(frames / "new-project-dirs.png"))
            init_git = page.locator("[data-np-initgit]")
            init_git.check()
            directory_list.evaluate("el => { el.scrollTop = el.scrollHeight; }")
            expect(directory_list).to_have_attribute("data-scroll-above", "")
            expect(directory_list).not_to_have_attribute("data-scroll-below", "")
            pending = page.locator("[data-np-pending]")
            waiting = []

            def hold_listing(route):
                waiting.append(route)

            page.route("**/api/fs/dirs?path=*", hold_listing, times=1)
            # A translation longer than the caption's line is cut at its end: it covers no word and moves nothing.
            long_wait = "Abriendo la carpeta elegida en el servidor de Ouroboros, un momento, por favor…"
            use_spanish(opening=long_wait)
            address.fill(str(selected.parent))
            listing = page.locator("[data-np-listing]")
            before_pending = [target.bounding_box(), listing.bounding_box()]
            with page.expect_request(lambda req: urlsplit(req.url).path == "/api/fs/dirs"):
                address.press("Enter")
            expect(pending).to_have_text(long_wait)
            expect(at).to_have_text(str(selected))
            expect(target).to_contain_text(str(selected))
            assert [target.bounding_box(), listing.bounding_box()] == before_pending
            waiting_box = pending.bounding_box()
            caption_box = page.locator(".new-project-browser-caption label").bounding_box()
            assert waiting_box["x"] >= caption_box["x"] + caption_box["width"], (waiting_box, caption_box)
            page.screenshot(path=str(frames / "new-project-opening-es.png"))
            use_english()
            expect(pending).to_have_text("Opening folder…")
            page.screenshot(path=str(frames / "new-project-opening.png"))
            waiting.pop().continue_()
            expect(at).to_have_text(str(selected.parent))
            expect(pending).to_be_empty()
            expect(target).to_contain_text(str(selected))
            expect(directory_list).not_to_have_attribute("data-scroll-above", "")
            expect(directory_list).to_have_attribute("data-scroll-below", "")
            assert directory_list.evaluate("el => el.scrollTop") == 0
            expect(init_git).to_be_checked()
            open_path(alternate)
            select.click()
            expect(init_git).not_to_be_checked()
            open_path(selected)
            select.click()
            expect(page.locator("[data-np-trust]")).to_be_in_viewport(ratio=1)
            assert writes == []
            page.screenshot(path=str(frames / "new-project.png"))
            # Right-to-left words leave every server path reading left to right.
            page.evaluate("() => { window.dirBefore = document.documentElement.dir; document.documentElement.dir = 'rtl'; }")
            paths = page.locator("[data-np-path] strong bdi, [data-np-selected] bdi")
            assert paths.evaluate_all("els => els.map((el) => getComputedStyle(el).direction)") == ["ltr", "ltr"]
            assert page.locator(".new-project-dialog .ui-modal-body").evaluate("el => el.scrollWidth - el.clientWidth") <= 1
            page.screenshot(path=str(frames / "new-project-rtl.png"))
            page.evaluate("document.documentElement.dir = window.dirBefore")
            use_spanish()
            # A failed open reads in the folder browser's own result line, never in the dialog's create/save line.
            fail_navigation(page.locator("[data-np-browse-error]"), "new-project-open-error")
            fail_save(page.locator("[data-np-create]"), "/api/projects", page.locator("[data-np-error]"),
                      str(selected / "New project refusal"), "new-project-save-error")
            init_git.check()
            fail_folder_check(page.locator("[data-np-create]"), "/api/projects", page.locator("[data-np-error]"),
                              "new-project-unsettled-git", snapshot=True)
            init_git.uncheck()
            use_english()
            with page.expect_response(lambda resp: resp.request.method == "POST" and urlparse(resp.url).path == "/api/projects") as sent:
                page.locator("[data-np-create]").click()
            assert sent.value.ok, sent.value.text()
            assert sent.value.json()["project"]["working_dir"] == str(selected)
            expect(page.locator(".new-project-dialog")).to_have_count(0)
            create = {"name": "Field notes", "path": str(selected), "from_picker": True, "init_git": False}
            assert writes == [create, {**create, "init_git": True}, create]

            page.evaluate("window.openWorkingFolder()")
            save = page.locator("[data-pf-save]")
            expect(address).to_be_visible()
            expect(page.locator("[data-pf-help]")).to_contain_text("on the Ouroboros server")
            expect(save).to_be_disabled()
            stage()
            expect(page.locator(".project-folder-dialog .ui-modal-actions [data-np-selected]")).to_be_visible()
            expect(save).to_be_enabled()
            expect(page.locator("[data-pf-trust]")).to_be_in_viewport(ratio=1)
            page.screenshot(path=str(frames / "working-folder.png"))
            use_spanish()
            fail_navigation(page.locator("[data-np-browse-error]"), "working-folder-open-error")
            fail_save(save, "/api/projects/repair/folder", page.locator("[data-pf-error]"),
                      str(selected / "Working folder refusal"), "working-folder-save-error")
            fail_folder_check(save, "/api/projects/repair/folder", page.locator("[data-pf-error]"), "working-folder-unsettled-git")
            use_english()
            page.locator("[data-pf-cancel]").click()
            expect(page.locator(".project-folder-dialog")).to_have_count(0)
            assert len(writes) == 5
            assert not page.request.get(f"{url}/api/projects/repair/folder").json()["folder"]["folder"]

            page.evaluate("window.openWorkingFolder()")
            stage()
            with page.expect_response(lambda resp: resp.request.method == "POST"
                                      and urlparse(resp.url).path == "/api/projects/repair/folder") as sent:
                save.click()
            assert sent.value.ok, sent.value.text()
            assert sent.value.json()["folder"]["folder"] == str(selected)
            expect(page.locator(".project-folder-dialog")).to_have_count(0)
            assert len(writes) == 6 and writes[-1]["path"] == str(selected) and writes[-1]["from_picker"] is True
            expected_refusals = {("/api/fs/dirs", 404): 2, ("/api/projects", 400): 1, ("/api/projects", 503): 1,
                                 ("/api/projects/repair/folder", 400): 1, ("/api/projects/repair/folder", 503): 1}
            for path, status in failed:
                if expected_refusals.get((path, status), 0):
                    expected_refusals[path, status] -= 1
                    line = f"Failed to load resource: the server responded with a status of {status} "
                    entry = next((error for error in errors if error[1] == path and error[0].startswith(line)), None)
                    if entry:
                        errors.remove(entry)
            assert not any(expected_refusals.values())
            assert not unexpected_console_errors(errors, failed)
        finally:
            browser.close()


def _hit_target(page, selector):
    return page.locator(selector).evaluate("""el => {
        const rect = el.getBoundingClientRect();
        const hit = document.elementFromPoint(rect.x + rect.width / 2, rect.y + rect.height / 2);
        return {visible: rect.x >= 0 && rect.y >= 0 && rect.right <= innerWidth && rect.bottom <= innerHeight,
            hit: !!hit && (hit === el || el.contains(hit)), rect: {x:rect.x, y:rect.y, width:rect.width, height:rect.height}};
    }""")


_GIT_FIELD_GEOMETRY = """() => {
    const body = document.querySelector('.new-project-dialog .ui-modal-body');
    const style = getComputedStyle(body), area = body.getBoundingClientRect();
    const depth = Math.min(parseFloat(style.getPropertyValue('--scroll-fade-edge')) || 0,
        area.height * (parseFloat(style.getPropertyValue('--scroll-fade-limit')) || 0));
    const rect = (selector) => document.querySelector(selector).getBoundingClientRect();
    const [box, help] = [rect('[data-np-initgit]'), rect('#new-project-init-git-help')];
    // The clear part is what the mask leaves: an end fades only while the body scrolls past it.
    return {top: area.top + (body.hasAttribute('data-scroll-above') ? depth : 0),
        bottom: area.bottom - (body.hasAttribute('data-scroll-below') ? depth : 0),
        box: [box.top, box.bottom], help: [help.top, help.bottom]};
}"""


_PARK_GIT_BOX = """() => {
    const body = document.querySelector('.new-project-dialog .ui-modal-body');
    const style = getComputedStyle(body), area = body.getBoundingClientRect();
    const depth = Math.min(parseFloat(style.getPropertyValue('--scroll-fade-edge')) || 0,
        area.height * (parseFloat(style.getPropertyValue('--scroll-fade-limit')) || 0));
    const box = document.querySelector('[data-np-initgit]').getBoundingClientRect();
    body.scrollTop += box.bottom - (area.bottom - depth - 4);  // the box just clear, its help still below
}"""


def _resize(page, width, height):
    page.set_viewport_size({"width": width, "height": height})
    page.evaluate("""async () => {
        await new Promise(requestAnimationFrame);
        await Promise.all(document.getAnimations().filter(animation =>
            animation.effect?.getComputedTiming().iterations !== Infinity
        ).map(animation => animation.finished.catch(() => {})));
    }""")


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_files_project_actions_fit_available_viewport(direct_server_with_data, engine):  # noqa: F811
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.add_init_script("window.pywebview = {api: {}}")  # the desktop app's window has the third button
            _files_gateway(page)
            page.goto(direct_server_with_data["url"] + "/#files", wait_until="domcontentloaded")
            page.locator(".files-entry").filter(has_text="sample.txt").click()
            page.locator(".files-editor").fill("Editable content with a long file path")
            failures = []
            for width, height in [(320, 640), (390, 844), (640, 360), (641, 640), (760, 640),
                                  (768, 640), (980, 700), (981, 700), (1280, 800)]:
                _resize(page, width, height)
                for selector in ["#files-save", "#files-download", "#files-open-external"]:
                    result = _hit_target(page, selector)
                    if not result["visible"] or not result["hit"]:
                        failures.append({"surface": "Files", "width": width, "height": height, "selector": selector, **result})
                editable = page.locator('.files-editor').evaluate("""el => {
                    let rect = el.getBoundingClientRect();
                    let top = Math.max(0, rect.top), bottom = Math.min(innerHeight, rect.bottom);
                    for (let parent = el.parentElement; parent; parent = parent.parentElement) {
                        if (getComputedStyle(parent).overflowY !== 'visible') {
                            const box = parent.getBoundingClientRect();
                            top = Math.max(top, box.top); bottom = Math.min(bottom, box.bottom);
                        }
                    }
                    return {visibleHeight: bottom - top, lineHeight: parseFloat(getComputedStyle(el).lineHeight)};
                }""")
                if editable['visibleHeight'] < editable['lineHeight']:
                    failures.append({"surface": "Files editor", "width": width, "height": height, **editable})
                if width in {320, 390}:
                    _capture(page, f"files-{engine}-{width}-actions")
            # Dialog content can scroll; the dialog frame and its actions stay in view.
            page.evaluate("""async () => {
                const module = await import('/static/modules/project_create.js');
                window.openGeometryProject = () => module.openNewProjectDialog({apiClient:{
                    fsDirs: async () => ({path:'/workspace/' + 'long-folder-name-'.repeat(8), dirs:[]}),
                }});
            }""")
            for width, height in [(320, 640), (390, 844), (640, 360)]:
                _resize(page, width, height)
                page.evaluate("window.openGeometryProject(); undefined")
                page.locator('[name="np-source"][value="attach"]').check()
                expect(page.locator("[data-np-path]")).to_contain_text("long-folder-name")
                for selector in [".new-project-dialog", "[data-np-create]", ".new-project-dialog .ui-modal-actions [data-np-cancel]"]:
                    result = _hit_target(page, selector)
                    if not result["visible"] or (selector != ".new-project-dialog" and not result["hit"]):
                        failures.append({"surface": "Project", "width": width, "height": height, "selector": selector, **result})
                _capture(page, f"project-{engine}-{width}x{height}-actions")
                page.keyboard.press("Escape")
            assert not failures, json.dumps(failures, indent=2)
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_phone_keeps_the_chosen_path_and_consent_usable_while_a_listing_waits(direct_server_with_data, engine):  # noqa: F811
    """Under a finger long paths wrap, the folder rows and the path's button are full targets, and staging a folder
    asks for the Git consent again. At 320px, longer names for the field and its button and a waiting translation longer
    than its room keep the field and those words a useful width, cover no word and move nothing below them."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    long = "/workspace/" + "long-folder-name-" * 8
    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844}, has_touch=True)
            page.goto(direct_server_with_data["url"], wait_until="domcontentloaded")
            page.wait_for_selector("#nav-projects-add", state="attached")
            assert page.evaluate("matchMedia('(pointer: coarse)').matches"), "a touch page reports a coarse pointer"
            page.evaluate("""async (long) => {
                const {openNewProjectDialog} = await import('/static/modules/project_create.js');
                const child = (name, extra) => ({name, path: `${long}/${name}`, ...extra});
                openNewProjectDialog({apiClient: {fsDirs: async (path) => {
                    if (path === '/workspace/slow') await new Promise((release) => { window.releaseListing = release; });
                    return {path: path || long, parent: '/workspace', dirs: [child('Unbroken_folder_name_'.repeat(6)),
                        child('Field notes', {is_git: true}), child('Second folder')]};
                }}});
            }""", long)
            page.locator('[name="np-source"][value="attach"]').check()
            at = page.locator("[data-np-path] strong")
            expect(at).to_have_text(long)
            rows = page.locator(".new-project-dir-row")
            expect(rows).to_have_count(4)  # .. (up) and the three folders
            heights = rows.evaluate_all("els => els.map((el) => el.getBoundingClientRect().height)")
            assert min(heights) >= 43.5, heights
            select = page.get_by_role("button", name="Select this folder", exact=True)
            path_box, select_box = at.bounding_box(), select.bounding_box()
            assert select_box["height"] >= 43.5, select_box
            assert select_box["y"] >= path_box["y"] + path_box["height"] - 0.5, (path_box, select_box)  # its own line
            grant = page.locator("[data-np-initgit]")
            grant.check()
            select.tap()
            target = page.locator("[data-np-selected]")
            expect(target).to_contain_text(long)
            expect(grant).not_to_be_checked()  # the staged folder needs its own consent
            # The Git choice's help comes into the body's clear part, past the real fade (not a fixed margin), when the
            # keyboard arrives on the box, before anything is decided; a press moves nothing; ticking keeps it in view.
            _resize(page, 390, 640)  # a window short enough that the body scrolls
            expect(page.get_by_role("checkbox", name=re.compile("subfolders", re.I))).to_have_count(1)
            body_scroll = "document.querySelector('.new-project-dialog .ui-modal-body').scrollTop"
            page.evaluate(f"{body_scroll} = 0")
            page.evaluate(FRAMES)
            rows.last.focus()
            page.evaluate(_PARK_GIT_BOX)  # the box sits just clear, its help still below the fade
            page.evaluate(FRAMES)
            unseen = page.evaluate(_GIT_FIELD_GEOMETRY)
            assert unseen["help"][1] > unseen["bottom"] + 1, unseen  # the help starts out of view
            tab = "Alt+Tab" if engine == "webkit" else "Tab"
            page.keyboard.press(tab)
            expect(grant).to_be_focused()
            page.evaluate(FRAMES)
            arrived = page.evaluate(_GIT_FIELD_GEOMETRY)
            # The help comes fully clear of the fade on arrival, before the choice is made.
            assert arrived["top"] - 1 <= arrived["box"][0] and arrived["help"][1] <= arrived["bottom"] + 1, arrived
            expect(grant).not_to_be_checked()  # reading it decided nothing
            expect(target).to_contain_text(long)
            page.evaluate(_PARK_GIT_BOX)
            page.evaluate(FRAMES)
            before = page.evaluate(_GIT_FIELD_GEOMETRY)
            assert before["box"][0] >= before["top"] - 1 and before["box"][1] <= before["bottom"] + 1, before
            assert before["help"][1] > before["bottom"] + 1, before  # the description is still under the fade
            assert before["help"][1] - before["box"][0] <= before["bottom"] - before["top"], before  # and would fit
            page.keyboard.press("Space")
            page.evaluate(FRAMES)
            expect(grant).to_be_checked()
            expect(grant).to_be_focused()  # ticking the box takes no focus from it
            after = page.evaluate(_GIT_FIELD_GEOMETRY)
            assert after["top"] - 1 <= after["box"][0] and after["help"][1] <= after["bottom"] + 1, after
            expect(page.locator("#new-project-init-git-help")).to_be_visible()
            # A real press focuses the box without `:focus-visible`, so it reveals and moves nothing; release on the
            # box itself still toggles it, like any native checkbox.
            rows.last.focus()
            page.evaluate(_PARK_GIT_BOX)
            page.evaluate(FRAMES)
            parked, box = page.evaluate(body_scroll), grant.bounding_box()
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
            page.mouse.down()
            page.evaluate(FRAMES)
            assert page.evaluate(body_scroll) == parked  # the press alone moved nothing
            assert grant.bounding_box() == box
            page.mouse.up()
            expect(grant).not_to_be_checked()  # release on the box toggled the real control
            grant.check()  # restore the consent the rest of this test still needs
            sideways = """() => ['.ui-modal-body', '.new-project-browser-address', '[data-np-path]',
                '[data-np-dirs]'].filter((part) => {
                const el = document.querySelector('.new-project-dialog ' + part);
                return el.scrollWidth > el.clientWidth + 1;
            })"""
            assert page.evaluate(sideways) == []

            _resize(page, 320, 700)  # the narrowest phone, with longer words for the field, its button and the wait
            long_wait = "Abriendo la carpeta elegida en el servidor de Ouroboros, un momento, por favor…"
            page.evaluate("""async (words) => {
                const i18n = await import('/static/modules/i18n.js');
                i18n.setMissTransport(() => {});
                i18n.applyPayload({language: 'es', entries: {'Opening folder…': {text: words},
                    'Folder path': {text: 'Ruta de la carpeta en el servidor'},
                    'Open folder': {text: 'Abrir esta carpeta'}}});
                i18n.translateNow(document.querySelector('[role="dialog"][aria-modal="true"]'));
            }""", long_wait)
            label = page.locator(".new-project-browser-caption label")
            expect(label).to_have_text("Ruta de la carpeta en el servidor")
            expect(page.get_by_role("button", name="Abrir esta carpeta")).to_be_visible()
            assert page.evaluate(sideways) == []
            address = page.locator("[data-np-address]")
            address.fill("/workspace/slow")
            assert address.bounding_box()["width"] >= 191.5  # 12rem, whatever the button says
            listing = page.locator("[data-np-listing]")
            held = [page.locator(".new-project-dialog"), listing, target, grant]
            before = [part.bounding_box() for part in held]
            address.press("Enter")
            pending = page.locator("[data-np-pending]")
            expect(pending).to_have_text(long_wait)
            assert [part.bounding_box() for part in held] == before  # the long wait widens no dialog and moves nothing
            label_box, waiting_box = label.bounding_box(), pending.bounding_box()
            assert waiting_box["width"] >= 127.5, waiting_box  # 8rem, beside the caption or on its own line under it
            assert (waiting_box["x"] >= label_box["x"] + label_box["width"] - 0.5
                    or waiting_box["y"] >= label_box["y"] + label_box["height"] - 0.5), (label_box, waiting_box)
            expect(grant).to_be_checked()  # the path and the choice stay readable and usable while it waits
            expect(target).to_contain_text(long)
            assert _hit_target(page, "[data-np-create]")["hit"]
            _capture(page, f"project-{engine}-phone-waiting")
            page.evaluate("window.releaseListing()")
            expect(at).to_have_text("/workspace/slow")
            expect(pending).to_have_text("")
            expect(grant).to_be_checked()

            page.evaluate("document.activeElement.blur()")  # a short window, not a soft keyboard over a field
            _resize(page, 640, 360)  # it keeps two full rows and the footer's actions in view
            assert page.locator("[data-np-dirs]").bounding_box()["height"] >= 87.5
            for selector in ["[data-np-create]", ".new-project-dialog .ui-modal-actions [data-np-cancel]"]:
                result = _hit_target(page, selector)
                assert result["visible"] and result["hit"], (selector, result)

            page.evaluate("document.documentElement.dir = 'rtl'")
            paths = page.locator("[data-np-path] strong bdi, [data-np-selected] bdi")
            assert paths.evaluate_all("els => els.map((el) => getComputedStyle(el).direction)") == ["ltr", "ltr"]
            assert page.evaluate(sideways) == []
            if engine == "chromium":  # WebKit's Tab passes buttons by
                address.focus()
                for _ in range(3):  # Open folder, Select this folder, the first row
                    page.keyboard.press("Tab")
                assert rows.first.evaluate("""(el) => {
                    const style = getComputedStyle(el);
                    return [document.activeElement === el, el.matches(':focus-visible'), style.outlineStyle, style.outlineOffset];
                }""") == [True, True, "solid", "-2px"]
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_project_picker_keeps_exact_names_and_the_choice_at_the_confirmation(direct_server_with_data, engine):  # noqa: F811
    """A folder's consecutive spaces render as the server spells them — in a name, the opened path and the staged
    choice — and the staged choice reads at the confirmation, in the actions beside what confirms it, while the
    browser above scrolls: one line, never a second copy."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    staged = "/mapped/Field  notes"  # two spaces, as a server can spell a folder
    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            page = browser.new_page(viewport={"width": 320, "height": 640})  # the narrowest window: the path wraps
            page.goto(direct_server_with_data["url"], wait_until="domcontentloaded")
            page.wait_for_selector("#nav-projects-add", state="attached")
            page.evaluate("""async ([staged]) => {
                const { openNewProjectDialog } = await import('/static/modules/project_create.js');
                openNewProjectDialog({apiClient: {fsDirs: async (path) => path === '/mapped'
                    ? {path: '/mapped', parent: '', dirs: []}
                    : {path: staged, parent: '/mapped',
                        dirs: [{name: 'Two  spaces  inside', path: `${staged}/Two  spaces  inside`, is_git: true}]}}});
            }""", [staged])
            page.locator('[name="np-source"][value="attach"]').check()
            target = page.locator(".new-project-dialog .ui-modal-actions [data-np-selected]")
            expect(target).to_be_visible()
            expect(target.locator("bdi")).to_have_count(0)  # opening a folder stages nothing
            at = page.locator("[data-np-path] strong")
            # The opened path and a folder's name render the server's spelling exactly: consecutive spaces stay drawn.
            assert "Field  notes" in at.evaluate("el => el.innerText")
            assert "Two  spaces  inside" in page.locator(
                "[data-np-dirs] .new-project-dir-row:not(.new-project-dir-up)").first.evaluate("el => el.innerText")
            page.get_by_role("button", name="Select this folder", exact=True).click()
            expect(page.locator("[data-np-selected]")).to_have_count(1)  # one line, never a second copy
            assert staged in target.evaluate("el => el.innerText")  # rendered, double spaces and all
            assert target.locator("bdi").evaluate("el => el.textContent") == staged
            expect(page.locator("[data-np-trust]")).to_be_visible()
            # Nothing grows sideways for the exact spelling; the confirmation stays reachable in the short window.
            assert page.locator(".new-project-dialog .ui-modal-body").evaluate(
                "el => el.scrollWidth - el.clientWidth") <= 1
            page.locator(".new-project-dialog .ui-modal-body").evaluate("el => { el.scrollTop = 0; }")
            expect(target).to_be_in_viewport()  # the choice reads while the browser above scrolls
            assert _hit_target(page, "[data-np-create]")["hit"]
            # A folder opened afterwards is not the choice: the path bar and the confirmation name different folders.
            address = page.get_by_role("textbox", name="Folder path")
            address.fill("/mapped")
            address.press("Enter")
            expect(at).to_have_text("/mapped")
            expect(page.get_by_role("button", name="Select this folder", exact=True)).to_be_visible()
            assert staged in target.evaluate("el => el.innerText")
            # The opened folder that is also the staged one is the one place that says so.
            address.fill(staged)
            address.press("Enter")
            expect(page.get_by_role("button", name="Selected ✓", exact=True)).to_be_visible()
            # Right-to-left words leave the exact spelling reading left to right.
            page.evaluate("() => { window.dirBefore = document.documentElement.dir; document.documentElement.dir = 'rtl'; }")
            assert target.locator("bdi").evaluate("el => getComputedStyle(el).direction") == "ltr"
            assert page.locator(".new-project-dialog .ui-modal-body").evaluate(
                "el => el.scrollWidth - el.clientWidth") <= 1
            _capture(page, f"project-{engine}-exact-spaces-confirmation")
            page.evaluate("document.documentElement.dir = window.dirBefore")
        finally:
            browser.close()


_PANES = """() => {
    const shown = (el) => Boolean(el && el.getClientRects().length && getComputedStyle(el).visibility !== 'hidden');
    // One column: the folder's list and its filter scroll in the list's pane, and a file shown alone takes the
    // shell's round Back to that folder (docs/DESIGN.md "Page header").
    const list = document.querySelector('#files-list'), active = document.activeElement;
    const back = document.querySelector('#page-files [data-shell-back]');
    return {view: document.querySelector('.files-layout').dataset.filesView,
        list: shown(document.querySelector('.files-sidebar')), file: shown(document.querySelector('.files-preview')),
        back: shown(back), listHeight: document.querySelector('.files-sidebar').getBoundingClientRect().height,
        status: shown(document.querySelector('#files-preview-status')) ? document.querySelector('#files-preview-status').textContent : '',
        statusAboveList: Boolean(document.querySelector('#files-preview-status').compareDocumentPosition(list)
            & Node.DOCUMENT_POSITION_FOLLOWING) && list.parentElement.contains(document.querySelector('#files-preview-status')),
        unsaved: [...document.querySelectorAll('.files-entry')].filter((row) => shown(row.querySelector('.files-entry-unsaved')))
            .map((row) => row.querySelector('.files-entry-name, .files-entry-untitled').textContent),
        focus: active === document.body ? 'body' : (active === back ? 'back'
            : active.closest('.files-entry')?.querySelector('.files-entry-name, .files-entry-untitled')?.textContent
            || active.getAttribute('aria-label') || active.id || active.className),
        focusShown: shown(active), sideways: document.scrollingElement.scrollWidth > innerWidth + 1,
        layers: window.__ouroLayers.ids()};
}"""


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_narrow_files_page_shows_the_list_first_and_back_keeps_the_draft(direct_server_with_data, engine):  # noqa: F811
    """#7 on a phone: the list owns the page, a chosen file replaces it with the round Back to its folder, Back keeps an
    unsaved draft that the file's row (or a new file's row) reopens, leaving it still asks, and the desk keeps both."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            page = browser.new_page(viewport={"width": 390, "height": 844}, has_touch=True)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            fixture = _files_gateway(page)
            page.goto(direct_server_with_data["url"] + "/#files", wait_until="domcontentloaded")
            row = page.locator(".files-entry").filter(has_text="sample.txt")
            row.wait_for()
            panes = page.evaluate(_PANES)
            assert (panes["view"], panes["list"], panes["file"]) == ("list", True, False), panes
            assert panes["listHeight"] > 844 * 0.6 and not panes["sideways"], panes
            _capture(page, f"files-{engine}-390-list")

            row.click()
            editor = page.get_by_role("textbox", name="File contents", exact=True)
            expect(editor).to_be_visible()
            panes = page.evaluate(_PANES)
            assert (panes["view"], panes["list"], panes["file"], panes["back"], panes["focus"], panes["layers"]) == (
                "file", False, True, True, "back", ["place", "files-file"]), panes
            editor.fill("Draft typed on a phone")
            editor.evaluate("el => { window.filesEditor = el; }")
            expect(page.locator("#files-save")).to_be_enabled()

            # Back keeps the draft, says so on the file's row and returns focus there; nothing is asked or written.
            page.get_by_role("button", name="Back to Files", exact=True).click()
            panes = page.evaluate(_PANES)
            assert (panes["view"], panes["list"], panes["file"], panes["focus"], panes["unsaved"], panes["layers"]) == (
                "list", True, False, "sample.txt", ["sample.txt"], ["place"]), panes
            expect(page.locator(".confirm-dialog")).to_have_count(0)
            assert fixture["writes"] == []
            row.click()
            expect(editor).to_be_visible()
            _same_draft(page, "Draft typed on a phone")
            assert page.evaluate(_PANES)["focus"] == "back"
            page.get_by_role("button", name="Back to Files", exact=True).click()

            # Leaving the draft for another file still asks; Stay keeps the list, the draft and its mark.
            page.locator(".files-entry").filter(has_text="other.txt").click()
            page.get_by_role("button", name="Stay", exact=True).click()
            panes = page.evaluate(_PANES)
            assert (panes["view"], panes["unsaved"], panes["focusShown"]) == ("list", ["sample.txt"], True), panes
            _same_draft(page, "Draft typed on a phone")
            _capture(page, f"files-{engine}-390-back-unsaved")

            # A read that fails is said over the list it came from; the draft survives it.
            page.locator(".files-entry").filter(has_text="unreadable.txt").click()
            page.get_by_role("button", name="Discard", exact=True).click()
            expect(page.locator("#files-preview-status")).to_contain_text("File is unavailable")
            panes = page.evaluate(_PANES)
            assert panes["view"] == "list" and panes["statusAboveList"] and "File is unavailable" in panes["status"], panes
            _same_draft(page, "Draft typed on a phone")

            # A new file's draft has no folder row yet: Back gives it one, at the top, which reopens it.
            page.locator("#files-new-file").click()
            page.get_by_role("button", name="Discard", exact=True).click()
            name = page.get_by_role("textbox", name="File name", exact=True)
            expect(name).to_be_focused()
            name.fill("phone-notes.md")
            editor.fill("A new draft")
            editor.evaluate("el => { window.filesEditor = el; }")
            page.get_by_role("button", name="Back to Files", exact=True).click()
            panes = page.evaluate(_PANES)
            assert (panes["view"], panes["focus"], panes["unsaved"]) == ("list", "phone-notes.md", ["phone-notes.md"]), panes
            expect(page.locator(".files-entry").first).to_contain_text("phone-notes.md")
            page.locator(".files-entry.is-draft").click()
            assert name.input_value() == "phone-notes.md"
            _same_draft(page, "A new draft")

            # The desk shows both again, the draft rows and Back gone, and focus in sight stays put; the phone width
            # returns to the same file. Focus on Back when both panes come back lands on a shown control.
            editor.focus()
            _resize(page, 1280, 800)
            panes = page.evaluate(_PANES)
            assert (panes["list"], panes["file"], panes["back"], panes["unsaved"], panes["focusShown"], panes["layers"]) == (
                True, True, False, [], True, ["place"]), panes
            assert page.evaluate("document.activeElement === window.filesEditor")
            _resize(page, 390, 844)
            panes = page.evaluate(_PANES)
            assert (panes["view"], panes["list"], panes["file"], panes["back"]) == ("file", False, True, True), panes
            assert page.evaluate("document.activeElement === window.filesEditor")
            _same_draft(page, "A new draft")
            page.get_by_role("button", name="Back to Files", exact=True).focus()
            _resize(page, 1280, 800)
            panes = page.evaluate(_PANES)
            assert panes["focusShown"] and panes["focus"] != "body", panes
            _resize(page, 390, 844)
            panes = page.evaluate(_PANES)
            assert (panes["view"], panes["focus"], panes["focusShown"]) == ("file", "back", True), panes

            # Without a draft, an image opens straight away and Back returns to its row.
            page.get_by_role("button", name="Back to Files", exact=True).click()
            page.locator(".files-entry").filter(has_text="picture.png").click()
            page.get_by_role("button", name="Discard", exact=True).click()
            expect(page.locator(".files-preview-image")).to_be_visible()
            assert page.evaluate(_PANES)["focus"] == "back"
            _capture(page, f"files-{engine}-390-image")
            # Another page put in front drops the file's layer with the page's watch; Files shown again re-reads its
            # panes and the file alone is a layer once more.
            close_place(page)
            open_nav(page, "widgets")
            assert page.evaluate("window.__ouroLayers.ids()") == ["place"]
            open_nav(page, "files")
            page.wait_for_function("window.__ouroLayers.ids().includes('files-file')")
            panes = page.evaluate(_PANES)
            assert (panes["view"], panes["list"], panes["file"], panes["back"]) == ("file", False, True, True), panes
            page.get_by_role("button", name="Back to Files", exact=True).click()
            panes = page.evaluate(_PANES)
            assert (panes["view"], panes["focus"], panes["unsaved"], panes["sideways"]) == (
                "list", "picture.png", [], False), panes
            assert not errors, errors
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_files_draft_kept_across_pages_says_when_its_file_changed_meanwhile(direct_server_with_data, engine):  # noqa: F811
    """Another page keeps the unsaved draft (owner 2026-11-03); its return reads the file again and says when it changed
    meanwhile. Unchanged, the return says nothing. Save looks at the file itself, and replaces that change only when told."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import expect, sync_playwright

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            fixture = _files_gateway(page)
            page.goto(direct_server_with_data["url"] + "/#files", wait_until="domcontentloaded")
            page.locator(".files-entry").filter(has_text="sample.txt").click()
            editor = page.get_by_role("textbox", name="File contents", exact=True)
            expect(editor).to_have_value("Original file contents\nSecond line\n")
            # Nothing typed yet: back from another program that saved the file, the page shows what stands in it now.
            fixture["content"]["sample.txt"] = "Corrected in another program\n"
            page.evaluate("window.dispatchEvent(new Event('focus'))")
            expect(editor).to_have_value("Corrected in another program\n")
            editor.fill("Draft kept across pages")
            status = page.locator("#files-preview-status")

            def away_and_back():
                page.evaluate("document.querySelector('[data-nav-page=\"widgets\"]').click()")
                page.wait_for_function("document.querySelector('#page-widgets').classList.contains('active')")
                page.evaluate("document.querySelector('[data-nav-page=\"files\"]').click()")
                page.wait_for_function("document.querySelector('#page-files').classList.contains('active')")

            away_and_back()
            page.wait_for_timeout(500)  # the return's read of the file has answered
            expect(status).not_to_contain_text("changed elsewhere")
            expect(editor).to_have_value("Draft kept across pages")
            fixture["content"]["sample.txt"] = "Saved meanwhile by another client\n"
            away_and_back()
            expect(status).to_have_text("sample.txt was changed elsewhere; your draft does not have those changes.")
            expect(editor).to_have_value("Draft kept across pages")
            _capture(page, f"files-{engine}-changed-elsewhere")
            save = page.locator("#files-save")
            save.click()
            expect(page.locator(".confirm-dialog")).to_contain_text(
                "sample.txt was changed after it was read here. Your text will take the place of those changes.")
            _capture(page, f"files-{engine}-replace-question")
            page.keyboard.press("Space")  # whoever types on after Cmd+S presses Cancel, never Replace
            expect(status).to_have_text("Not saved: sample.txt was changed elsewhere.")
            expect(editor).to_have_value("Draft kept across pages")
            assert fixture["writes"] == [], "asked, nothing written"
            save.click()
            page.get_by_role("button", name="Replace", exact=True).click()
            expect(status).to_have_text("Saved.")
            assert fixture["writes"] == [{"path": "sample.txt", "content": "Draft kept across pages"}]
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_file_read_landing_after_the_sheet_was_closed_costs_no_back_outside_files(direct_server_with_data, engine):  # noqa: F811
    """A slow read on a phone: the chosen file arrives as the sheet folds away, or later, under the opened drawer. It puts no
    step into the stack and takes no focus; Files opened again shows it, with a Back of its own to the list."""
    pytest.importorskip("playwright.sync_api")
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = _browser(pw, engine)
        try:
            for when in ("on the way out", "under the drawer"):
                page = browser.new_page(viewport={"width": 390, "height": 844}, has_touch=True)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                fixture = _files_gateway(page)
                page.goto(direct_server_with_data["url"] + "/#files", wait_until="domcontentloaded")
                row = page.locator(".files-entry").filter(has_text="other.txt")
                row.wait_for()
                rest(page)
                fixture["hold_navigation"] = True
                row.click()
                for _ in range(100):
                    if fixture["pending_navigation"]:
                        break
                    page.wait_for_timeout(50)
                assert len(fixture["pending_navigation"]) == 1, fixture["pending_navigation"]
                pending, payload = fixture["pending_navigation"].pop()
                fixture["hold_navigation"] = False
                if when == "on the way out":  # held still there, as long as the answer takes
                    assert page.evaluate(HOLD_CLOSING)
                    pending.fulfill(json=payload)
                    page.wait_for_function("document.querySelector('.files-layout').dataset.filesView === 'file'")
                    assert page.evaluate("[window.__ouroLayers.ids(), Boolean(document.activeElement?.closest('.files-layout, .files-preview'))]") == [[], False]
                    page.evaluate(LET_CLOSE)
                    rest(page)
                else:
                    close_place(page)
                    page.locator("[data-mobile-nav-toggle]:visible").first.click()
                    page.wait_for_function("window.__ouroLayers.top() === 'drawer'")
                    pending.fulfill(json=payload)
                    page.wait_for_function("document.querySelector('.files-layout').dataset.filesView === 'file'")
                    assert page.evaluate("window.__ouroLayers.ids()") == ["drawer"]
                    page.keyboard.press("Escape")
                    page.wait_for_function("!window.__ouroLayers.size()")
                    rest(page)
                assert page.evaluate("window.__ouroLayers.ids()") == [], when

                open_nav(page, "files")
                panes = page.evaluate(_PANES)
                assert (panes["layers"], panes["view"], panes["file"], panes["back"]) == (["place", "files-file"], "file", True, True), (when, panes)
                page.keyboard.press("Escape")
                page.wait_for_function("document.querySelector('.files-layout').dataset.filesView === 'list'")
                panes = page.evaluate(_PANES)
                assert (panes["layers"], panes["list"], panes["file"], panes["focus"]) == (["place"], True, False, "other.txt"), (when, panes)
                assert not errors, errors
                page.close()
        finally:
            browser.close()


# --- The Project menu's Working folder… and the New Project dialog's No folder ---------------------------------------
# Over the candidate server: the real menu, route and registry, in Chromium on a desktop window and WebKit on a
# phone-wide touch screen. Projects come from the real API and New Project dialog; Save tests hold transport or inject
# one refusal, then read the real registry. A folder is removed from disk. One picture needs
# queued work no cheap live fixture produces (work moved into the room that has not restarted since): there the server
# answers the page's read of the folder and only its ``work`` facts are replaced at the route
# (``tests/test_project_folder.py`` proves those facts from a real queue publication and real bindings).

MENU = "body > .project-row-menu:not([data-leaving])"
DIALOG = ".project-folder-dialog"
LONG_NAME = "Core defaults: weekly review of settings, models and limits after every update"[:80]  # the longest a name gets


@pytest.fixture(params=[("chromium", 1280, 900, "dark", False), ("webkit", 390, 844, "light", True)],
                ids=["chromium-1280-dark", "webkit-390-light-touch"])
def room(request, direct_server_with_data, tmp_path):  # noqa: F811
    engine, width, height, theme, touch = request.param
    sync_api = pytest.importorskip("playwright.sync_api")
    server = direct_server_with_data
    frames = producer_evidence_dir(tmp_path / "frames", f"project-folder-{request.node.name}")
    with sync_api.sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:  # each handle this fixture opened is closed by its own finally: a failed write or close skips no other
            context = browser.new_context(viewport={"width": width, "height": height}, has_touch=touch,
                                          color_scheme=theme)
            try:
                page = context.new_page()
                page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
                console, failed = record_console_errors(page), record_failed_loads(page)
                ui = SimpleNamespace(page=page, url=server["url"], data=server["data_dir"], touch=touch, frames=frames,
                                     home=pathlib.Path(server["env"]["HOME"]), expect=sync_api.expect, console=console,
                                     failed=failed, tag=f"{engine}-{width}-{theme}",
                                     facts={"engine": engine, "browser": browser.version, "viewport": [width, height],
                                            "theme": theme, "candidate": server["candidate_identity"]})
                try:
                    yield ui
                finally:
                    (frames / "facts.json").write_text(json.dumps(ui.facts, indent=2, default=str), encoding="utf-8")
            finally:
                context.close()
        finally:
            browser.close()


def _created(ui, **body) -> dict:
    answer = ui.page.request.post(f"{ui.url}/api/projects", data=body)
    assert answer.ok, answer.text()
    return answer.json()["project"]


def _open(ui) -> None:
    ui.page.goto(ui.url, wait_until="domcontentloaded")
    ui.page.wait_for_selector('#chat-messages[data-history-hydrated="true"]', state="attached")
    if ui.touch:
        ui.page.locator("#page-chat [data-mobile-nav-toggle]").click()
        ui.page.locator("#primary-sidebar.open").wait_for()
    ui.page.locator(".nav-project-item").first.wait_for()


def _row(ui, project_id):
    return ui.page.locator(f'.nav-project-item[data-nav-project-id="{project_id}"]')


def _working_folder(ui, project_id):
    """Open the row's menu as its device does (its ⋯ under a mouse, a long press on touch) and press Working folder…."""
    row = _row(ui, project_id)
    row.scroll_into_view_if_needed()
    if ui.touch:
        target = row.locator(".nav-project-row")
        box = target.bounding_box()
        finger = {"pointerType": "touch", "isPrimary": True, "pointerId": 41,
                  "clientX": box["x"] + box["width"] / 2, "clientY": box["y"] + box["height"] / 2}
        target.dispatch_event("pointerdown", finger)
        ui.page.locator(MENU).wait_for()  # the long press, held still
        target.dispatch_event("pointerup", finger)  # the next press acts at once (gesture_tail.js)
    else:
        row.hover()
        row.locator(".nav-project-kebab").click()
    menu = ui.page.locator(MENU)
    ui.expect(menu).to_be_visible()
    menu.evaluate("m => Promise.all(m.getAnimations().map((a) => a.finished.catch(() => null)))")
    items = menu.locator('[role="menuitem"]').all_inner_texts()
    assert items[-3:] == ["Rename…", "Working folder…", "Delete project…"], items
    _shot(ui, f"menu-{project_id}")
    menu.locator('[data-prm="folder"]').click()
    dialog = ui.page.locator(DIALOG)
    ui.expect(dialog).to_be_visible()
    ui.expect(dialog.locator("[data-pf-state]")).not_to_have_text("Reading the folder…")
    ui.expect(ui.page.locator(".project-row-menu")).to_have_count(0)  # the closed menu's picture has faded
    assert dialog.evaluate("el => el.contains(document.activeElement)")  # the keyboard is inside the dialog
    return dialog


def _shot(ui, name) -> None:
    index = len(ui.facts.setdefault("frames", []))
    path = ui.frames / f"{index:02d}-{ui.tag}-{name}.png"
    ui.page.screenshot(path=str(path))
    ui.facts["frames"].append(path.name)


def _geometry(ui, dialog) -> dict:
    """What eyes miss: the dialog inside the window, no sideways scroll anywhere in it, every control reachable."""
    facts = dialog.evaluate("""(el) => {
        const box = el.getBoundingClientRect();
        const body = el.querySelector('.ui-modal-body');
        const wide = [...el.querySelectorAll('*')].filter((node) => node.scrollWidth > node.clientWidth + 1
            && getComputedStyle(node).overflowX !== 'visible').map((node) => node.className || node.tagName);
        const buttons = [...el.querySelectorAll('.ui-modal-actions button:not([hidden])')].map((button) => {
            const b = button.getBoundingClientRect();
            const hit = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
            return {text: button.textContent.trim(), height: b.height, inside: b.left >= box.left - 0.5 && b.right <= box.right + 0.5,
                    hit: button === hit || button.contains(hit)};
        });
        return {left: box.left, right: box.right, top: box.top, bottom: box.bottom, vw: innerWidth, vh: innerHeight,
                page: document.documentElement.scrollWidth - innerWidth, bodyScroll: body.scrollWidth - body.clientWidth, wide, buttons};
    }""")
    assert facts["left"] >= -0.5 and facts["right"] <= facts["vw"] + 0.5, facts
    assert facts["top"] >= -0.5 and facts["bottom"] <= facts["vh"] + 0.5, facts
    assert facts["page"] <= 1 and facts["bodyScroll"] <= 1 and not facts["wide"], facts
    assert all(button["inside"] and button["hit"] for button in facts["buttons"]), facts
    return facts


def _folder_row(ui, project_id) -> dict:
    return registry.get_project(ui.data, project_id) or {}


def _own_refusals(ui, statuses=(409,)) -> list[str]:
    """Console errors left once the refusals this test asked for are set aside (a stale change answers 409)."""
    asked = [(path, status) for path, status in ui.failed if path.endswith("/folder") and status in statuses]
    left = unexpected_console_errors(ui.console, [entry for entry in ui.failed if entry not in asked])
    for path, status in asked:
        line = f"Failed to load resource: the server responded with a status of {status} "
        match = next((text for text in left if text.startswith(line)), None)
        if match is not None:
            left.remove(match)
    return left


def test_a_missing_folder_is_shown_removed_and_replaced_through_the_project_menu(room, tmp_path):
    ui = room
    gone = tmp_path / "owner-folders" / "weekly-review-working-copy-of-the-october-helper"
    gone.mkdir(parents=True)
    project = _created(ui, name=LONG_NAME, path=str(gone))
    gone = pathlib.Path(project["working_dir"])
    shutil.rmtree(gone)  # the folder disappears behind the registry's back
    replacement = ui.home / "Work" / "defaults-review"
    replacement.mkdir(parents=True)
    (replacement / "notes.md").write_text("the owner's own file", encoding="utf-8")
    _open(ui)

    # --- missing: shown with what one look found; nothing is chosen for the owner ---
    dialog = _working_folder(ui, project["id"])
    ui.expect(dialog.locator("[data-pf-name]")).to_have_text(LONG_NAME)
    ui.expect(dialog.locator("[data-pf-path]")).to_have_text(str(gone))
    state = dialog.locator("[data-pf-state]")
    ui.expect(state).to_have_text(re.compile(r"no longer on the Ouroboros server"))
    assert state.get_attribute("data-tone") == "danger"
    ui.expect(dialog.locator("[data-pf-reason] pre")).to_contain_text("not a directory")
    assert dialog.locator('input[name="pf-action"]').evaluate_all("els => els.map((el) => [el.value, el.checked])") == [
        ["clear", False], ["choose", False]]
    save = dialog.locator("[data-pf-save]")
    ui.expect(save).to_be_disabled()
    ui.expect(dialog.locator("[data-pf-cancel]")).to_have_text("Cancel")
    ui.facts["missing"] = _geometry(ui, dialog)
    _shot(ui, "missing")

    # --- No folder: says what stays, saves the recorded choice, creates nothing at the lost address ---
    dialog.locator('input[name="pf-action"][value="clear"]').check()
    ui.expect(dialog.locator("[data-pf-help]")).to_contain_text("own temporary area")
    ui.expect(dialog.locator("[data-pf-effects]")).to_contain_text("Only the link to this folder is removed.")
    ui.expect(dialog.locator("[data-pf-browser]")).to_be_hidden()
    ui.expect(save).to_be_enabled()
    ui.expect(save).to_have_text("Remove folder")
    _geometry(ui, dialog)
    _shot(ui, "clear-chosen")
    with ui.page.expect_response(lambda r: urlsplit(r.url).path.endswith(f"/api/projects/{project['id']}/folder")
                                 and r.request.method == "POST") as posted:
        save.click()
    assert posted.value.status == 200 and posted.value.json()["receipt"]["actor"] == "owner"
    ui.expect(ui.page.locator(DIALOG)).to_have_count(0)
    row = _folder_row(ui, project["id"])
    assert row["working_dir"] == "" and row["no_folder"]["by"] == "owner" and not gone.exists()

    # --- the recorded No folder: one offered change, so the browser shows without a choice ---
    dialog = _working_folder(ui, project["id"])
    ui.expect(dialog.locator("[data-pf-state]")).to_have_text("No folder. Tasks in this project work in their own temporary area.")
    assert re.fullmatch(r"Chosen by you on \d{1,2} [A-Z][a-z]{2} \d{4}\.", dialog.locator("[data-pf-chosen]").inner_text())
    assert dialog.locator('input[name="pf-action"]').evaluate_all("els => els.map((el) => [el.value, el.checked])") == [
        ["choose", True]]
    ui.expect(dialog.locator("[data-pf-path]")).to_be_hidden()
    browser = dialog.locator("[data-pf-browser]")
    ui.expect(browser.locator("[data-np-path] strong")).to_have_text(str(ui.home.resolve()))
    ui.expect(dialog.locator("[data-pf-save]")).to_be_disabled()
    _shot(ui, "none-browser")

    # Another window changes the choice meanwhile: this dialog's save is refused and shows the folder as it is now.
    stale = ui.page.request.get(f"{ui.url}/api/projects/{project['id']}/folder").json()["folder"]["expected"]
    elsewhere = ui.home / "Work" / "elsewhere"
    elsewhere.mkdir()
    answer = ui.page.request.post(f"{ui.url}/api/projects/{project['id']}/folder",
                                  data={"action": "choose", "expected": stale, "path": str(elsewhere)})
    assert answer.ok, answer.text()
    browser.get_by_role("button", name="Work", exact=True).click()
    browser.get_by_role("button", name="defaults-review", exact=True).click()
    browser.get_by_role("button", name="Select this folder").click()
    ui.expect(dialog.locator(".ui-modal-actions [data-np-selected] bdi")).to_have_text(str(replacement.resolve()))
    ui.expect(dialog.locator("[data-pf-trust]")).to_be_visible()
    dialog.locator("[data-pf-save]").click()
    ui.expect(dialog.locator("[data-pf-error]")).to_contain_text("The folder changed meanwhile. This is how it is now.")
    ui.expect(dialog.locator("[data-pf-state]")).to_have_text("This folder is in place. New tasks in this project start there.")
    ui.expect(dialog.locator("[data-pf-path]")).to_have_text(str(elsewhere.resolve()))
    ui.expect(dialog.locator("[data-pf-save]")).to_be_hidden()
    ui.expect(dialog.locator("[data-pf-cancel]")).to_have_text("Close")
    assert _folder_row(ui, project["id"])["working_dir"] == str(elsewhere.resolve())
    _geometry(ui, dialog)
    _shot(ui, "changed-meanwhile-in-place")
    ui.page.keyboard.press("Escape")
    ui.expect(ui.page.locator(DIALOG)).to_have_count(0)

    # --- the folder goes missing again; this time the owner replaces it with an existing folder ---
    shutil.rmtree(elsewhere)
    dialog = _working_folder(ui, project["id"])
    dialog.locator('input[name="pf-action"][value="choose"]').check()
    browser = dialog.locator("[data-pf-browser]")
    ui.expect(dialog.locator("[data-pf-save]")).to_be_disabled()  # no folder is selected yet
    browser.get_by_role("button", name="Work", exact=True).click()
    browser.get_by_role("button", name="defaults-review", exact=True).click()
    browser.get_by_role("button", name="Select this folder").click()
    ui.expect(dialog.locator("[data-pf-save]")).to_be_enabled()
    ui.expect(dialog.locator("[data-pf-save]")).to_have_text("Use this folder")
    ui.facts["choose"] = _geometry(ui, dialog)
    _shot(ui, "choose-selected")
    dialog.locator("[data-pf-save]").click()
    ui.expect(ui.page.locator(DIALOG)).to_have_count(0)
    row = _folder_row(ui, project["id"])
    assert row["working_dir"] == str(replacement.resolve()) and "no_folder" not in row and row["provenance"] == "attached"
    assert (replacement / "notes.md").read_text(encoding="utf-8") == "the owner's own file" and not (replacement / ".git").exists()
    events = [json.loads(line) for line in (ui.data / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(e["actor"], e["action"]) for e in events if e.get("type") == "project_folder_changed"] == [
        ("owner", "clear"), ("owner", "choose"), ("owner", "choose")]
    dialog = _working_folder(ui, project["id"])
    ui.expect(dialog.locator("[data-pf-path]")).to_have_text(str(replacement.resolve()))
    assert dialog.locator("[data-pf-state]").get_attribute("data-tone") == "ok"
    _shot(ui, "in-place")
    dialog.locator("[data-pf-cancel]").click()
    assert _own_refusals(ui) == []


@pytest.mark.parametrize(("dismiss", "applied"), [("close", True), ("escape", True), ("backdrop", False)])
def test_stalled_folder_save_can_close_and_reopen_with_a_fresh_read(room, dismiss, applied):
    """Hold only the POST response (or dispatch), never a timer: close remains live, a fresh GET tells the
    current registry choice, and the old POST's eventual success cannot close or repaint the new dialog."""
    ui = room
    project = _created(ui, name="A stalled folder save")
    _open(ui)
    held, reads, writes = [], [], []

    def intercept(route):
        if route.request.method != "POST":
            reads.append(route.request.url)
            route.continue_()
            return
        writes.append(route.request.post_data_json)
        response = route.fetch() if applied else None  # Real commit before the withheld reply, or still unsent.
        held.append((route, response))
        ui.page.evaluate("window.__folderWriteHeld = true")

    ui.page.route(f"**/api/projects/{project['id']}/folder", intercept)
    dialog = _working_folder(ui, project["id"])
    dialog.locator('input[value="clear"]').check()
    dialog.locator("[data-pf-save]").click()
    ui.page.wait_for_function("window.__folderWriteHeld === true")
    ui.expect(dialog.locator("[data-pf-save]")).to_be_disabled()
    ui.expect(dialog.locator("[data-pf-cancel]")).to_have_text("Close")
    ui.expect(dialog.locator("[data-pf-error]")).to_contain_text("closing does not cancel")
    ui.facts["stalled"] = _geometry(ui, dialog)
    _shot(ui, "save-stalled-close-available")
    if dismiss == "close":
        dialog.locator("[data-pf-cancel]").click()
    elif dismiss == "escape":
        ui.page.keyboard.press("Escape")
    else:
        ui.page.locator(".new-project-backdrop").click(position={"x": 2, "y": 2})
    ui.expect(ui.page.locator(DIALOG)).to_have_count(0)
    ui.expect(ui.page.locator(".toast-words")).to_contain_text("Save has not been confirmed")
    assert len(writes) == 1 and ("no_folder" in _folder_row(ui, project["id"])) is applied

    reopened = _working_folder(ui, project["id"])
    assert len(reads) == 2 and len(writes) == 1
    state = "No folder. Tasks in this project work in their own temporary area." if applied else (
        "No folder chosen yet. The first task started in this project would create one.")
    ui.expect(reopened.locator("[data-pf-state]")).to_have_text(state)
    _shot(ui, "fresh-read-before-late-reply")
    route, response = held.pop()
    with ui.page.expect_response(lambda r: r.request.method == "POST" and r.url.endswith(f"/projects/{project['id']}/folder")):
        route.fulfill(response=response if response is not None else route.fetch())
    ui.expect(reopened).to_be_visible()
    ui.expect(reopened.locator("[data-pf-state]")).to_have_text(state)
    ui.expect(reopened.locator("[data-pf-error]")).to_have_text("")
    reopened.locator("[data-pf-cancel]").click()
    final = _working_folder(ui, project["id"])
    ui.expect(final.locator("[data-pf-state]")).to_have_text(
        "No folder. Tasks in this project work in their own temporary area.")
    assert len(reads) == 3 and len(writes) == 1
    assert _folder_row(ui, project["id"])["no_folder"]["by"] == "owner"
    final.locator("[data-pf-cancel]").click()
    assert _own_refusals(ui) == []


def test_folder_save_refusal_keeps_the_choice_for_an_explicit_successful_retry(room):
    ui = room
    project = _created(ui, name="Folder save refusal")
    _open(ui)
    writes = []

    def refuse_once(route):
        if route.request.method == "POST":
            writes.append(route.request.post_data_json)
            if len(writes) == 1:
                route.fulfill(status=400, json={"error": "Folder change refused by this test", "reason_code": "invalid_folder"})
                return
        route.continue_()

    ui.page.route(f"**/api/projects/{project['id']}/folder", refuse_once)
    dialog = _working_folder(ui, project["id"])
    dialog.locator('input[value="clear"]').check()
    dialog.locator("[data-pf-save]").click()
    ui.expect(dialog.locator("[data-pf-error]")).to_contain_text("Folder change refused by this test")
    ui.expect(dialog.locator("[data-pf-save]")).to_be_enabled()
    assert "no_folder" not in _folder_row(ui, project["id"]) and len(writes) == 1
    _shot(ui, "save-refused")
    dialog.locator("[data-pf-save]").click()  # The owner chooses to retry; the client never did it automatically.
    ui.expect(ui.page.locator(DIALOG)).to_have_count(0)
    assert len(writes) == 2 and writes[0] == writes[1]
    assert _folder_row(ui, project["id"])["no_folder"]["by"] == "owner"
    assert _own_refusals(ui, (400,)) == []


def test_new_project_records_the_no_folder_it_shows_and_the_dialog_names_moved_work(room):
    ui = room
    legacy = _created(ui, name="Made by an older client")  # no flag: a room that made no choice
    _open(ui)
    ui.page.locator("#nav-projects-add").click()
    creating = ui.page.locator(".new-project-dialog")
    ui.expect(creating.locator('input[name="np-source"][value="fileless"]')).to_be_checked()
    ui.expect(creating.locator("[data-np-help]")).to_contain_text("tasks work in their own temporary area")
    creating.locator("[data-np-name]").fill("Reading notes")
    _shot(ui, "new-project-no-folder")
    with ui.page.expect_response(lambda r: urlsplit(r.url).path == "/api/projects" and r.request.method == "POST") as posted:
        creating.locator("[data-np-create]").click()
    assert posted.value.request.post_data_json == {"name": "Reading notes", "no_folder": True}
    created = posted.value.json()["project"]
    assert created["no_folder"]["by"] == "owner" and _folder_row(ui, created["id"])["no_folder"]["by"] == "owner"
    assert "no_folder" not in _folder_row(ui, legacy["id"])
    ui.expect(ui.page.locator(".new-project-backdrop")).to_have_count(0)
    if ui.touch and not ui.page.locator("#primary-sidebar.open").count():  # the new room opened over the list
        ui.page.locator("[data-mobile-nav-toggle]:visible").first.click()
        ui.page.locator("#primary-sidebar.open").wait_for()

    # A room that made no choice: both changes are offered, with the queue's work told apart by what the change means.
    def with_moved_work(route):
        answer = route.fetch()
        body = answer.json()
        body["folder"]["work"] = {"observed": True, "kept": 2, "moved_total": 2, "moved": [
            {"task_id": "weekly", "name": "Weekly review of core defaults and model routes", "system_repo": True},
            {"task_id": "notes", "name": "Reading notes for the next sprint", "system_repo": False}]}
        route.fulfill(response=answer, json=body)

    ui.page.route(f"**/api/projects/{legacy['id']}/folder", with_moved_work)
    dialog = _working_folder(ui, legacy["id"])
    ui.expect(dialog.locator("[data-pf-state]")).to_have_text(
        "No folder chosen yet. The first task started in this project would create one.")
    assert dialog.locator("[data-pf-state]").get_attribute("data-tone") == "muted"
    dialog.locator('input[name="pf-action"][value="clear"]').check()
    effects = dialog.locator("[data-pf-effects]")
    ui.expect(effects).to_contain_text("2 tasks already running or waiting keep their folders. They are not moved.")
    ui.expect(effects).to_contain_text("Moved here and not restarted yet: Weekly review of core defaults and model routes. "
                                       "The next start stays on Ouroboros's own repository.")
    ui.expect(effects).to_contain_text("Moved here and not restarted yet: Reading notes for the next sprint. "
                                       "The next start gets no folder from this project")
    ui.expect(effects).not_to_contain_text("Only the link")  # there is no folder to unlink
    ui.expect(dialog.locator("[data-pf-save]")).to_have_text("Keep no folder")
    ui.facts["moved"] = _geometry(ui, dialog)
    _shot(ui, "unset-clear-with-moved-work")
    dialog.locator('input[name="pf-action"][value="choose"]').check()
    ui.expect(effects).to_contain_text("The next start works in the folder you choose, even if it already ran elsewhere.")
    ui.expect(effects).to_contain_text("The next start would work in the folder you choose, not on Ouroboros's own "
                                       "repository where it ran. No folder keeps it there.")
    _geometry(ui, dialog)
    _shot(ui, "unset-choose-with-moved-work")
    ui.page.keyboard.press("Escape")
    ui.expect(ui.page.locator(DIALOG)).to_have_count(0)
    assert "no_folder" not in _folder_row(ui, legacy["id"])  # looking changed nothing
    assert _own_refusals(ui) == []
