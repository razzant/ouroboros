"""The replaceable main interface (``OUROBOROS_UI_DIR``).

One generation-bound selection decides together what ``/`` and ``/static`` serve,
whether the builtin page carries the core-ownership marker, and what
``StateResponse.served_ui`` reports, so a page can never be told one thing and be
served another. The core keeps its own resources: the onboarding wizard's whole
module graph under ``/onboarding/static`` and the author kit stay builtin whatever
interface is selected. A saved choice (blank included) wins over the environment;
an absent key leaves the choice to the environment; a merged save never authors it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import pathlib
import re
import shutil
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import server_web
from ouroboros.server_web import UI_OWNER_MARKER, ServedUI, select_ui

REPO = pathlib.Path(__file__).resolve().parents[1]
WEB = REPO / "web"
KEPT = "private, max-age=31536000, immutable"
REVALIDATED = "private, no-cache, must-revalidate"
IMPORT_MAP = re.compile(r'<script type="importmap">(.*?)</script>', re.S)


def _script_version(data: bytes) -> str:
    """A script's version: SHA-256 over its type, then its bytes."""
    return hashlib.sha256(b"text/javascript\0" + data).hexdigest()[:12]


def _version(path: pathlib.Path) -> str:
    if path.suffix.lower() in (".js", ".mjs"):
        return _script_version(path.read_bytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12]


def _imports(page: str) -> dict:
    (mapping,) = IMPORT_MAP.findall(page)
    return json.loads(mapping)["imports"]


@pytest.fixture
def custom_ui(tmp_path):
    root = tmp_path / "custom-ui"
    (root / "modules").mkdir(parents=True)
    (root / "index.html").write_text("<!doctype html><html><head><title>custom</title></head><body>mine</body></html>",
                                     encoding="utf-8")
    (root / "modules" / "app.js").write_bytes(b"export const owner = 'custom';\n")
    return root


def _app(served: ServedUI, drive_root: pathlib.Path) -> Starlette:
    app = Starlette(routes=[Route("/", endpoint=served.index_page), *served.mounts()])
    app.state.drive_root = drive_root
    return app


def _state(app: Starlette) -> dict:
    from ouroboros.gateway.state import _served_ui_state

    return _served_ui_state(SimpleNamespace(app=app))


@pytest.fixture
def applied_settings(monkeypatch):
    from ouroboros import server_process

    applied: dict = {}
    monkeypatch.setattr(server_process, "_applied_restart_settings", applied)
    return applied


# --- the selector vocabulary ---------------------------------------------------------------

@pytest.mark.parametrize("value", ["", "   ", None])
def test_an_empty_choice_is_the_builtin_interface(value):
    assert select_ui(value, WEB) == server_web.UiSelection("builtin", WEB)


@pytest.mark.parametrize("value", ["none", " NONE ", "None"])
def test_none_is_honored_and_never_falls_back(value):
    selection = select_ui(value, WEB)
    assert selection.source == "none" and selection.root is None and not selection.error
    assert selection.state() == {"source": "none"}


def test_a_trusted_directory_is_served_as_is(custom_ui):
    selection = select_ui(str(custom_ui), WEB)
    assert selection.source == "directory" and selection.root == custom_ui.resolve()
    assert selection.state() == {"source": "directory"}


def test_a_home_relative_directory_expands(custom_ui, monkeypatch):
    monkeypatch.setenv("HOME", str(custom_ui.parent))
    monkeypatch.setenv("USERPROFILE", str(custom_ui.parent))
    assert select_ui("~/custom-ui", WEB).root == custom_ui.resolve()


def test_unusable_directories_leave_the_builtin_interface_and_say_why(custom_ui, tmp_path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "file.html").write_text("x", encoding="utf-8")
    cases = {
        "relative/ui": "expected an absolute directory",
        str(tmp_path / "missing"): "cannot be resolved",
        str(tmp_path / "file.html"): "is not a directory",
        str(tmp_path / "empty"): "has no index.html",
    }
    for value, reason in cases.items():
        selection = select_ui(value, WEB)
        assert selection.source == "builtin" and selection.root == WEB, value
        assert reason in selection.error and "OUROBOROS_UI_DIR" in selection.error, value
        assert selection.state() == {"source": "builtin", "error": selection.error}


def test_a_directory_that_physically_is_the_builtin_tree_is_the_builtin_interface(tmp_path):
    alias = tmp_path / "web-alias"
    alias.symlink_to(WEB, target_is_directory=True)
    for value in (str(WEB), str(WEB) + "/", str(alias)):
        selection = select_ui(value, WEB)
        assert selection == server_web.UiSelection("builtin", WEB), value


def test_a_directory_containing_the_core_trees_is_refused(tmp_path):
    root = tmp_path / "home"
    (root / "data").mkdir(parents=True)
    (root / "index.html").write_text("<html></html>", encoding="utf-8")
    selection = select_ui(str(root), WEB, protected=((root / "data").resolve(),))
    assert selection.source == "builtin" and "contains the core's own tree" in selection.error
    # A UI directory INSIDE the data root publishes only itself.
    inner = root / "data" / "ui"
    inner.mkdir()
    (inner / "index.html").write_text("<html></html>", encoding="utf-8")
    assert select_ui(str(inner), WEB, protected=((root / "data").resolve(),)).source == "directory"


# --- one generation answers serving, marker and state ---------------------------------------

def test_before_the_lifespan_the_routes_serve_the_builtin_interface(tmp_path):
    served = ServedUI(REPO)
    with TestClient(_app(served, tmp_path)) as client:
        page = client.get("/")
        assert page.status_code == 200 and UI_OWNER_MARKER in page.text
        assert client.get("/static/ui.css").content == (WEB / "ui.css").read_bytes()
    assert served.selection.source == "builtin"


# "directory": an author's tree must be served as it is, unmarked, while /onboarding/static stays the core's.
@pytest.mark.parametrize("mode", ["builtin", "directory", "none", "invalid"])
def test_each_selection_serves_marks_and_reports_one_generation(mode, custom_ui, tmp_path, applied_settings):
    value = {"builtin": "", "directory": str(custom_ui), "none": "none", "invalid": str(tmp_path / "gone")}[mode]
    served = ServedUI(REPO)
    app = _app(served, tmp_path)
    selection = served.apply(app, {"OUROBOROS_UI_DIR": value})
    assert app.state.served_ui is served and _state(app) == selection.state()
    assert applied_settings["OUROBOROS_UI_DIR"] == value  # restart_state compares the saved intent with this
    builtin_css = (WEB / "ui.css").read_bytes()
    with TestClient(app) as client:
        page = client.get("/")
        telegram = client.get("/", headers={"X-Ouroboros-Telegram-MiniApp": "1"})
        static_css = client.get("/static/ui.css")
        # The core's own onboarding resources never follow the selection.
        assert client.get("/onboarding/static/ui.css").content == builtin_css
        assert client.get("/onboarding/static/modules/onboarding_wizard.js").status_code == 200
    assert page.headers["cache-control"] == "no-store"
    if mode in ("builtin", "invalid"):
        assert _state(app)["source"] == "builtin" and ("error" in _state(app)) == (mode == "invalid")
        assert page.status_code == 200 and page.text.count(UI_OWNER_MARKER) == 1
        assert UI_OWNER_MARKER in telegram.text and "telegram-web-app.js" in telegram.text
        assert static_css.content == builtin_css
    elif mode == "directory":
        assert _state(app) == {"source": "directory"}
        custom_index = (custom_ui / "index.html").read_bytes()
        # Author-owned HTML is untouched: no marker, no Telegram SDK injection.
        assert page.content == custom_index and telegram.content == custom_index
        assert static_css.status_code == 404
        with TestClient(app) as client:
            assert client.get("/static/modules/app.js").text == "export const owner = 'custom';\n"
    else:
        assert _state(app) == {"source": "none"}
        assert page.status_code == 404 and UI_OWNER_MARKER not in page.text and "/api" in page.text
        assert static_css.status_code == 404


def test_a_directory_holding_the_settings_document_is_refused(tmp_path, monkeypatch, applied_settings):
    from ouroboros import config as cfg

    ui = tmp_path / "ui"
    (ui / "conf").mkdir(parents=True)
    (ui / "index.html").write_text("<html></html>", encoding="utf-8")
    monkeypatch.setattr(cfg, "SETTINGS_PATH", ui / "conf" / "settings.json")  # a relocated settings document
    served = ServedUI(REPO)
    selection = served.apply(_app(served, tmp_path / "data"), {"OUROBOROS_UI_DIR": str(ui)})
    assert selection.source == "builtin" and "contains the core's own tree" in selection.error


def test_an_unexpected_selection_failure_still_starts_the_builtin_interface(tmp_path, monkeypatch, applied_settings):
    served = ServedUI(REPO)
    app = _app(served, tmp_path)

    def broken(*_args, **_kwargs):
        raise PermissionError("denied")

    monkeypatch.setattr(server_web, "select_ui", broken)
    selection = served.apply(app, {"OUROBOROS_UI_DIR": "/somewhere"})
    assert selection.source == "builtin" and "PermissionError: denied" in selection.error
    assert "'/somewhere'" in selection.error  # the requested value stays in the owner-facing reason
    with TestClient(app) as client:
        assert UI_OWNER_MARKER in client.get("/").text


def test_a_new_generation_replaces_the_whole_selection(custom_ui, tmp_path, applied_settings):
    served = ServedUI(REPO)
    app = _app(served, tmp_path)
    served.apply(app, {"OUROBOROS_UI_DIR": str(custom_ui)})
    served.apply(app, {"OUROBOROS_UI_DIR": ""})  # custom -> builtin across a restart
    with TestClient(app) as client:
        assert UI_OWNER_MARKER in client.get("/").text
        assert client.get("/static/modules/app.js").status_code == 404
    assert _state(app) == {"source": "builtin"} and applied_settings["OUROBOROS_UI_DIR"] == ""


def test_only_builtin_static_files_carry_the_private_revalidation_mark(custom_ui, tmp_path, applied_settings):
    """The Telegram proxy keeps exactly this mark and stores nothing else; both trees still revalidate. A
    version names builtin /static files only: a selected directory and /onboarding/static ignore it."""
    served = ServedUI(REPO)
    app = _app(served, tmp_path)
    with TestClient(app) as client:
        first = client.get("/static/ui.css")
        again = client.get("/static/ui.css", headers={"If-None-Match": first.headers["etag"]})
    assert first.headers["cache-control"] == again.headers["cache-control"] == "private, no-cache, must-revalidate"
    assert again.status_code == 304 and again.content == b""
    served.apply(app, {"OUROBOROS_UI_DIR": str(custom_ui)})
    with TestClient(app) as client:
        directory = client.get("/static/modules/app.js")
        named = client.get(f"/static/modules/app.js?v={_version(custom_ui / 'modules' / 'app.js')}")
        onboarding = client.get("/onboarding/static/ui.css")
        versioned = client.get(f"/onboarding/static/ui.css?v={_version(WEB / 'ui.css')}")
        page = client.get("/")
    assert directory.status_code == 200 and directory.headers["cache-control"] == "no-cache, must-revalidate"
    assert named.status_code == 200 and named.headers["cache-control"] == "no-cache, must-revalidate"
    assert onboarding.headers["cache-control"] == versioned.headers["cache-control"] == REVALIDATED
    assert page.content == (custom_ui / "index.html").read_bytes()


def test_ui_modules_ignore_host_mime_associations(tmp_path, monkeypatch):
    """A Windows .js association of text/plain makes the browser reject the entire module graph."""
    import mimetypes

    mimetypes.guess_type("app.js")  # initialize the host mappings before patching them
    for suffix in (".js", ".mjs", ".txt"):
        monkeypatch.setitem(mimetypes.types_map, suffix, "text/plain")
    web = tmp_path / "web"
    web.mkdir()
    script = web / "app.js"
    script.write_bytes(b"import './leaf.mjs';")
    (web / "leaf.mjs").write_bytes(b"export default 1;")
    (web / "other.MJS").write_bytes(b"export default 2;")
    (web / "notes.txt").write_bytes(b"plain")
    with TestClient(_app(ServedUI(tmp_path), tmp_path / "data")) as client:
        kept = client.get(f"/static/app.js?v={_version(script)}")
        assert kept.headers["cache-control"] == KEPT
        for response in (kept, client.get("/static/app.js"), client.get("/static/app.js/"),
                         client.head("/onboarding/static/leaf.mjs"), client.get("/static/other.MJS/")):
            assert response.status_code == 200
            assert response.headers["content-type"].split(";")[0] == "text/javascript"
        part = client.get("/static/app.js", headers={"Range": "bytes=0-1"})
        assert part.status_code == 206 and part.headers["content-type"].startswith("text/javascript")
        multi = client.get("/static/app.js", headers={"Range": "bytes=0-1,5-6"})
        assert multi.status_code == 206 and multi.headers["content-type"].startswith("multipart/byteranges")
        assert multi.content.count(b"Content-Type: text/javascript") == 2 and b"text/plain" not in multi.content
        assert client.get("/static/notes.txt").headers["content-type"].startswith("text/plain")
        assert client.get("/static/missing.js").status_code == 404
    assert mimetypes.guess_type("app.js")[0] == "text/plain"


@pytest.mark.parametrize("windows", [True, False])
def test_on_windows_a_colon_in_a_static_path_is_not_found_before_any_read(windows, custom_ui, tmp_path, monkeypatch,
                                                                          applied_settings):
    """Windows reads a colon in a path as a drive or an alternate data stream, never as a file of the tree, so every
    static mount answers 404 before its version check or Starlette's lookup reads anything, as Starlette 1.11.2 does
    (GHSA-x93w-7jmp-whwp; Python 3.10 keeps 1.6.0). Elsewhere a colon is part of an ordinary name. The tree is a fake
    that reads nothing on any system."""
    reads = []
    monkeypatch.setattr(server_web, "_WINDOWS", windows)
    monkeypatch.setattr(server_web._InterfaceFiles, "lookup_path", lambda self, path: reads.append(path) or ("", None))
    monkeypatch.setattr(server_web.ProgramVersions, "kept", lambda self, rel, wanted: reads.append(rel))
    (custom_ui / "auth").mkdir()
    served = ServedUI(REPO)
    app = _app(served, tmp_path)
    with TestClient(app) as client:
        answers = [client.get(address) for address in ("/static/a:b.css", f"/static/a:b.js?v={'0' * 12}",
                                                        "/onboarding/static/a:b.css")]
        served.apply(app, {"OUROBOROS_UI_DIR": str(custom_ui)})
        answers += [client.get("/static/a:b.js"), client.get("/auth/a:b.mjs")]
    assert [(answer.status_code, answer.text) for answer in answers] == [(404, "Not Found")] * 5
    assert reads == ([] if windows else ["a:b.css", "a:b.js", "a:b.js", "a:b.css", "a:b.js", "a:b.mjs"])


def test_with_the_windows_rule_on_every_mount_still_serves_its_files(custom_ui, tmp_path, monkeypatch,
                                                                     applied_settings):
    """The rule reads the request's own path, so a selected directory whose absolute path has a colon (a Windows
    drive; elsewhere a folder so named) serves as before: GET, HEAD, a 304 and a range, typed, versioned or not."""
    monkeypatch.setattr(server_web, "_WINDOWS", True)
    root = tmp_path / ("drive" if os.name == "nt" else "drive:") / "ui"  # on Windows tmp_path has the drive's colon
    shutil.copytree(custom_ui, root)
    (root / "auth").mkdir()
    (root / "auth" / "login.mjs").write_bytes(b"export default 1;\n")
    program = (WEB / "app.js").read_bytes()
    served = ServedUI(REPO)
    app = _app(served, tmp_path)

    def serves(client, files):
        for address, path in files.items():
            data, kind = path.read_bytes(), "text/css" if path.suffix == ".css" else "text/javascript"
            whole, head = client.get(address), client.head(address)
            again = client.get(address, headers={"If-None-Match": whole.headers["etag"]})
            part = client.get(address, headers={"Range": "bytes=0-3"})
            assert (whole.status_code, whole.content) == (200, data), address
            assert head.status_code == 200 and int(head.headers["content-length"]) == len(data), address
            assert all(answer.headers["content-type"].startswith(kind) for answer in (whole, head, part)), address
            assert again.status_code == 304 and (part.status_code, part.content) == (206, data[:4]), address

    with TestClient(app) as client:
        serves(client, {"/static/ui.css": WEB / "ui.css", "/static/app.js": WEB / "app.js",
                        "/onboarding/static/ui.css": WEB / "ui.css"})
        versioned = f"/static/app.js?v={_script_version(program)}"
        kept = client.get(versioned)
        assert (kept.status_code, kept.headers["cache-control"], kept.content) == (200, KEPT, program)
        assert client.get(versioned, headers={"If-None-Match": kept.headers["etag"]}).status_code == 304
        served.apply(app, {"OUROBOROS_UI_DIR": str(root)})
        serves(client, {"/static/modules/app.js": root / "modules" / "app.js",
                        "/auth/login.mjs": root / "auth" / "login.mjs", "/onboarding/static/ui.css": WEB / "ui.css"})
        assert client.get("/").content == (root / "index.html").read_bytes()


def test_a_script_kept_under_another_type_is_answered_again(custom_ui, applied_settings):
    """A browser that kept a script under the host's type (Windows may say text/plain) asks with the tag and date
    that answer carried: a file the update left alone keeps both, so a 304 would keep the refused copy for good, and
    an address versioned by the bytes alone is never asked again. A script's version and tag fold in its type, and
    only that tag earns a 304 on every mount. If-Range still accepts a matching date as well as a strong tag."""
    from starlette.responses import FileResponse

    plain, gz = {"Accept-Encoding": "identity"}, {"Accept-Encoding": "gzip"}
    served = ServedUI(REPO)
    app = Starlette(routes=[Route("/", served.index_page), *served.mounts()], middleware=server_web.TEXT_COMPRESSION)
    program = (WEB / "app.js").read_bytes()
    with TestClient(app) as client:
        named = client.get(f"/static/app.js?v={hashlib.sha256(program).hexdigest()[:12]}", headers=plain)
        kept = client.get(f"/static/app.js?v={_script_version(program)}", headers=plain)
    assert named.headers["cache-control"] == REVALIDATED and kept.headers["cache-control"] == KEPT
    assert named.content == kept.content == program and named.headers["content-type"].startswith("text/javascript")
    (custom_ui / "auth").mkdir()
    (custom_ui / "auth" / "login.mjs").write_bytes(b"export default 1;\n")
    served.apply(app, {"OUROBOROS_UI_DIR": str(custom_ui)})
    files = {"/onboarding/static/app.js": WEB / "app.js", "/static/modules/app.js": custom_ui / "modules" / "app.js",
             "/auth/login.mjs": custom_ui / "auth" / "login.mjs", "/onboarding/static/ui.css": WEB / "ui.css"}
    with TestClient(app) as client:
        for address, path in files.items():
            old = FileResponse(path, stat_result=path.stat()).headers  # what every earlier answer was validated by
            dated = {**plain, "If-Modified-Since": old["last-modified"]}
            again = client.get(address, headers={**dated, "If-None-Match": old["etag"]})
            alone = client.get(address, headers=dated)
            if path.suffix == ".css":  # not a script: its validators are as they were
                assert again.status_code == alone.status_code == 304 and again.headers["etag"] == old["etag"]
                continue
            tag = again.headers["etag"]
            for answer in (again, alone):
                assert answer.status_code == 200 and answer.content == path.read_bytes(), address
                assert answer.headers["content-type"].startswith("text/javascript"), address
            held = client.get(address, headers={**dated, "If-None-Match": tag})
            lines = client.get(address, headers=[*dated.items(), ("If-None-Match", old["etag"]),
                                                 ("If-None-Match", tag)])
            weak = client.get(address, headers={**gz, "If-None-Match": "W/" + tag})
            resumed = client.get(address, headers={**plain, "Range": "bytes=0-5", "If-Range": tag})
            restarted = client.get(address, headers={**plain, "Range": "bytes=0-5", "If-Range": old["etag"]})
            assert tag != old["etag"] and held.status_code == weak.status_code == lines.status_code == 304, address
            assert held.headers["etag"] == lines.headers["etag"] == tag, address
            assert weak.headers["etag"] == "W/" + tag, address
            assert resumed.status_code == 206 and resumed.content == path.read_bytes()[:6], address
            assert resumed.headers["content-type"].startswith("text/javascript"), address
            assert restarted.status_code == 200 and restarted.content == path.read_bytes(), address


def test_the_builtin_index_names_every_program_file_by_its_content(tmp_path):
    """One import map with the exact address of every program .js (a prefix key would map an already mapped
    address again and run that module twice) and ``?v=`` on the index's own tags; web/index.html stays as it is."""
    with TestClient(_app(ServedUI(REPO), tmp_path)) as client:
        page = client.get("/").text
    source = (WEB / "index.html").read_text(encoding="utf-8")
    programs = {path.relative_to(WEB).as_posix() for path in WEB.rglob("*.js")
                if path.relative_to(WEB).parts[0] != "tests" and "node_modules" not in path.parts}
    imports = _imports(page)
    assert set(imports) == {f"/static/{rel}" for rel in programs} and len(programs) > 100
    assert all(value == f"{key}?v={_version(WEB / key.removeprefix('/static/'))}" for key, value in imports.items())
    assert page.index('<script type="importmap">') < page.index("</head>") < page.index('<script type="module"')
    named = re.findall(r'\b(?:src|href)="/static/([^"]+)"', source)
    assert {"theme.js", "ui.css", "app.js"} <= set(named)
    for rel in named:
        assert f'"/static/{rel}?v={_version(WEB / rel)}"' in page, rel
    assert "importmap" not in source and "?v=" not in source


@pytest.mark.parametrize("rewrite", ["replaced", pytest.param("in place", marks=pytest.mark.skipif(
    os.name == "nt", reason="Windows reports the creation time as st_ctime: an in-place write that restores the "
                            "modification time keeps the old version until the server restarts"))])
def test_a_matching_version_is_kept_any_other_revalidates_and_the_version_is_the_content(tmp_path, rewrite):
    """A same-size write that restores the modification time still gets a new version: the address names the
    bytes, and a kept answer cannot be taken back. ETag, 304 and gzip are as for any builtin file."""
    web = tmp_path / "repo" / "web"
    (web / "modules").mkdir(parents=True)
    (web / "index.html").write_text('<!DOCTYPE html><html><head><title>t</title></head><body><script type="module" '
                                    'src="/static/app.js"></script></body></html>', encoding="utf-8")
    (web / "app.js").write_bytes(b"import './modules/leaf.js';\n")
    leaf = web / "modules" / "leaf.js"
    padding = b"/* over a kibibyte, so gzip applies */\n" * 40
    old, new = b"export const word = 'old';\n" + padding, b"export const word = 'new';\n" + padding  # the same size
    leaf.write_bytes(old)
    served = ServedUI(tmp_path / "repo")
    app = Starlette(routes=[Route("/", served.index_page), *served.mounts()], middleware=server_web.TEXT_COMPRESSION)
    with TestClient(app) as client:
        before = _imports(client.get("/").text)["/static/modules/leaf.js"].partition("?v=")[2]
        kept = client.get(f"/static/modules/leaf.js?v={before}", headers={"Accept-Encoding": "gzip"})
        again = client.get(f"/static/modules/leaf.js?v={before}",
                           headers={"Accept-Encoding": "gzip", "If-None-Match": kept.headers["etag"]})
        times = leaf.stat()
        if rewrite == "in place":
            leaf.write_bytes(new)
        else:
            (web / "modules" / "leaf.tmp").write_bytes(new)
            os.replace(web / "modules" / "leaf.tmp", leaf)
        os.utime(leaf, ns=(times.st_atime_ns, times.st_mtime_ns))
        assert (leaf.stat().st_mtime_ns, leaf.stat().st_size) == (times.st_mtime_ns, times.st_size)
        after = _imports(client.get("/").text)["/static/modules/leaf.js"].partition("?v=")[2]
        stale = client.get(f"/static/modules/leaf.js?v={before}")
        fresh = client.get(f"/static/modules/leaf.js?v={after}")
        plain = client.get("/static/modules/leaf.js")
        head = client.head(f"/static/modules/leaf.js?v={after}")
    assert before == _script_version(old) and after == _script_version(new)
    assert kept.headers["cache-control"] == again.headers["cache-control"] == KEPT and again.status_code == 304
    assert kept.headers["content-encoding"] == "gzip" and kept.headers["etag"].startswith('W/"') and kept.content == old
    assert fresh.headers["cache-control"] == KEPT and fresh.content == new
    for response in (stale, plain, head):
        assert response.status_code == 200 and response.headers["cache-control"] == REVALIDATED
    assert stale.content == new


def test_a_kept_answer_carries_exactly_the_bytes_its_version_names(tmp_path, monkeypatch):
    """Keeping is decided on the bytes sent, never on a remembered fact: a file written while it is asked for
    (here a memory that still names its old bytes, as such a race leaves it) is never kept under the version it
    no longer has, and the address naming its new bytes still is."""
    web = tmp_path / "repo" / "web"
    web.mkdir(parents=True)
    (web / "index.html").write_text('<!DOCTYPE html><html><head></head><body><script type="module" '
                                    'src="/static/app.js"></script></body></html>', encoding="utf-8")
    old, new = b"export const word = 'old';\n", b"export const word = 'new';\n"
    before, after = _script_version(old), _script_version(new)
    (web / "app.js").write_bytes(new)
    monkeypatch.setattr(server_web.ProgramVersions, "version", lambda self, rel, root: before)
    served = ServedUI(tmp_path / "repo")
    with TestClient(Starlette(routes=[Route("/", served.index_page), *served.mounts()])) as client:
        named = client.get("/").text
        stale = client.get(f"/static/app.js?v={before}")
        fresh = client.get(f"/static/app.js?v={after}")
        held = client.get(f"/static/app.js?v={after}", headers={"If-None-Match": f'W/"{after}"'})
        plain = client.get("/static/app.js")
    assert f'src="/static/app.js?v={before}"' in named  # the memory still names the old bytes
    assert stale.status_code == 200 and stale.content == new and stale.headers["cache-control"] == REVALIDATED
    assert fresh.status_code == 200 and fresh.content == new and fresh.headers["cache-control"] == KEPT
    assert fresh.headers["etag"] == f'"{after}"' and fresh.headers["content-type"] == plain.headers["content-type"]
    assert held.status_code == 304 and held.headers["cache-control"] == KEPT and not held.content


def test_only_the_builtin_index_is_compressed_html(tmp_path, monkeypatch):
    """The index grows by its map, so it is gzipped; HTML is otherwise never compressed for its type: the
    sign-in page reflects ``next``."""
    from starlette.responses import HTMLResponse

    from ouroboros import server_auth

    monkeypatch.setattr(server_auth, "get_configured_network_password", lambda: "secret")
    monkeypatch.setattr(server_auth, "_auth_secret_cache", b"\x01" * 32)
    served = ServedUI(REPO)
    other = "<!doctype html><html><head></head><body>" + "other page " * 400 + "</body></html>"
    app = Starlette(routes=[Route("/", served.index_page), Route("/other", lambda _request: HTMLResponse(other)),
                            *served.mounts()], middleware=server_web.TEXT_COMPRESSION)
    app.state.drive_root = tmp_path
    owner, gz = {"X-Ouroboros-Password": "secret"}, {"Accept-Encoding": "gzip"}
    with TestClient(server_auth.NetworkAuthGate(app, served_ui=served)) as client:
        index = client.get("/", headers={**owner, **gz})
        plain = client.get("/", headers={**owner, "Accept-Encoding": "identity"})
        page = client.get("/other", headers={**owner, **gz})
        sign_in = client.get("/auth/login?next=/somewhere", headers=gz)
    assert index.headers["content-encoding"] == "gzip" and index.headers["vary"] == "Accept-Encoding"
    assert index.text == plain.text and "importmap" in plain.text and "content-encoding" not in plain.headers
    assert int(index.headers["content-length"]) < len(plain.content) // 3
    assert page.status_code == 200 and page.text == other and "content-encoding" not in page.headers
    assert sign_in.status_code == 200 and "/somewhere" in sign_in.text and "content-encoding" not in sign_in.headers


def test_a_mini_app_index_carries_versions_only_when_its_bridge_says_it_keeps_them():
    """A bridge that does not say so (an older or locally edited copy is kept on update) would turn every kept
    answer into no-store, so its Mini App gets the index an unversioned core serves; compressed, which every bridge
    relays raw."""
    miniapp = {"X-Ouroboros-Telegram-MiniApp": "1", "Accept-Encoding": "gzip"}
    served = ServedUI(REPO)
    app = Starlette(routes=[Route("/", served.index_page)], middleware=server_web.TEXT_COMPRESSION)
    unversioned_core = Starlette(routes=[Route("/", server_web.make_index_page(WEB))])
    with TestClient(app) as client, TestClient(unversioned_core) as unversioned:
        older = client.get("/", headers=miniapp)
        bridged = client.get("/", headers={**miniapp, "X-Ouroboros-Telegram-Static-Versions": "1"})
        expected = unversioned.get("/", headers=miniapp)
    assert older.text == expected.text and older.headers["content-encoding"] == "gzip"
    assert 'data-ouroboros-host="telegram"' in older.text and "importmap" not in older.text and "?v=" not in older.text
    assert 'data-ouroboros-host="telegram"' in bridged.text and bridged.headers["content-encoding"] == "gzip"
    assert _imports(bridged.text) and f'src="/static/app.js?v={_version(WEB / "app.js")}"' in bridged.text



@pytest.mark.skipif(os.name == "nt", reason="a directory link needs a privilege on Windows")
def test_a_tree_reached_through_a_link_that_moves_is_versioned_where_it_now_points(tmp_path):
    """A release layout serves the builtin tree through a link it moves to the next release while the server runs: the
    index's versions and the kept bytes follow the link, as the index itself and an ordinary /static GET do."""
    words = {"a": b"export const word = 'old';\n", "b": b"export const word = 'new';\n"}
    for name, body in words.items():
        web = tmp_path / "releases" / name / "web"
        web.mkdir(parents=True)
        (web / "index.html").write_text('<!DOCTYPE html><html><head></head><body><script type="module" '
                                        'src="/static/app.js"></script></body></html>', encoding="utf-8")
        (web / "app.js").write_bytes(body)
    repo = tmp_path / "repo"
    repo.symlink_to(tmp_path / "releases" / "a", target_is_directory=True)
    served = ServedUI(repo)
    old, new = (_script_version(words[name]) for name in "ab")
    with TestClient(Starlette(routes=[Route("/", served.index_page), *served.mounts()])) as client:
        before = client.get("/").text
        repo.unlink()
        repo.symlink_to(tmp_path / "releases" / "b", target_is_directory=True)
        after = client.get("/").text
        kept = client.get(f"/static/app.js?v={new}")
        stale = client.get(f"/static/app.js?v={old}")
    assert f'src="/static/app.js?v={old}"' in before and f'src="/static/app.js?v={new}"' in after
    assert kept.headers["cache-control"] == KEPT and kept.content == words["b"]
    assert stale.headers["cache-control"] == REVALIDATED and stale.content == words["b"]

_NOISE = b"".join(hashlib.sha256(bytes([n])).hexdigest().encode() for n in range(200))  # gzips to over 1 KiB


def _gzip_app(tmp_path):
    import gzip

    from starlette.responses import JSONResponse, Response, StreamingResponse
    from starlette.routing import WebSocketRoute

    import sqlite3

    from ouroboros.gateway import files
    from ouroboros.gateway.task_archive import DescriptorResponse

    big = JSONResponse({"rows": ["x" * 40] * 200})
    stored = tmp_path / "result.txt"
    stored.write_bytes(b"result line\n" * 500)
    database = tmp_path / "snapshot.txt"  # a database under a text name is streamed, without ranges
    with sqlite3.connect(database) as connection:
        connection.execute("create table t (v text)")
        connection.executemany("insert into t values (?)", [("row " * 50,)] * 100)
    connection.close()

    async def chunks(*parts):
        for part in parts or (b"data: one\n\n" * 200, b"data: two\n\n" * 200):
            yield part

    async def echo(socket):
        await socket.accept()
        await socket.send_text(await socket.receive_text())
        await socket.close()

    routes = [
        Route("/api/state", lambda _r: big),
        Route("/small", lambda _r: JSONResponse({"ok": True})),
        Route("/events", lambda _r: StreamingResponse(chunks(), media_type="text/event-stream")),
        Route("/log", lambda _r: StreamingResponse(chunks(), media_type="text/plain")),
        Route("/tiny", lambda _r: StreamingResponse(chunks(b"x"), media_type="text/plain")),
        Route("/encoded", lambda _r: Response(gzip.compress(_NOISE), media_type="text/plain",
                                               headers={"Content-Encoding": "gzip"})),
        Route("/download", lambda _r: Response(b"y" * 4096, media_type="text/plain",
                                                headers={"Content-Disposition": "attachment; filename=y.txt"})),
        Route("/image", lambda _r: Response(b"z" * 4096, media_type="image/png")),
        Route("/api/tasks/t1/artifacts/result.txt",
              lambda _r: DescriptorResponse(stored.open("rb"), "result.txt", stored.stat(), "ab" * 32)),
        Route("/api/files/content", lambda _r: files._file_response(database, media_type="text/plain")),
        WebSocketRoute("/ws", echo),
        *ServedUI(REPO).mounts(),
    ]
    return Starlette(routes=routes, middleware=server_web.TEXT_COMPRESSION), bytes(big.body), stored.read_bytes()


@pytest.mark.parametrize("lines, accepted", [
    ([b"gzip"], True), ([b"GZIP"], True), ([b"br, gzip;q=0.5"], True), ([b"br", b"gzip"], True),
    ([b"gzip;q=0, gzip;q=0.5"], True), ([b"gzip;q=0.5, gzip;q=0"], True), ([b"gzip;q=0"], False), ([b"br, gzip; q=0.0"], False), ([b"x-notgzip"], False), ([b"identity"], False), ([], False),
])
def test_gzip_is_accepted_by_a_nonzero_gzip_token_in_any_line(lines, accepted):
    from starlette.datastructures import Headers

    assert server_web._accepts_gzip(Headers(raw=[(b"accept-encoding", line) for line in lines])) is accepted


def test_text_answers_are_gzipped_only_for_clients_that_accept_it(tmp_path):
    import zlib

    app, big, _stored = _gzip_app(tmp_path)
    gz = {"Accept-Encoding": "gzip"}
    with TestClient(app) as client:
        state = client.get("/api/state", headers=gz)
        plain = client.get("/api/state", headers={"Accept-Encoding": "identity"})
        head = client.head("/api/state", headers=gz)
        small = client.get("/small", headers=gz)
        tiny = client.get("/tiny", headers=gz)
        encoded = client.get("/encoded", headers=gz)
        untouched = {path: client.get(path, headers=gz) for path in ("/events", "/download", "/image")}
        with client.websocket_connect("/ws", headers=gz) as socket:
            socket.send_text("ping")
            echoed = socket.receive_text()
    assert state.headers["content-encoding"] == "gzip" and state.headers["vary"] == "Accept-Encoding"
    assert state.content == big and int(state.headers["content-length"]) < len(big) // 4
    assert "content-encoding" not in plain.headers and plain.content == big and plain.headers["vary"] == "Accept-Encoding"
    assert "content-encoding" not in small.headers and small.headers["vary"] == "Accept-Encoding"
    # HEAD describes the uncompressed answer; an already encoded body is never compressed twice.
    assert "content-encoding" not in head.headers and head.headers["content-length"] == str(len(big))
    assert encoded.headers["content-encoding"] == "gzip" and encoded.content == _NOISE
    # A stream without a declared length whose first chunk is short passes whole, unbuffered.
    assert "content-encoding" not in tiny.headers and tiny.content == b"x"
    for path, response in untouched.items():
        assert "content-encoding" not in response.headers, path
    assert untouched["/events"].content == b"data: one\n\n" * 200 + b"data: two\n\n" * 200
    assert echoed == "ping"

    # A streamed text body is flushed per chunk: each message decodes alone, so nothing waits for the next.
    # A held start goes out before a server's pathsend, the file then passing uncompressed.
    sent: list[dict] = []
    pathsend: list[dict] = []

    async def scenario():
        requested = []

        async def receive():
            if requested:
                await asyncio.Event().wait()  # no disconnect: the response ends on its own
            requested.append(True)
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            (pathsend if requested == ["file"] else sent).append(message)

        scope = {"type": "http", "method": "GET", "path": "/log", "raw_path": b"/log", "query_string": b"",
                 "headers": [(b"accept-encoding", b"gzip")], "scheme": "http", "server": ("t", 80),
                 "root_path": "", "http_version": "1.1"}
        await app(scope, receive, send)
        requested[:] = ["file"]
        await app({**scope, "path": "/static/ui.css", "raw_path": b"/static/ui.css",
                   "extensions": {"http.response.pathsend": {}}}, receive, send)

    asyncio.run(scenario())
    decoder = zlib.decompressobj(31)
    bodies = [m["body"] for m in sent if m["type"] == "http.response.body" and m.get("body")]
    assert decoder.decompress(bodies[0]) == b"data: one\n\n" * 200
    assert b"".join(decoder.decompress(b) for b in bodies[1:]) == b"data: two\n\n" * 200
    assert [m["type"] for m in pathsend] == ["http.response.start", "http.response.pathsend"]


def test_the_gzip_variant_of_an_interface_file_has_a_weak_validator_and_no_ranges(tmp_path):
    """As nginx does: the identity variant keeps its strong ETag and byte ranges, HEAD stays uncompressed."""
    app, _big, _stored = _gzip_app(tmp_path)
    css = (WEB / "ui.css").read_bytes()
    gz, plain = {"Accept-Encoding": "gzip"}, {"Accept-Encoding": "identity"}
    with TestClient(app) as client:
        packed = client.get("/static/ui.css", headers=gz)
        whole = client.get("/static/ui.css", headers=plain)
        weak = packed.headers["etag"]
        revalidated = client.get("/static/ui.css", headers={**gz, "If-None-Match": weak})
        strong = client.get("/static/ui.css", headers={**plain, "If-None-Match": whole.headers["etag"]})
        resumed = client.get("/static/ui.css", headers={**gz, "Range": "bytes=0-7", "If-Range": weak})
        ranged = client.get("/static/ui.css", headers={**plain, "Range": "bytes=0-7", "If-Range": whole.headers["etag"]})
        head = client.head("/static/ui.css", headers=gz)
    assert packed.headers["content-encoding"] == "gzip" and packed.content == css
    assert weak == "W/" + whole.headers["etag"] and "accept-ranges" not in packed.headers
    assert whole.headers["accept-ranges"] == "bytes" and "content-encoding" not in whole.headers
    assert packed.headers["vary"] == whole.headers["vary"] == revalidated.headers["vary"] == "Accept-Encoding"
    assert revalidated.status_code == strong.status_code == 304
    assert revalidated.headers["etag"] == weak and strong.headers["etag"] == whole.headers["etag"]
    assert resumed.status_code == 200 and resumed.headers["content-encoding"] == "gzip" and resumed.content == css
    assert ranged.status_code == 206 and ranged.content == css[:8] and "content-encoding" not in ranged.headers
    assert "content-encoding" not in head.headers and head.headers["content-length"] == str(len(css))


def test_stored_files_outside_the_interface_trees_pass_byte_for_byte(tmp_path):
    app, _big, stored = _gzip_app(tmp_path)
    gz = {"Accept-Encoding": "gzip"}
    with TestClient(app) as client:
        whole = client.get("/api/tasks/t1/artifacts/result.txt", headers=gz)
        part = client.get("/api/tasks/t1/artifacts/result.txt", headers={**gz, "Range": "bytes=0-9"})
        builtin = client.get("/static/theme.js", headers=gz)
        database = client.get("/api/files/content", headers=gz)
    assert "content-encoding" not in whole.headers and whole.content == stored
    assert whole.headers["content-length"] == str(len(stored)) and whole.headers["accept-ranges"] == "bytes"
    assert whole.headers["x-ouroboros-artifact-sha256"] == "ab" * 32 and not whole.headers["etag"].startswith("W/")
    assert part.status_code == 206 and part.content == stored[:10]
    assert database.status_code == 200 and "content-encoding" not in database.headers
    assert builtin.headers["content-encoding"] == "gzip" and builtin.content == (WEB / "theme.js").read_bytes()


def test_state_reports_the_builtin_default_until_a_generation_applies(tmp_path):
    from ouroboros.gateway.state import _served_ui_state

    assert _served_ui_state(SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()))) == {"source": "builtin"}


def test_the_marker_is_response_only():
    assert UI_OWNER_MARKER not in (WEB / "index.html").read_text(encoding="utf-8")
    assert UI_OWNER_MARKER not in (WEB / "onboarding_template.html").read_text(encoding="utf-8")


def test_the_author_kit_reads_the_builtin_tree_whatever_is_selected(custom_ui):
    (custom_ui / "ui.css").write_text("/* custom */", encoding="utf-8")
    kit = server_web.read_author_kit_assets(REPO)
    assert kit["css"] == (WEB / "ui.css").read_text(encoding="utf-8")


def test_the_server_composes_the_served_interface_and_applies_it_in_the_lifespan():
    import server

    paths = [getattr(route, "path", "") for route in server.routes]
    assert paths[0] == "/" and paths[-3:] == ["/auth", "/onboarding/static", "/static"]
    assert isinstance(server.served_ui, ServedUI) and server.routes[0].endpoint is server.index_page
    assert [entry.cls for entry in server.app.app.user_middleware] == [server_web.GzipText]
    source = (REPO / "server.py").read_text(encoding="utf-8")
    lifespan = source[source.index("async def lifespan(app):"):]
    # Applied after the settings read and env projection, before any extension or supervisor work.
    assert re.search(r"_apply_settings_to_env\(settings\)\n\s+served_ui\.apply\(app, settings\)", lifespan)


# --- the public interface configuration (GET /api/ui/config) --------------------------------

PUBLIC = "OUROBOROS_UI_PUBLIC_"


def _config_app(drive_root: pathlib.Path) -> Starlette:
    """The real handler alone; ``ServedUI.apply`` attaches the generation to ``app.state`` as the lifespan does."""
    app = Starlette(routes=[Route("/api/ui/config", endpoint=server_web.api_ui_config, methods=["GET"])])
    app.state.drive_root = drive_root
    return app


def test_public_names_lose_the_exact_prefix_once_and_keep_the_rest_as_given():
    assert server_web.UI_PUBLIC_PREFIX == PUBLIC
    kept = {"Theme_Name": "ocean", "EMPTY": "", "SPACES": "  padded\t", "QUOTES": "say \"hi\" and 'bye'",
            "LINES": "one\ntwo\r\n", "UNICODE": "Привет 世界 🙂", PUBLIC + "TWICE": "removed once"}
    ignored = {PUBLIC: "the bare prefix names nothing", PUBLIC.lower() + "lower": "x", "X" + PUBLIC + "INSIDE": "x",
               PUBLIC[:-1] + "X": "x", "OUROBOROS_NETWORK_PASSWORD": "never public", "OUROBOROS_UI_DIR": "/srv/ui"}
    environ = {**{PUBLIC + name: value for name, value in kept.items()}, **ignored}
    assert server_web.public_ui_config(environ) == kept


@pytest.mark.parametrize("mode", ["builtin", "directory", "none", "invalid", "failure"])
def test_every_generation_reads_its_public_configuration_once_beside_the_selection(
        mode, custom_ui, tmp_path, monkeypatch, applied_settings, caplog):
    value = {"builtin": "", "directory": str(custom_ui), "none": "none", "invalid": str(tmp_path / "gone"),
             "failure": "/somewhere"}[mode]
    if mode == "failure":
        monkeypatch.setattr(server_web, "select_ui", lambda *_args, **_kwargs: 1 / 0)
    environ = {PUBLIC + "THEME": "ocean-tide", PUBLIC + "NOTE": "line one\nline two", "OUROBOROS_UI_DIR": value}
    served = ServedUI(REPO)
    app = _config_app(tmp_path)
    with caplog.at_level(logging.INFO, logger="ouroboros.server_web"):
        selection = served.apply(app, {"OUROBOROS_UI_DIR": value}, environ=environ)
    environ[PUBLIC + "THEME"] = "changed after the start"  # the generation keeps what it read
    expected = {"THEME": "ocean-tide", "NOTE": "line one\nline two"}
    with TestClient(app) as client:
        answer = client.get("/api/ui/config")
    assert answer.status_code == 200 and answer.json() == expected == served.public_config()
    assert answer.headers["cache-control"] == "no-store" and answer.headers["content-type"] == "application/json"
    assert caplog.records and "ocean-tide" not in caplog.text and "line one" not in caplog.text
    assert "ocean-tide" not in json.dumps([selection.state(), _state(app)])


def test_without_an_injected_mapping_the_generation_copies_the_process_environment(
        tmp_path, monkeypatch, applied_settings, caplog):
    """The default of ``apply``: the real ``os.environ``, holding only synthetic variables from ``setenv``. Names
    already set on this machine are removed first and their values never read, so the answer and the log carry
    what this test set and nothing else."""
    for name in [name for name in os.environ if name.startswith(PUBLIC)]:
        monkeypatch.delenv(name)
    monkeypatch.setenv(PUBLIC + "THEME", "ocean-tide")
    monkeypatch.setenv(PUBLIC + "NOTE", "line one\nline two")
    served = ServedUI(REPO)
    app = _config_app(tmp_path)
    with caplog.at_level(logging.INFO, logger="ouroboros.server_web"):
        served.apply(app, {})
    monkeypatch.setenv(PUBLIC + "THEME", "changed after the start")  # the generation keeps the copy it took
    with TestClient(app) as client:
        answer = client.get("/api/ui/config")
    assert answer.status_code == 200 and answer.headers["cache-control"] == "no-store"
    assert answer.json() == {"THEME": "ocean-tide", "NOTE": "line one\nline two"} == served.public_config()
    assert caplog.records and "ocean-tide" not in caplog.text and "line one" not in caplog.text


def test_the_public_configuration_changes_only_with_the_next_generation(tmp_path, applied_settings):
    served = ServedUI(REPO)
    app = _config_app(tmp_path)
    assert served.public_config() == {}
    served.apply(app, {}, environ={PUBLIC + "THEME": "ocean"})
    served.public_config()["THEME"] = "a reader's copy"  # a copy never edits the generation
    assert served.public_config() == {"THEME": "ocean"}
    served.apply(app, {}, environ={"UNRELATED": "x"})  # the next start without the variable
    with TestClient(app) as client:
        assert client.get("/api/ui/config").json() == {} == served.public_config()


def test_without_a_generation_the_answer_is_an_empty_object_and_a_query_selects_nothing(tmp_path, applied_settings):
    served = ServedUI(REPO)
    bare = _config_app(tmp_path)  # before the lifespan: no ServedUI on app.state
    early = _config_app(tmp_path)
    early.state.served_ui = served  # attached, never applied
    for app in (bare, early):
        with TestClient(app) as client:
            answer = client.get("/api/ui/config")
        assert answer.status_code == 200 and answer.content == b"{}" and answer.headers["cache-control"] == "no-store"
    app = _config_app(tmp_path)
    served.apply(app, {}, environ={PUBLIC + "THEME": "ocean", "OUROBOROS_NETWORK_PASSWORD": "never-public"})
    before = sorted(tmp_path.rglob("*"))
    with TestClient(app) as client:
        asked = client.get("/api/ui/config", params={"name": "OUROBOROS_NETWORK_PASSWORD", "prefix": "OUROBOROS_"})
    assert asked.json() == {"THEME": "ocean"} and "never-public" not in asked.text
    assert sorted(tmp_path.rglob("*")) == before  # the read writes nothing


def test_a_name_or_value_that_is_not_valid_unicode_arrives_exactly(tmp_path, applied_settings):
    """A POSIX name or value keeps its undecodable bytes as surrogate escapes; Windows can hand over a lone
    surrogate. Both reach the client as JSON escapes; nothing is dropped and the answer never fails."""
    served = ServedUI(REPO)
    app = _config_app(tmp_path)
    exact = {"POSIX\udcff": "bytes \udcfe kept", "WINDOWS": "lone \ud800 half", "TEXT": "Привет"}
    served.apply(app, {}, environ={PUBLIC + name: value for name, value in exact.items()})
    with TestClient(app) as client:
        answer = client.get("/api/ui/config")
    assert answer.status_code == 200 and answer.content.isascii() and json.loads(answer.content) == exact


def test_no_stored_setting_is_projected_under_the_public_prefix(isolated_settings):
    """The public namespace is the operator's launch environment alone: no managed setting is exported
    under it, and a settings document that names such a key does not put it into the environment."""
    from ouroboros import config as cfg

    managed = {*cfg.SETTINGS_DEFAULTS, *cfg.settings_env_keys()}
    assert managed and not [key for key in managed if key.startswith(PUBLIC)]
    environ: dict = {}
    cfg.apply_settings_to_env({**cfg.SETTINGS_DEFAULTS, PUBLIC + "THEME": "from a document"}, environ=environ)
    assert environ and not [key for key in environ if key.startswith(PUBLIC)]


# --- the onboarding wizard is self-contained under /onboarding/static -----------------------

_IMPORT = re.compile(r"""(?:import\s+(?:[^'"]*?\s+from\s+)?|import\(\s*|export\s+[^'"]*?\s+from\s+)['"]([^'"]+)['"]""")


def test_the_wizard_document_and_its_module_graph_never_reach_the_selected_static_tree():
    # This source walk includes JSDoc import() references; shared wire types must not pull in chat renderers.
    template = (WEB / "onboarding_template.html").read_text(encoding="utf-8")
    references = re.findall(r"""(?:src|href)="([^"]+)"|from '([^']+)'""", template)
    urls = [a or b for a, b in references]
    assert urls and all(url.startswith("/onboarding/static/") for url in urls), urls
    pending = ["modules/onboarding_wizard.js", "modules/i18n.js", "theme.js"]
    seen: set[str] = set()
    while pending:
        rel = pending.pop()
        if rel in seen:
            continue
        seen.add(rel)
        text = (WEB / rel).read_text(encoding="utf-8")
        assert not re.search(r"""['"`]/static/""", text), f"{rel} names the selected /static tree"
        for spec in _IMPORT.findall(text):
            assert spec.startswith("."), f"{rel} imports {spec!r} by an absolute URL"
            target = (WEB / rel).parent / spec
            assert target.is_file(), f"{rel} imports a missing module {spec!r}"
            pending.append(str(target.resolve().relative_to(WEB.resolve())))
    assert len(seen) > 10, "the wizard's graph shrank unexpectedly; re-check this proof"


# --- a saved choice beats the environment; an absent key stays the environment's ------------

@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    settings_path = data_dir / "settings.json"
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir, raising=True)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path, raising=True)
    for key in cfg.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    cfg.reset_runtime_mode_baseline_for_tests()
    yield settings_path
    cfg.reset_runtime_mode_baseline_for_tests()


def _stored(settings_path: pathlib.Path) -> dict:
    return json.loads(settings_path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(("saved", "env", "effective"), [
    (None, "none", "none"),          # absent key: the operator's environment chooses
    (None, "", ""),                  # a blank environment value is no choice
    ("", "none", ""),                # an explicitly saved blank selects builtin over a stale env
    ("", "/srv/ui", ""),
    ("/srv/ui", "none", "/srv/ui"),  # a saved directory beats the environment
])
def test_a_saved_choice_blank_included_beats_the_environment(isolated_settings, monkeypatch, saved, env, effective):
    from ouroboros import config as cfg

    document = {"TOTAL_BUDGET": 5.0}
    if saved is not None:
        document["OUROBOROS_UI_DIR"] = saved
    isolated_settings.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_UI_DIR", env)
    assert cfg.load_settings()["OUROBOROS_UI_DIR"] == effective


def test_a_merged_save_never_authors_an_absent_choice_but_an_explicit_one_lands(isolated_settings, monkeypatch):
    from ouroboros import config as cfg
    from ouroboros.gateway.owner_settings import _owner_write_settings

    isolated_settings.write_text(json.dumps({"TOTAL_BUDGET": 5.0}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_UI_DIR", "none")
    merged = cfg.load_settings()
    assert merged["OUROBOROS_UI_DIR"] == "none"
    cfg.save_settings({**merged, "TOTAL_BUDGET": 6.0})  # an unrelated save of the whole merged document
    assert "OUROBOROS_UI_DIR" not in _stored(isolated_settings)
    monkeypatch.setenv("OUROBOROS_UI_DIR", "/srv/new-ui")  # the operator changes the deployment
    assert cfg.load_settings()["OUROBOROS_UI_DIR"] == "/srv/new-ui"
    _owner_write_settings({**cfg.load_settings(), "OUROBOROS_UI_DIR": ""}, authored_keys=("OUROBOROS_UI_DIR",))
    assert _stored(isolated_settings)["OUROBOROS_UI_DIR"] == ""
    assert cfg.load_settings()["OUROBOROS_UI_DIR"] == ""
    cfg.save_settings({**cfg.load_settings(), "TOTAL_BUDGET": 7.0})  # a saved blank survives later saves
    assert _stored(isolated_settings)["OUROBOROS_UI_DIR"] == ""


def test_a_writer_that_names_the_key_authors_it_even_when_it_equals_the_environment(isolated_settings, monkeypatch):
    from ouroboros import config as cfg

    isolated_settings.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_UI_DIR", "none")
    prepared = cfg.prepare_settings_for_persist({"OUROBOROS_UI_DIR": "none"}, authored_keys=("OUROBOROS_UI_DIR",))
    assert prepared["OUROBOROS_UI_DIR"] == "none"
    assert "OUROBOROS_UI_DIR" not in cfg.prepare_settings_for_persist({"OUROBOROS_UI_DIR": "none"})


def test_the_choice_is_never_projected_into_the_environment(isolated_settings, monkeypatch):
    """The launcher projects settings into its own long-lived environment before every
    server start (Restart included). An exported copy would outlive a cleared choice."""
    from ouroboros import config as cfg

    assert "OUROBOROS_UI_DIR" not in cfg.settings_env_keys()
    assert "OUROBOROS_UI_DIR" in cfg.SETTINGS_KEYS_NOT_EXPORTED_TO_ENV
    environ = {"OUROBOROS_UI_DIR": "/operator/ui"}
    cfg.apply_settings_to_env({**cfg.SETTINGS_DEFAULTS, "OUROBOROS_UI_DIR": "/saved/ui"}, environ=environ)
    assert environ["OUROBOROS_UI_DIR"] == "/operator/ui", "a projection neither stamps nor pops the key"
    environ = {}
    cfg.apply_settings_to_env({**cfg.SETTINGS_DEFAULTS, "OUROBOROS_UI_DIR": "none"}, environ=environ)
    assert "OUROBOROS_UI_DIR" not in environ


def test_a_launcher_restart_with_a_stale_environment_returns_to_builtin_after_clearing(
        isolated_settings, monkeypatch, tmp_path, custom_ui, applied_settings):
    """Directory -> builtin and none -> builtin, read the way the next server generation
    reads them: the launcher's environment still holds the old operator value."""
    from ouroboros import config as cfg

    for stale in ("none", str(custom_ui)):
        isolated_settings.write_text(json.dumps({"OUROBOROS_UI_DIR": ""}), encoding="utf-8")
        monkeypatch.setenv("OUROBOROS_UI_DIR", stale)
        served = ServedUI(REPO)
        app = _app(served, tmp_path)
        assert served.apply(app, cfg.load_settings()).source == "builtin", stale


def test_the_choice_takes_effect_at_restart(monkeypatch):
    from ouroboros.settings_scales import RESTART_REQUIRED_SETTINGS

    assert "OUROBOROS_UI_DIR" in RESTART_REQUIRED_SETTINGS


def _settings_app(monkeypatch, settings_path):
    from ouroboros.gateway import settings as settings_mod

    monkeypatch.setattr(settings_mod, "apply_runtime_provider_defaults", lambda s: (s, False, []))
    monkeypatch.setattr(settings_mod, "_start_supervisor_if_needed_for_request", lambda *_a, **_k: False)
    monkeypatch.setattr(settings_mod, "_apply_settings_to_env", lambda *_a, **_k: None)
    monkeypatch.setattr(settings_mod, "_apply_settings_save_side_effects", lambda *_a, **_k: None)
    app = Starlette(routes=[Route("/api/settings", endpoint=settings_mod.api_settings_post, methods=["POST"])])
    app.state.drive_root = settings_path.parent
    app.state.repo_dir = settings_path.parent
    return app


def test_the_settings_endpoint_keeps_an_absent_choice_absent_and_saves_an_explicit_clear(
        isolated_settings, monkeypatch, applied_settings):
    isolated_settings.write_text(json.dumps({"TOTAL_BUDGET": 5.0}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_UI_DIR", "none")
    applied_settings["OUROBOROS_UI_DIR"] = "none"  # what this generation applied from the environment
    client = TestClient(_settings_app(monkeypatch, isolated_settings))
    unrelated = client.post("/api/settings", json={"TOTAL_BUDGET": 8})
    assert unrelated.status_code == 200, unrelated.text
    assert "OUROBOROS_UI_DIR" not in _stored(isolated_settings)
    assert "OUROBOROS_UI_DIR" not in unrelated.json()["restart_state"]["restart_keys"]
    cleared = client.post("/api/settings", json={"OUROBOROS_UI_DIR": ""})
    assert cleared.status_code == 200, cleared.text
    assert _stored(isolated_settings)["OUROBOROS_UI_DIR"] == ""
    assert cleared.json()["restart_state"]["restart_keys"] == ["OUROBOROS_UI_DIR"]


@pytest.mark.parametrize("environment", [None, "", "/srv/interface"])
def test_explicit_settings_choice_equal_to_environment_or_default_is_authored(
        isolated_settings, monkeypatch, applied_settings, environment):
    from ouroboros import config as cfg

    isolated_settings.write_text(json.dumps({"TOTAL_BUDGET": 5.0}), encoding="utf-8")
    if environment is not None:
        monkeypatch.setenv("OUROBOROS_UI_DIR", environment)
    choice = environment or ""
    applied_settings["OUROBOROS_UI_DIR"] = choice
    client = TestClient(_settings_app(monkeypatch, isolated_settings))
    response = client.post("/api/settings", json={"OUROBOROS_UI_DIR": choice})
    assert response.status_code == 200, response.text
    assert _stored(isolated_settings)["OUROBOROS_UI_DIR"] == choice
    monkeypatch.setenv("OUROBOROS_UI_DIR", "/operator/changed-later")
    assert cfg.load_settings()["OUROBOROS_UI_DIR"] == choice
    unrelated = client.post("/api/settings", json={"TOTAL_BUDGET": 6.0})
    assert unrelated.status_code == 200, unrelated.text
    assert _stored(isolated_settings)["OUROBOROS_UI_DIR"] == choice


@pytest.mark.parametrize("environment", ["none", "/srv/operator-ui"])
@pytest.mark.parametrize("saved", [None, ""])
@pytest.mark.parametrize("control", ["auto-grant", "context-mode"])
def test_owner_controls_preserve_ui_choice_authorship(
        isolated_settings, monkeypatch, applied_settings, environment, saved, control):
    """The raw owner reader merges defaults, not the operator's environment."""
    from ouroboros import config as cfg
    from ouroboros.gateway import settings as settings_mod

    document = {"TOTAL_BUDGET": 5.0}
    if saved is not None:
        document["OUROBOROS_UI_DIR"] = saved
    isolated_settings.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_UI_DIR", environment)
    effective = environment if saved is None else saved
    applied_settings["OUROBOROS_UI_DIR"] = effective
    app = _settings_app(monkeypatch, isolated_settings)
    endpoint, payload = {
        "auto-grant": (settings_mod.api_owner_auto_grant, {"enabled": True}),
        "context-mode": (settings_mod.api_owner_context_mode, {"mode": "max"}),
    }[control]
    app.router.routes.append(Route(f"/api/owner/{control}", endpoint, methods=["POST"]))
    client = TestClient(app)
    response = client.post(f"/api/owner/{control}", json=payload)
    assert response.status_code == 200, response.text
    if saved is None:
        assert "OUROBOROS_UI_DIR" not in _stored(isolated_settings)
    else:
        assert _stored(isolated_settings)["OUROBOROS_UI_DIR"] == saved
    assert cfg.load_settings()["OUROBOROS_UI_DIR"] == effective
    unchanged = client.post("/api/settings", json={"TOTAL_BUDGET": 6.0})
    assert unchanged.status_code == 200, unchanged.text
    assert "OUROBOROS_UI_DIR" not in unchanged.json()["restart_state"]["restart_keys"]
