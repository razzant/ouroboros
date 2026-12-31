"""Files the desktop app puts on the person's disk (ouroboros/desktop_files.py), through the launcher's real bridge class
over a local server: a download is whole or absent, and the copy behind Open belongs to the person."""
from __future__ import annotations

import http.server
import json
import os
import pathlib
import subprocess
import threading
import time
import urllib.request

import pytest

from ouroboros import desktop_files
from ouroboros.storage import StorageCounter
from tests._desktop_bridge import native_file_api
from tests.test_loopback_http import proxied  # noqa: F401 - a fixture

DAY = 86400
REPORT = "/api/tasks/t/artifacts/report.docx"


@pytest.fixture
def shell(tmp_path, monkeypatch):
    """The bridge, the bytes its server answers with and how much of them it sends, and what the system was asked to open."""
    served = {REPORT: b"delivered" * 100}
    cut: dict[str, int] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = served.get(self.path) or json.dumps({"error": f"Path not found: {self.path}"}).encode()
            self.send_response(200 if self.path in served else 404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:cut.get(self.path, len(body))])

        def log_message(self, *_args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    opened: list[pathlib.Path] = []
    monkeypatch.setattr(desktop_files, "open_path_external", opened.append)
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: tmp_path / "home"))
    api, _digest = native_file_api(server.server_address[1], data_root=tmp_path / "data")
    try:
        yield type("Shell", (), {"api": api, "served": served, "cut": cut, "opened": opened, "data": tmp_path / "data",
                                 "downloads": tmp_path / "home" / "Downloads"})
    finally:
        server.shutdown()
        server.server_close()


def _files(root: pathlib.Path) -> dict[str, bytes]:
    return {str(path.relative_to(root)): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()} if root.is_dir() else {}


def _prune(shell, days_later: float = 8, retention: int = 7, owes: bool = True) -> tuple[int, int]:
    """The cleanup as it runs that many days from now: how many documents it removed and how many folders stand. It owes a
    pass of its own for what still has a term to wait, and none for what it found to be the person's."""
    report = desktop_files.prune_unchanged_copies(shell.data, retention, now=time.time() + days_later * DAY)
    assert ("next_due" in report) is bool(owes and report["kept"]) and report.get("next_due", time.time() + 8 * DAY) > time.time(), report
    return report["removed"], report["kept"]


def test_an_edited_copy_outlives_every_cleanup_and_opens_again_with_its_changes(shell):
    first = shell.api.open_file_with_default_app(REPORT, "report.docx")
    copy = pathlib.Path(first["path"])
    assert first == {"ok": True, "path": str(copy), "edited": False, "beside": ""} and shell.opened == [copy]
    assert copy.name == "report.docx" and copy.read_bytes() == shell.served[REPORT]
    assert copy.parent.name.startswith("report.docx-") and StorageCounter().projection(shell.data)["opened_files"] is True
    assert os.name == "nt" or copy.parent.stat().st_mode & 0o777 == 0o700, "the person's alone, as the temporary folder was"
    copy.write_bytes(b"my words")

    assert _prune(shell, days_later=400, owes=False) == (0, 1) and _files(shell.data) == {str(copy.relative_to(shell.data)): b"my words"}
    again = shell.api.open_file_with_default_app(REPORT, "report.docx")
    assert again == {"ok": True, "path": str(copy), "edited": True, "beside": ""} and copy.read_bytes() == b"my words"
    assert len(_files(shell.data)) == 1, "one copy of one document, however often it is opened"
    # Download gives the document as it was delivered; a newer one of the same name has a copy of its own.
    assert pathlib.Path(shell.api.download_file_to_downloads(REPORT, "report.docx")["path"]).read_bytes() == shell.served[REPORT]
    shell.served[REPORT] = b"second version"
    newer = pathlib.Path(shell.api.open_file_with_default_app(REPORT, "report.docx")["path"])
    assert (newer.name, newer.read_bytes(), newer != copy) == ("report.docx", b"second version", True)


def test_an_unchanged_copy_goes_a_term_after_it_was_last_opened_and_its_folder_a_term_later(shell):
    copy = pathlib.Path(shell.api.open_file_with_default_app(REPORT, "report.docx")["path"])
    assert _prune(shell, days_later=6) == (0, 1)
    os.utime(copy.parent, (time.time() - 30 * DAY,) * 2)
    shell.api.open_file_with_default_app(REPORT, "report.docx")  # opened again: its term starts again
    assert _prune(shell, days_later=6) == (0, 1) and copy.is_file()

    (copy.parent / ".DS_Store").write_bytes(b"the file manager was here")
    assert _prune(shell) == (1, 1) and not copy.exists()
    assert _prune(shell, days_later=6) == (0, 1) and copy.parent.is_dir(), "the emptied folder waits a term of its own"
    # A program that still held the document saves it now: it is the person's from here on.
    copy.write_bytes(b"typed for a week, saved today")
    assert _prune(shell, days_later=400, owes=False) == (0, 1) and copy.is_file()
    copy.unlink()
    (copy.parent.parent / ".DS_Store").write_bytes(b"Show files leads here")
    assert _prune(shell) == (0, 0) and StorageCounter().projection(shell.data)["opened_files"] is False, "with the last of them the place goes, and its row"
    assert shell.api.open_file_with_default_app(REPORT, "report.docx") == {"ok": True, "path": str(copy), "edited": False, "beside": ""}


@pytest.mark.parametrize("beside, said", [("~$report.docx", ""), (".~lock.report.docx#", ""), ("report.pages", "report.pages")])
def test_whatever_stands_beside_a_copy_keeps_it_and_is_read_once_a_term(shell, monkeypatch, beside, said):
    """An editor's lock says the document is open there; what the person saved beside it is theirs, and the next Open,
    which hands over the document itself, names it."""
    copy = pathlib.Path(shell.api.open_file_with_default_app(REPORT, "report.docx")["path"])
    (copy.parent / beside).write_bytes(b"beside")
    assert shell.api.open_file_with_default_app(REPORT, "report.docx") == {"ok": True, "path": str(copy), "edited": False, "beside": said}
    before, read, digest = _files(shell.data), [], desktop_files._digest
    monkeypatch.setattr(desktop_files, "_digest", lambda path: read.append(path) or digest(path))
    os.utime(copy.parent, (time.time() - 30 * DAY,) * 2)
    assert _prune(shell, days_later=0, owes=False) == (0, 1) and read and _files(shell.data) == before
    read.clear()
    assert _prune(shell, days_later=0) == _prune(shell, days_later=6) == (0, 1) and read == []


def test_a_document_saved_while_the_cleanup_reads_it_stays(shell, monkeypatch):
    """An editor saves by putting a new file under the old name: the bytes just read are no longer the ones there."""
    copy = pathlib.Path(shell.api.open_file_with_default_app(REPORT, "report.docx")["path"])
    digest = desktop_files._digest

    def overtaken(path):
        read = digest(path)
        (path.parent / "saving").write_bytes(b"my words")
        os.replace(path.parent / "saving", path)
        return read

    monkeypatch.setattr(desktop_files, "_digest", overtaken)
    assert _prune(shell, owes=False) == (0, 1) and copy.read_bytes() == b"my words"


def test_the_maintenance_job_clears_the_copies_nobody_changed(shell, monkeypatch):
    from ouroboros import maintenance_retirement

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(shell.data))
    shell.served["/api/tasks/t/artifacts/other.docx"] = b"other"
    edited, plain = (pathlib.Path(shell.api.open_file_with_default_app(f"/api/tasks/t/artifacts/{name}", name)["path"])
                     for name in ("report.docx", "other.docx"))
    edited.write_bytes(b"my words")
    for copy in (edited, plain):
        os.utime(copy.parent, (1, 1))
    (shell.data / "state").mkdir(exist_ok=True)
    maintenance_retirement.record_startup(shell.data, gaps=True)
    maintenance_retirement.run(shell.data, lambda: False)
    assert edited.read_bytes() == b"my words" and not plain.exists()


def test_what_cannot_be_read_or_is_not_ours_is_never_taken_for_unchanged_or_changed(shell, monkeypatch):
    copy = pathlib.Path(shell.api.open_file_with_default_app(REPORT, "report.docx")["path"])
    (shell.data / "opened_files" / "My empty folder").mkdir()
    own = shell.data / "opened_files" / "My folder-0123456789ab"
    own.mkdir()
    (own / "a.txt").write_bytes(b"mine")
    before, digest = _files(shell.data), desktop_files._digest

    def held(path):
        if path == copy:
            raise PermissionError("an editor holds the file")
        return digest(path)

    monkeypatch.setattr(desktop_files, "_digest", held)
    assert _prune(shell, owes=False) == (0, 2) and _files(shell.data) == before
    assert (shell.data / "opened_files" / "My empty folder").is_dir()
    assert shell.api.open_file_with_default_app(REPORT, "report.docx")["edited"] is False, "not known to be edited, not said to be"


@pytest.mark.parametrize("act, folder", [("open_file_with_default_app", "data"), ("download_file_to_downloads", "downloads")])
def test_a_transfer_cut_short_leaves_no_file_and_the_next_one_takes_the_name(shell, act, folder):
    shell.cut[REPORT] = 40
    answer = getattr(shell.api, act)(REPORT, "report.docx")
    assert answer["ok"] is False and "nothing was saved" in answer["error"] and shell.opened == []
    assert _files(getattr(shell, folder)) == {}
    assert StorageCounter().projection(shell.data)["opened_files"] is False, "nothing was opened: Storage has no row for it"
    shell.cut.clear()
    landed = pathlib.Path(getattr(shell.api, act)(REPORT, "report.docx")["path"])
    assert landed.name == "report.docx" and landed.read_bytes() == shell.served[REPORT]


def test_a_download_takes_the_first_free_name_and_replaces_nothing(shell):
    shell.downloads.mkdir(parents=True)
    (shell.downloads / "report.docx").write_bytes(b"theirs")
    assert shell.api.download_file_to_downloads(REPORT, "../report.docx", True)["path"] == str(shell.downloads / "report-1.docx")
    assert shell.opened == [shell.downloads / "report-1.docx"]
    assert shell.api.save_bytes_to_downloads("report.docx", "aGk=")["path"] == str(shell.downloads / "report-2.docx")
    assert _files(shell.downloads) == {"report.docx": b"theirs", "report-1.docx": shell.served[REPORT], "report-2.docx": b"hi"}
    assert shell.api.save_bytes_to_downloads("x", "not base64")["ok"] is False


def test_show_file_opens_the_folder_of_an_opened_copy_and_no_other_place(shell, tmp_path):
    copy = pathlib.Path(shell.api.open_file_with_default_app(REPORT, "report.docx")["path"])
    shell.opened.clear()
    assert shell.api.show_file(str(copy)) == {"ok": True} and shell.api.show_file() == {"ok": True}
    assert shell.opened == [copy.parent, copy.parent.parent]
    assert shell.api.open_file_with_default_app(REPORT, "..")["path"].endswith("download"), "no name is another folder's"
    shell.opened.pop()
    hidden = shell.api.open_file_with_default_app(REPORT, ".env")
    assert pathlib.Path(hidden["path"]).name == ".env" and not pathlib.Path(hidden["path"]).parent.name.startswith("."), "a folder a file manager shows"
    dotted = shell.api.open_file_with_default_app(REPORT, "..txt")
    assert pathlib.Path(dotted["path"]).parent.name.startswith("txt-")
    del shell.opened[-2:]
    gone = shell.data / "opened_files" / "gone-0123456789ab" / "gone.docx"
    for elsewhere in (tmp_path / "elsewhere", shell.data / "settings.json", copy.parent / ".." / ".." / "memory" / "x",
                      shell.data / "opened_files" / ".." / "x", gone):
        assert shell.api.show_file(str(elsewhere))["ok"] is False
    assert len(shell.opened) == 2


@pytest.mark.parametrize("answers, opened", [(1, False), ("windows", False), (0, True), (None, True)])
def test_a_file_no_program_opens_is_said_not_passed_for_opened(shell, monkeypatch, answers, opened):
    """The system's helper exits with an error when it knows no program; one that holds on has found it."""
    class Helper:
        def wait(self, timeout):
            if answers is None:
                raise subprocess.TimeoutExpired("xdg-open", timeout)
            return answers

    def windows(_path):
        raise type("WindowsError", (OSError,), {"winerror": 1155})("[WinError 1155] No application is associated with the specified file")

    monkeypatch.setattr(desktop_files, "open_path_external", windows if answers == "windows" else lambda _path: Helper())
    answer = shell.api.open_file_with_default_app(REPORT, "data.parquet")
    assert answer["ok"] is opened and (opened or answer["error"] == "no program on this computer opens data.parquet")
    folder = shell.api.show_file()
    assert folder["ok"] is opened and (opened or folder["error"] == "The folder could not be opened.")


def test_open_externally_opens_the_listed_file_itself_and_only_what_the_server_would_read(shell):
    """The page names an entry of its folder; where that folder is, and whether the entry may be read, is the server's."""
    shell.served["/api/files/read?path=Reports%2Fa+b.csv"] = json.dumps({"root_path": str(shell.data), "path": "Reports/a b.csv"}).encode()
    assert shell.api.open_listed_file("Reports/a b.csv") == {"ok": True} and shell.opened == [shell.data / "Reports" / "a b.csv"]
    refused = shell.api.open_listed_file("../../etc/passwd")
    assert refused["ok"] is False and len(shell.opened) == 1 and _files(shell.downloads) == {}
    assert refused["error"].startswith("Path not found: "), "the server's own sentence, not its status number"


def test_a_proxy_named_by_the_environment_never_stands_before_the_apps_own_server(proxied, shell, monkeypatch):  # noqa: F811
    monkeypatch.setattr(urllib.request, "_opener", None)  # `urlopen` keeps the first one it made, proxies and all
    assert pathlib.Path(shell.api.open_file_with_default_app(REPORT, "report.docx")["path"]).read_bytes() == shell.served[REPORT]
    assert proxied == []


@pytest.mark.parametrize("url", ["http://127.0.0.1:1/api/files/download?path=a", "https://127.0.0.1/api/files/download",
                                 "http://example.com/api/files/download", "/api/settings", "/api/tasks"])
def test_the_bridge_asks_only_the_local_server_for_files(shell, url):
    for act in (shell.api.open_file_with_default_app, shell.api.download_file_to_downloads):
        assert act(url, "a.txt")["ok"] is False
    assert _files(shell.data) == {} and _files(shell.downloads) == {} and shell.opened == []
