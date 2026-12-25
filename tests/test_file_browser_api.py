"""Tests for the extracted file browser API."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from io import BytesIO

import pytest
from starlette.applications import Starlette
from starlette.datastructures import UploadFile
from starlette.testclient import TestClient

import ouroboros.gateway.files as file_browser_api


def _make_client(root: pathlib.Path, monkeypatch: pytest.MonkeyPatch, host: str = "testclient") -> TestClient:
    monkeypatch.setenv("OUROBOROS_FILE_BROWSER_DEFAULT", str(root))
    return TestClient(Starlette(routes=file_browser_api.file_browser_routes()), client=(host, 50000))


def test_network_requests_require_explicit_file_root(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OUROBOROS_FILE_BROWSER_DEFAULT", raising=False)

    with TestClient(Starlette(routes=file_browser_api.file_browser_routes())) as client:
        response = client.get("/api/files/list")

    assert response.status_code == 400
    assert "OUROBOROS_FILE_BROWSER_DEFAULT" in response.json()["error"]


def test_files_still_refuses_settings_key_and_named_policy_by_file_identity(tmp_path, monkeypatch):
    from ouroboros import config
    from ouroboros.deployment_policy import POLICY_ENV
    from ouroboros.settings_launch_inputs import launch_binding_key_path

    document = tmp_path / "custom-settings.json"
    key = launch_binding_key_path(document)
    policy = tmp_path / "custom-policy.json"
    key.parent.mkdir()
    monkeypatch.setattr(config, "SETTINGS_PATH", document)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setenv(POLICY_ENV, str(policy))
    with _make_client(tmp_path, monkeypatch) as client:
        for which, target in enumerate((document, key, policy)):
            target.write_text("original", encoding="utf-8")
            alias = tmp_path / f"alias-{which}.txt"
            alias.hardlink_to(target)
            for path in (target.relative_to(tmp_path).as_posix(), alias.name):
                assert client.post("/api/files/write", json={"path": path, "content": "changed"}).status_code == 403
                assert client.get("/api/files/download", params={"path": path}).status_code == 403
            assert target.read_text(encoding="utf-8") == "original"


def test_a_folder_lists_its_own_entries_before_hidden_ones_and_sorts_before_the_cap(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    """Owner decision 27.11.2026: Files opens on the folder's own entries, its hidden (dot) ones after them. The host
    sorts before it cuts the list, so a home full of dot folders still lists Desktop and Documents."""
    root = tmp_path / "root"
    root.mkdir()
    for name in (".cache", ".config", "Documents", "desktop"):
        (root / name).mkdir()
    for name in (".zshrc", "notes.txt", ".env", "Readme.md"):
        (root / name).write_text("x", encoding="utf-8")
    (root / "Documents" / "inner").mkdir()

    with _make_client(root, monkeypatch) as client:
        listing = client.get("/api/files/list?path=.").json()
        # Folders before files within each group, by name without case.
        assert [entry["name"] for entry in listing["entries"]] == [
            "desktop", "Documents", "notes.txt", "Readme.md", ".cache", ".config", ".env", ".zshrc"]
        assert listing["truncated"] is False and listing["parent_path"] == "."
        monkeypatch.setattr(file_browser_api, "_FILE_BROWSER_MAX_DIR_ENTRIES", 3)
        capped = client.get("/api/files/list?path=.").json()
        assert [entry["name"] for entry in capped["entries"]] == ["desktop", "Documents", "notes.txt"], \
            "the cap cuts hidden entries first, never the folder's own"
        assert capped["truncated"] is True
        # A folder's way up: its parent, or the root for a folder in the root.
        assert client.get("/api/files/list?path=Documents/inner").json()["parent_path"] == "Documents"
        assert client.get("/api/files/list?path=Documents").json()["parent_path"] == "."


def test_the_filter_is_matched_before_the_cap_so_a_hidden_folder_past_it_is_found(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    """Hidden entries come last (owner decision 27.11.2026, #4372 item 2: they are not lost, they are at the end), so in
    a folder longer than the list the cap cuts them first; the browser's filter is matched before that cap, so a hidden
    folder past it is found by its name, and the answer says which filter it matched."""
    root = tmp_path / "root"
    root.mkdir()
    for name in ("Desktop", "Documents", "Projects", ".assets"):
        (root / name).mkdir()
    (root / "notes.txt").write_text("x", encoding="utf-8")
    monkeypatch.setattr(file_browser_api, "_FILE_BROWSER_MAX_DIR_ENTRIES", 3)

    with _make_client(root, monkeypatch) as client:
        whole = client.get("/api/files/list?path=.").json()
        assert [entry["name"] for entry in whole["entries"]] == ["Desktop", "Documents", "Projects"]
        assert whole["truncated"] is True and whole["filter"] == "", "past the cap the hidden folder is not listed"
        found = client.get("/api/files/list", params={"path": ".", "filter": " .ASS "}).json()
        assert [entry["name"] for entry in found["entries"]] == [".assets"], "matched by name, case aside, before the cap"
        assert found["truncated"] is False and found["filter"] == ".ass"
        narrowed = client.get("/api/files/list", params={"path": ".", "filter": "doc"}).json()
        assert [entry["name"] for entry in narrowed["entries"]] == ["Documents"], "only the names holding the filter"
        assert client.get("/api/files/list", params={"path": ".", "filter": "nothing"}).json()["entries"] == []


def test_external_symlink_file_is_listed_but_not_accessible(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (root / "inside.txt").write_text("ok", encoding="utf-8")

    escape = root / "escape.txt"
    try:
        escape.symlink_to(outside)
    except OSError:
        pytest.skip("Symlink creation is not available in this test environment.")

    with _make_client(root, monkeypatch) as client:
        list_response = client.get("/api/files/list?path=.")
        assert list_response.status_code == 200
        entries = {entry["name"]: entry for entry in list_response.json()["entries"]}
        names = list(entries)
        assert "inside.txt" in names
        assert "escape.txt" in names
        assert entries["escape.txt"]["is_symlink"] is True

        # v6.26.0 containment contract: a symlink RESOLVING outside the root is
        # listed (the link itself lives in-root) but cannot be read, written,
        # or deleted through the API — that was a root escape.
        read_response = client.get("/api/files/read?path=escape.txt")
        assert read_response.status_code == 400
        assert "escapes file browser root" in read_response.json()["error"]

        write_response = client.post(
            "/api/files/write",
            json={"path": "escape.txt", "content": "changed"},
        )
        assert write_response.status_code == 400
        assert outside.read_text(encoding="utf-8") == "secret"

        delete_response = client.post("/api/files/delete", json={"path": "escape.txt"})
        assert delete_response.status_code == 400
        assert escape.is_symlink()
        assert outside.exists()


def test_external_symlink_dir_mutations_are_blocked(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    root = tmp_path / "root"
    root.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    copy_dir = root / "copies"
    copy_dir.mkdir()

    external_dir = root / "external-dir"
    try:
        external_dir.symlink_to(outside_dir, target_is_directory=True)
    except OSError:
        pytest.skip("Symlink creation is not available in this test environment.")

    outside_file = outside_dir / "note.txt"
    outside_file.write_text("hello", encoding="utf-8")
    external_file = root / "external-file.txt"
    try:
        external_file.symlink_to(outside_file)
    except OSError:
        pytest.skip("Symlink creation is not available in this test environment.")

    with _make_client(root, monkeypatch) as client:
        # v6.26.0 containment contract: mutations THROUGH an out-of-root
        # symlink are blocked (they were a root escape).
        mkdir_response = client.post(
            "/api/files/mkdir",
            json={"path": "external-dir", "name": "child"},
        )
        assert mkdir_response.status_code == 400
        assert not (outside_dir / "child").exists()

        copy_response = client.post(
            "/api/files/transfer",
            json={
                "source_path": "external-file.txt",
                "destination_dir": "copies",
                "mode": "copy",
            },
        )
        assert copy_response.status_code == 400
        assert not (copy_dir / "external-file.txt").exists()

    class _Client:
        host = "testclient"

    class _UploadRequest:
        client = _Client()

        async def form(self):
            return {
                "path": "external-dir",
                "file": UploadFile(filename="uploaded.txt", file=BytesIO(b"payload")),
            }

    upload_response = asyncio.run(file_browser_api.api_files_upload(_UploadRequest()))
    assert upload_response.status_code == 400
    assert not (outside_dir / "uploaded.txt").exists()


def test_root_delete_is_rejected_and_image_url_is_encoded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
):
    root = tmp_path / "root"
    root.mkdir()
    image_path = root / "hello world.png"
    image_path.write_bytes(b"png")

    with _make_client(root, monkeypatch) as client:
        delete_response = client.post("/api/files/delete", json={"path": "."})
        assert delete_response.status_code == 400
        assert "configured root directory" in delete_response.json()["error"].lower()

        read_response = client.get("/api/files/read?path=hello%20world.png")
        assert read_response.status_code == 200
        assert "hello%20world.png" in read_response.json()["content_url"]


def test_upload_limit_returns_413(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path):
    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_FILE_BROWSER_DEFAULT", str(root))
    monkeypatch.setattr(file_browser_api, "_FILE_BROWSER_MAX_UPLOAD_BYTES", 1 << 20)

    class _Client:
        host = "testclient"

    class _Request:
        client = _Client()

        async def form(self):
            return {
                "path": ".",
                "file": UploadFile(filename="big.txt", file=BytesIO(b"1" * (1 << 20) + b"2")),
            }

    response = asyncio.run(file_browser_api.api_files_upload(_Request()))

    assert response.status_code == 413
    payload = json.loads(response.body.decode("utf-8"))
    assert payload["error"] == "The file is larger than 1 MB." and not list(root.iterdir())


# --- A copy takes its name when it is whole ---------------------------------------------------------------------------

@pytest.fixture
def to_copy(tmp_path):
    """A folder of three files, a file beside it and an empty place for their copies; and what a whole copy holds."""
    (tmp_path / "big").mkdir(), (tmp_path / "to").mkdir()
    for name in "abc":
        (tmp_path / "big" / name).write_bytes(name.encode())
    (tmp_path / "one.txt").write_bytes(b"one")
    yield {"big": None, "big/a": b"a", "big/b": b"b", "big/c": b"c"}
    _locks(0, tmp_path, *tmp_path.rglob("*"))


def _locks(flag: int, *entries: pathlib.Path) -> None:
    """What the Finder of a Mac calls locked. A copy of it is locked too; no other system has the like."""
    for entry in entries if hasattr(os, "chflags") else ():
        os.chflags(entry, flag, follow_symlinks=False)


def _copy(client: TestClient, name: str = "big"):
    return client.post("/api/files/transfer", json={"source_path": name, "destination_dir": "to", "mode": "copy"})


def test_a_program_closed_in_the_middle_of_a_copy_leaves_no_half_that_looks_whole(monkeypatch, tmp_path, to_copy):
    """It ends with ``os._exit``, which runs no cleanup: the half stays, but not under the folder's name, and the next copy
    into that folder removes it, locked files too. What another living program is copying there stays."""
    _locks(stat.UF_IMMUTABLE, *(tmp_path / "big").iterdir())
    script = ("import os, pathlib, sys\nfrom ouroboros.gateway import files\ncopied, real = [], files.store.copy_file_bytes\n"
              "files.store.copy_file_bytes = lambda *ends: os._exit(9) if copied else copied.append(real(*ends))\n"
              "files._copy_path(*map(pathlib.Path, sys.argv[1:]))\n")
    closed = subprocess.run([sys.executable, "-c", script, str(tmp_path / "big"), str(tmp_path / "to" / "big")],
                            cwd=pathlib.Path(file_browser_api.__file__).parents[2], timeout=120)
    [left] = (tmp_path / "to").iterdir()
    assert closed.returncode == 9 and left.name.startswith(".big.") and len(list(left.iterdir())) == 1
    pid = file_browser_api._COPYING.fullmatch(left.name)[1]
    theirs = left.with_name(left.name.replace(f".{pid}.", f".{os.getppid()}."))
    theirs.mkdir()
    assert _copy(_make_client(tmp_path, monkeypatch)).status_code == 200
    assert _snapshot(tmp_path / "to") == {theirs.name: None, **to_copy}


def _unreadable(root, monkeypatch):
    (root / "big" / "b").chmod(0)


def _kept(root, monkeypatch):  # Windows, while some program reads in the folder
    monkeypatch.setattr(file_browser_api, "publish_new", lambda *_, **__: (_ for _ in ()).throw(PermissionError(13, "in use")))


def _locked(root, monkeypatch):
    _locks(stat.UF_IMMUTABLE, root / "big" / "a", root / "big")


@pytest.mark.parametrize("trouble, status, lost", [
    pytest.param(_unreadable, 500, {"big/b"}, marks=pytest.mark.skipif(
        os.name == "nt" or not os.getuid(), reason="needs a file its owner cannot read")),
    (_kept, 200, set()),
    (_locked, 200, set()),
])
def test_a_copy_that_cannot_take_its_name_at_the_end_is_made_as_ever(monkeypatch, tmp_path, to_copy, trouble, status, lost):
    """What can be copied stands, the error names the person's own paths, and nothing is left under a hidden name."""
    trouble(tmp_path, monkeypatch)
    answer = _copy(_make_client(tmp_path, monkeypatch))
    assert answer.status_code == status, answer.text
    assert not lost or (str(tmp_path / "to" / "big" / "b") in answer.json()["error"] and ".tmp." not in answer.text)
    assert _snapshot(tmp_path / "to") == {name: held for name, held in to_copy.items() if name not in lost}


@pytest.mark.parametrize("refused", [False, True], ids=["renamed", "never renamed"])
@pytest.mark.parametrize("name", ["big", "one.txt"])
def test_a_name_taken_while_the_copy_was_under_way_stays_whoevers_took_it(monkeypatch, tmp_path, to_copy, name, refused):
    (tmp_path / "one.txt").chmod(0o444)  # Windows removes no copy of a read-only file until it is told to
    copy_file_bytes = file_browser_api.store.copy_file_bytes

    def meanwhile(*ends):
        (tmp_path / "to" / name).write_bytes(b"theirs")
        return copy_file_bytes(*ends)

    monkeypatch.setattr(file_browser_api.store, "copy_file_bytes", meanwhile)
    if refused:
        _kept(tmp_path, monkeypatch)
    answer = _copy(_make_client(tmp_path, monkeypatch), name)
    assert (answer.status_code, answer.json()["code"], answer.json()["name"]) == (409, "path_already_exists", name)
    assert _snapshot(tmp_path / "to") == {name: b"theirs"}


def test_a_read_only_file_is_copied_read_only_and_once(monkeypatch, tmp_path, to_copy):
    (tmp_path / "one.txt").chmod(0o444)
    assert _copy(_make_client(tmp_path, monkeypatch), "one.txt").status_code == 200
    assert _snapshot(tmp_path / "to") == {"one.txt": b"one"} and not (tmp_path / "to" / "one.txt").stat().st_mode & 0o222


# --- The target exists: one 409 for mkdir, transfer and upload (CLIENT_CONTRACT §10) ----------------------------------

# Names a person gave, as they can stand on any disk: other scripts, braces and the client's placeholders, an ampersand, a
# regex replacement pattern, the page's own delimiter. (Markup only ever reaches the client in a synthetic body.)
_COLLIDING_NAMES = ["report.pdf", "Отчёт {detail} {name} & $& $1", "Папка {n} › Files"]
_LEGACY = {"mkdir": "Path already exists: {}", "copy": "Path already exists: {}", "move": "Path already exists: {}",
           "upload": "File already exists: {}"}


def _snapshot(root: pathlib.Path) -> dict[str, bytes | None]:
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.is_file() else None) for p in sorted(root.rglob("*"))}


def _collide(client: TestClient, root: pathlib.Path, action: str, name: str) -> tuple[object, dict[str, bytes | None], dict[str, bytes | None]]:
    """Make `name` exist where the action lands, run the action, and return its answer with the tree before and after."""
    here = root / "here"
    here.mkdir(exist_ok=True)
    (here / name).write_bytes(b"theirs")
    if action in {"copy", "move"}:
        (root / "src").mkdir(exist_ok=True)
        (root / "src" / name).write_bytes(b"mine")
    before = _snapshot(root)
    if action == "mkdir":
        response = client.post("/api/files/mkdir", json={"path": "here", "name": name})
    elif action == "upload":
        response = client.post("/api/files/upload", data={"path": "here"}, files={"file": (name, b"mine")})
    else:
        response = client.post("/api/files/transfer", json={"source_path": f"src/{name}", "destination_dir": "here", "mode": action})
    return response, before, _snapshot(root)


@pytest.mark.parametrize("action", ["mkdir", "copy", "move", "upload"])
@pytest.mark.parametrize("name", _COLLIDING_NAMES)
def test_an_existing_target_answers_409_with_its_code_and_name_beside_the_legacy_sentence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path, action: str, name: str
):
    root = tmp_path / "root"
    root.mkdir()
    response, before, after = _collide(_make_client(root, monkeypatch), root, action, name)

    assert response.status_code == 409
    assert response.headers["content-type"] == "application/json"
    # Additive: the sentence older clients read is byte for byte the one this route always sent.
    assert response.json() == {"error": _LEGACY[action].format(name), "code": "path_already_exists", "name": name}
    assert file_browser_api.PATH_ALREADY_EXISTS == "path_already_exists"
    # Nothing moved: not the target, not the source, no temporary file left by an upload.
    assert after == before


def test_an_upload_takes_only_a_name_still_free_when_its_bytes_have_arrived(monkeypatch, tmp_path):
    """Another program takes the name while the bytes arrive, and a neighbour is called what the staging file was once
    called: the first to land keeps its own bytes whole, the upload is refused like any taken name, nothing else moves."""
    (tmp_path / ".x.bin.uploading").write_bytes(b"a neighbour's")
    monkeypatch.setenv("OUROBOROS_FILE_BROWSER_DEFAULT", str(tmp_path))

    class _Overtaken(BytesIO):
        def read(self, size: int = -1) -> bytes:
            chunk = super().read(size)
            if not chunk:  # every byte is in, nothing published yet
                (tmp_path / "x.bin").write_bytes(b"first" * 9)
            return chunk

    class _Request:
        client = type("_Client", (), {"host": "testclient"})()

        async def form(self):
            return {"path": ".", "file": UploadFile(filename="x.bin", file=_Overtaken(b"second"))}

    late = asyncio.run(file_browser_api.api_files_upload(_Request()))
    assert late.status_code == 409 and json.loads(late.body)["code"] == "path_already_exists"
    assert _snapshot(tmp_path) == {".x.bin.uploading": b"a neighbour's", "x.bin": b"first" * 9}


@pytest.mark.parametrize("answer", ["neither a hard link (ENOTSUP) nor an exclusive rename (ENOTSUP)", errno.EPERM, errno.EACCES])
def test_an_upload_still_lands_on_a_volume_without_links_or_an_exclusive_rename(monkeypatch, tmp_path, answer):
    """A Mac's exFAT stick, network mounts and shared storage refuse both, each in its own words: the file lands by a
    plain rename over a free name, and a name taken before or while its bytes arrived is refused there too."""
    from ouroboros import platform_file_rename

    def refused(_staged, target):
        if target.name == "late.txt":
            target.write_bytes(b"theirs")
        if isinstance(answer, str):
            return answer
        raise platform_file_rename.LinkRefused(answer, "refused", str(target)) if answer == errno.EPERM else OSError(answer, "refused")

    monkeypatch.setattr(platform_file_rename, "publish_exclusive", refused)
    client = _make_client(tmp_path, monkeypatch)
    for name, expected in (("a.txt", 200), ("a.txt", 409), ("late.txt", 409)):
        assert client.post("/api/files/upload", data={"path": "."}, files={"file": (name, b"mine")}).status_code == expected
    assert _snapshot(tmp_path) == {"a.txt": b"mine", "late.txt": b"theirs"}


def test_an_uploads_name_field_carries_the_name_a_browser_cannot_spell(monkeypatch, tmp_path):
    """Browsers write a double quote in a file part's name as %22; ``name`` beside it is the name as it is."""
    client = _make_client(tmp_path, monkeypatch)
    sent = {"data": {"path": ".", "name": "say \u00abhi\u00bb 100%.txt"}, "files": {"file": ("say %22hi%22 100%.txt", b"x")}}
    assert client.post("/api/files/upload", **sent).json()["name"] == "say \u00abhi\u00bb 100%.txt"
    # A line break or another control sign would make a name no later request can say: it lands as a space.
    for name in ("Invoice\r\nMarch.pdf", "Invoice\x02March.pdf"):
        assert client.post("/api/files/upload", data={"path": ".", "name": name}, files={"file": ("x", b"x")}).json()["name"] == "Invoice March.pdf"
        (tmp_path / "Invoice March.pdf").unlink()


@pytest.mark.skipif(os.name == "nt", reason="a Windows name holds no line break")
def test_a_folder_with_a_line_break_in_a_name_is_listed_and_the_entry_reached(monkeypatch, tmp_path):
    (tmp_path / "two\nlines.txt").write_text("x", encoding="utf-8")
    client = _make_client(tmp_path, monkeypatch)
    [entry] = client.get("/api/files/list").json()["entries"]
    assert client.get("/api/files/read", params={"path": entry["path"]}).json()["content"] == "x"
    assert client.post("/api/files/delete", json={"path": entry["path"], "type": "file"}).status_code == 200


# --- An entry is the one that was listed, and its bytes stay its own ---------------------------------------------------

@pytest.mark.skipif(os.name == "nt", reason="a Windows name holds neither an edge space nor a backslash")
@pytest.mark.parametrize("name, neighbour", [("notes.txt ", "notes.txt"), (" notes.txt", "notes.txt"), ("one\\two", "one/two")])
def test_every_action_reaches_the_entry_as_it_was_listed_never_its_neighbour(monkeypatch, tmp_path, name, neighbour):
    root = tmp_path / "root"
    (root / "to").mkdir(parents=True)
    (root / neighbour).parent.mkdir(exist_ok=True)
    (root / neighbour).write_text("theirs", encoding="utf-8")
    (root / name).write_text("chosen", encoding="utf-8")
    client = _make_client(root, monkeypatch)
    path = next(entry["path"] for entry in client.get("/api/files/list").json()["entries"] if entry["name"] == name)

    assert client.get("/api/files/read", params={"path": path}).json()["content"] == "chosen"
    assert client.get("/api/files/download", params={"path": path}).content == b"chosen"
    assert client.post("/api/files/write", json={"path": path, "content": "edited"}).json()["path"] == path
    assert client.post("/api/files/transfer", json={"source_path": path, "destination_dir": "to"}).json()["name"] == name
    assert client.post("/api/files/delete", json={"path": path}).json() == {"ok": True, "path": path, "type": "file"}
    assert not (root / name).exists() and (root / "to" / name).read_text(encoding="utf-8") == "edited"
    assert (root / neighbour).read_text(encoding="utf-8") == "theirs", "the neighbour was never touched"


def test_a_configured_folder_that_is_gone_is_said_and_never_replaced_by_home(monkeypatch, tmp_path):
    """A disk unplugged after its folder was listed: the same relative path in the home folder is another file. Without
    a configured folder a request from this machine still opens home."""
    home, disk = tmp_path / "home", tmp_path / "disk"
    for folder in (home, disk):
        (folder / "Docs").mkdir(parents=True)
        (folder / "Docs" / "a.txt").write_text(folder.name, encoding="utf-8")
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))
    client = _make_client(disk, monkeypatch, host="127.0.0.1")
    assert client.get("/api/files/list").json()["root_path"] == str(disk.resolve())
    disk.rename(tmp_path / "unplugged")

    for answer in (client.get("/api/files/list"), client.get("/api/files/read", params={"path": "Docs/a.txt"}),
                   client.post("/api/files/write", json={"path": "Docs/a.txt", "content": "x"}),
                   client.post("/api/files/delete", json={"path": "Docs"})):
        assert answer.status_code == 400 and str(disk.resolve()) in answer.json()["error"]
    assert file_browser_api.download_url_for_local_file(home / "Docs" / "a.txt") == ""
    assert (home / "Docs" / "a.txt").read_text(encoding="utf-8") == "home"
    monkeypatch.delenv("OUROBOROS_FILE_BROWSER_DEFAULT")
    assert client.get("/api/files/list").json()["root_path"] == str(home.resolve())


@pytest.mark.skipif(os.name == "nt", reason="making a link needs a right on Windows")
def test_a_link_that_leads_nowhere_is_deleted_like_the_entry_it_is(monkeypatch, tmp_path):
    (tmp_path / "old").symlink_to(tmp_path / "gone")
    client = _make_client(tmp_path, monkeypatch)
    [entry] = client.get("/api/files/list").json()["entries"]
    (tmp_path / "Work").mkdir()
    (tmp_path / "Work" / "old").write_text("x", encoding="utf-8")
    taken = [client.post("/api/files/upload", data={"path": "."}, files={"file": ("old", b"x")})]
    taken += [client.post("/api/files/transfer", json={"source_path": "Work/old", "destination_dir": ".", "mode": mode}) for mode in ("copy", "move")]
    taken.append(client.post("/api/files/mkdir", json={"path": ".", "name": "old"}))
    assert [answer.status_code for answer in taken] == [409] * 4 and (tmp_path / "old").is_symlink(), "its name is taken"
    assert client.post("/api/files/delete", json={"path": entry["path"], "type": "symlink"}).json()["type"] == "symlink"
    assert _snapshot(tmp_path) == {"Work": None, "Work/old": b"x"} and not os.path.lexists(tmp_path / "old")
    # A client that writes there with `create` gets its file in the link's place, and no folder it did not name.
    (tmp_path / "old").symlink_to(tmp_path / "nowhere" / "x")
    assert client.post("/api/files/write", json={"path": "old", "content": "new", "create": True}).status_code == 200
    assert _snapshot(tmp_path) == {"Work": None, "Work/old": b"x", "old": b"new"} and not (tmp_path / "old").is_symlink()
    (tmp_path / "old").unlink(), (tmp_path / "Work" / "old").rename(tmp_path / "Work" / "a.txt")
    # Of a link to a folder only the link goes, whether its client calls it a link or, as the list does, a folder.
    for shown in ("symlink", "dir", None):
        (tmp_path / "link").symlink_to(tmp_path / "Work")
        assert client.post("/api/files/delete", json={"path": "link", "type": shown}).json()["type"] == "symlink"
    assert _snapshot(tmp_path) == {"Work": None, "Work/a.txt": b"x"}
    assert client.post("/api/files/delete", json={"path": "old"}).status_code == 404


def test_a_file_confirmed_for_deletion_never_takes_a_folder_that_stands_there_by_now(monkeypatch, tmp_path):
    """The list is minutes old and the file, or the link, is a folder by now: what the person agreed to delete is not there.
    A client that does not say what it saw is served as before."""
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.txt").write_text("x", encoding="utf-8")
    client, before = _make_client(tmp_path, monkeypatch), _snapshot(tmp_path)
    for shown in ("file", "symlink"):
        refused = client.post("/api/files/delete", json={"path": "notes", "type": shown})
        assert refused.status_code == 409 and "Nothing was deleted" in refused.json()["error"] and _snapshot(tmp_path) == before
    assert client.post("/api/files/delete", json={"path": "notes/a.txt", "type": "file"}).status_code == 200
    assert client.post("/api/files/delete", json={"path": "notes"}).json()["type"] == "dir"


@pytest.mark.parametrize("name, raw, read_only", [
    ("old.csv", "имя;город\r\nИван;Орёл\r\n".encode("cp1251"), ["encoding"]),
    ("late.log", b"x" * 5000 + b"\xe9", ["encoding"]),
    ("wide.txt", b"a\x00b\x00", ["encoding"]),
    ("big.txt", b"x" * (256 * 1024 + 1), ["size"]),
    ("big old.txt", b"\xe9" + b"x" * (256 * 1024), ["size", "encoding"]),
    # Read whole and exactly: a mark at the start, a sign that is itself the replacement sign, every kind of line break.
    ("bom.txt", "\ufeffа\r\nб\nв\rг \ufffd".encode("utf-8"), []),
    # A letter that straddles the 4096th byte of a file with an unlisted extension is still a letter.
    ("journal.log", "x".encode() + "я".encode("utf-8") * 3000, []),
], ids=lambda value: value if isinstance(value, str) else "-")  # Windows takes no test whose name is as long as these bytes
def test_a_text_is_offered_for_editing_only_when_it_is_the_files_own(monkeypatch, tmp_path, name, raw, read_only):
    (tmp_path / name).write_bytes(raw)
    data = _make_client(tmp_path, monkeypatch).get("/api/files/read", params={"path": name}).json()
    assert data["is_text"] is True and data["read_only"] == read_only
    assert data["truncated"] is bool(read_only), "a client that reads only this keeps from saving it too"
    if not read_only:
        assert data["content"].encode("utf-8") == raw


def test_a_save_that_cannot_replace_a_read_only_file_leaves_nothing_beside_it(monkeypatch, tmp_path):
    """Windows neither replaces nor deletes a read-only file: the staging file, which took the mode, must go all the same."""
    from ouroboros import utils
    (tmp_path / "a.txt").write_text("old", encoding="utf-8")
    (tmp_path / "a.txt").chmod(0o444)
    unlink = pathlib.Path.unlink

    def as_windows(path, *args, **kwargs):
        if not path.stat().st_mode & stat.S_IWUSR:
            raise PermissionError(errno.EACCES, "Access is denied", str(path))
        return unlink(path, *args, **kwargs)

    def refused(*_args, **_kwargs):
        raise PermissionError(errno.EACCES, "Access is denied")

    client = _make_client(tmp_path, monkeypatch)
    monkeypatch.setattr(utils, "replace_atomic", refused)
    monkeypatch.setattr(pathlib.Path, "unlink", as_windows)
    assert client.post("/api/files/write", json={"path": "a.txt", "content": "new"}).status_code == 500
    monkeypatch.undo()
    assert _snapshot(tmp_path) == {"a.txt": b"old"}
    (tmp_path / "a.txt").chmod(0o644)


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes and links")
def test_a_save_writes_the_text_as_sent_and_keeps_the_files_mode_owner_and_link(monkeypatch, tmp_path):
    """The neighbour is what an earlier core staged its Save in: another file's name, never written or removed. The owner
    is given back by the one user who can, a container's root over a person's folder; a member of the file's group, refused
    that, still leaves the file to the group."""
    text, long = "#!/bin/sh\r\necho 'два\nслова'\n", "a name nearly as long as a disk allows " * 6 + ".txt"
    modes = {"run.sh": 0o755, "private.txt": 0o600, long: 0o640}
    for name, mode in modes.items():
        (tmp_path / name).write_text("old", encoding="utf-8")
        (tmp_path / name).chmod(mode)
    (tmp_path / "link.sh").symlink_to(tmp_path / "run.sh")
    (tmp_path / ".private.txt.editing").write_text("a neighbour's", encoding="utf-8")
    given, owned = [], [(tmp_path / name).stat() for name in modes]

    def give(_path, uid, gid):
        given.append((uid, gid))
        if uid != -1:
            raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "chown", give)
    client = _make_client(tmp_path, monkeypatch)
    for name in ("link.sh", "private.txt", long):
        assert client.post("/api/files/write", json={"path": name, "content": text}).json()["size"] == len(text.encode("utf-8"))
    assert (tmp_path / "link.sh").is_symlink() and given == [pair for file in owned for pair in ((-1, file.st_gid), (file.st_uid, -1))]
    assert {name: ((tmp_path / name).read_bytes(), stat.S_IMODE((tmp_path / name).stat().st_mode)) for name in modes} == {
        name: (text.encode("utf-8"), mode) for name, mode in modes.items()}
    assert (tmp_path / ".private.txt.editing").read_text(encoding="utf-8") == "a neighbour's"
    assert sorted(os.listdir(tmp_path)) == sorted([".private.txt.editing", "link.sh", *modes]), "nothing left, nothing taken"


def test_a_save_replaces_only_the_text_it_began_from(monkeypatch, tmp_path):
    """``expected`` is the text a client read. A file that someone else saved meanwhile stays as it is, however long it is
    and wherever the change stands in it; the same save sent again, its answer lost, finds its own text and is done."""
    client, path = _make_client(tmp_path, monkeypatch), tmp_path / "january.csv"
    table, long = '\ufeffid;note\r\n1;"two\nlines"\r\n', "a row\n" * 100_000

    def save(content, **sent):
        return client.post("/api/files/write", json={"path": "january.csv", "content": content, **sent})

    for began in (table, long, ""):
        path.write_bytes(began.encode("utf-8"))
        assert [save("mine", expected=began).status_code for _ in range(2)] == [200, 200] and path.read_bytes() == b"mine"
    for began, stands in ((table, "saved in Excel"), (table, table.replace("\r\n", "\n")), (long, long[:-4] + "cow\n"), (long, long + "x"), ("", "x")):
        path.write_bytes(stands.encode("utf-8"))
        refused = save("mine", expected=began)
        assert (refused.status_code, refused.json()["code"], refused.json()["name"]) == (409, "file_changed", "january.csv")
        assert path.read_bytes() == stands.encode("utf-8")
    assert save("mine").status_code == 200 and path.read_bytes() == b"mine", "without it a write replaces what is there"
    # Windows refuses the rename while a program holds the file, and that program may save it before it lets go.
    replace, tries = os.replace, []

    def held(staged, place):
        tries.append(place)
        if len(tries) == 1:
            path.write_bytes(b"saved in Excel")
            raise PermissionError(errno.EACCES, "in use")
        replace(staged, place)

    monkeypatch.setattr(os, "replace", held)
    assert save("mine again", expected="mine").status_code == 409 and _snapshot(tmp_path) == {"january.csv": b"saved in Excel"}
    assert save("mine again").status_code == 200 and path.read_bytes() == b"mine again"
    path.unlink()
    assert save("mine", expected="mine").status_code == 404 and not path.exists(), "a file gone meanwhile is not made anew"


def test_no_files_route_touches_the_disk_on_the_servers_loop(monkeypatch, tmp_path):
    """Every window, Telegram and a page's Panic share that loop; a lost network drive never answers it."""
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    looked, resolve = [], file_browser_api._resolve_target
    monkeypatch.setattr(file_browser_api, "_resolve_target",
                        lambda *asked: looked.append(asyncio._get_running_loop() is not None) or resolve(*asked))
    client = _make_client(tmp_path, monkeypatch)
    answers = [client.get(f"/api/files/{way}", params={"path": path}).status_code
               for way, path in (("list", "docs"), ("read", "a.txt"), ("content", "a.txt"), ("download", "a.txt"))]
    answers += [client.post(f"/api/files/{way}", json=sent).status_code for way, sent in (
        ("write", {"path": "a.txt", "content": "b"}), ("mkdir", {"name": "new"}),
        ("transfer", {"source_path": "a.txt", "destination_dir": "docs"}), ("delete", {"path": "a.txt"}))]
    answers.append(client.post("/api/files/upload", files={"file": ("c.txt", b"c")}).status_code)
    assert answers == [200] * 9 == [200] * len(file_browser_api.file_browser_routes())
    assert looked and not any(looked)


def test_while_a_big_folder_is_deleted_reads_go_on_and_a_change_waits_its_turn(monkeypatch, tmp_path):
    """As on the one loop, where nothing overlapped: a save beside a deletion, or two moves to one name, would lose a file."""
    project, began, answered = tmp_path / "old project", threading.Event(), threading.Event()
    project.mkdir()
    (project / "a.js").write_text("a", encoding="utf-8")
    remove = shutil.rmtree

    def many_files(path):
        began.set()
        assert answered.wait(20), "the server stood still until the folder was gone"
        remove(path)

    monkeypatch.setattr(shutil, "rmtree", many_files)
    with _make_client(tmp_path, monkeypatch) as client, ThreadPoolExecutor(2) as others:
        deleting = others.submit(client.post, "/api/files/delete", json={"path": "old project", "type": "dir"})
        assert began.wait(20)
        saving = others.submit(client.post, "/api/files/write", json={"path": "old project/a.js", "content": "b"})
        assert wait([saving], timeout=0.5).not_done
        assert client.get("/api/files/read", params={"path": "old project/a.js"}).json()["content"] == "a"
        answered.set()
        assert (deleting.result(20).status_code, saving.result(20).status_code, project.exists()) == (200, 404, False)
