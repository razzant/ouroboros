"""Peer state files: owner-only writes and the Files exclusion.

``state/peer_links.json`` and ``state/server_port.bindings.json`` are written so that only this account may read or
replace them. Files never lists, reads, serves or writes them, the folders ``state/peer_links``, ``state/peer_tls`` and
``state/peer`` with everything in them, the Windows hosting state (``state/win_hosting.json``, its trusted passkeys
``state/win_hosting_passkeys.json``, copies set aside as unreadable, ``state/win_hosting_stage``), the siblings their writers stage beside them, or another spelling of any
of them (a link to it, another case, a hard link). A client about to trust the recorded server port reads it through
``server_process.read_verified_service_binding``.
"""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import stat
import struct
import subprocess
import sys

import pytest

LINK = "0123456789abcdef"
HELD = "fictional-peer-state"


def _sid(authority: int, *subs: int) -> bytes:
    return bytes([1, len(subs)]) + authority.to_bytes(6, "big") + b"".join(s.to_bytes(4, "little") for s in subs)


def _acl(*entries: tuple[int, int, bytes]) -> bytes:  # (ACE type, access mask, SID) as Windows lays them out
    body = b"".join(struct.pack("<BBHI", kind, 0, 8 + len(sid), mask) + sid for kind, mask, sid in entries)
    return struct.pack("<BBHHH", 2, 0, 8 + len(body), len(entries), 0) + body


USER, OTHER = _sid(5, 21, 11, 22, 33, 1104), _sid(5, 21, 11, 22, 33, 1105)
OWNER_ONLY = _acl((0, 0x1F01FF, _sid(3, 4)))  # D:P(A;;FA;;;OW), what restrict_to_owner writes
WIDER = _acl((0, 0x1F01FF, _sid(3, 4)), (0, 0x120089, _sid(1, 0)))  # Everyone may also read


def _peer_state(data: pathlib.Path) -> dict[str, pathlib.Path]:
    """A data root holding every kind of protected peer state, each file holding ``HELD``, beside ordinary state
    (``other.json``, ``notes.txt``) and an ordinary folder ``notes``."""
    state = data / "state"
    made = {
        "registry": state / "peer_links.json",
        "bindings": state / "server_port.bindings.json",
        "registry landing": state / ".peer_links.json.tmp.1.2.abcd1234",
        "registry lock": state / "peer_links.json.lock",
        "registry editing": state / ".peer_links.json.editing",
        "registry uploading": state / ".peer_links.json.uploading",
        "bindings landing": state / ".server_port.bindings.json.tmp.7.8.0000beef",
        "bindings lock": state / "server_port.bindings.json.lock",
        "key": state / "peer_links" / LINK / "token.json",
        "receipt": state / "peer_links" / LINK / "replies" / ("0" * 64 + ".json"),
        "link note": state / "peer_links" / LINK / "note.txt",
        "door key": state / "peer_tls" / "door.pem",
        "descriptor": state / "peer" / f"l-{LINK}.json",
        "channel descriptor": state / f"c-{LINK}.json",
    }
    for path in made.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"held": HELD}), encoding="utf-8")
    (state / "other.json").write_text("{}", encoding="utf-8")
    (state / "notes.txt").write_text("ordinary", encoding="utf-8")
    (data / "notes").mkdir()
    (data / "notes" / "plain.txt").write_text("ordinary", encoding="utf-8")
    return made


def _link(alias: pathlib.Path, target: pathlib.Path) -> bool:
    """A symlink ``alias`` -> ``target`` where this platform and account may make one."""
    try:
        alias.symlink_to(target, target_is_directory=target.is_dir())
    except (OSError, NotImplementedError):
        return False
    return True


@contextlib.contextmanager
def _files(tmp_path: pathlib.Path, data: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """The Files routes over ``tmp_path`` with ``data`` as this installation's data root."""
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    import ouroboros.gateway.files as files
    from ouroboros import config

    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setenv("OUROBOROS_FILE_BROWSER_DEFAULT", str(tmp_path))
    with TestClient(Starlette(routes=files.file_browser_routes())) as client:
        yield client


def test_files_lists_no_peer_state(tmp_path, monkeypatch):
    """No protected file, staging sibling or folder is listed, nothing inside such a folder, and no link to one,
    also when the listing goes through a link; ordinary state and folders stay listed."""
    data = tmp_path / "data"
    _peer_state(data)
    linked = all([_link(data / "notes" / "to-registry", data / "state" / "peer_links.json"),
                  _link(data / "notes" / "to-links", data / "state" / "peer_links"),
                  _link(data / "notes" / "to-state", data / "state")])
    with _files(tmp_path, data, monkeypatch) as client:
        def names(rel: str) -> list[str]:
            answer = client.get("/api/files/list", params={"path": rel})
            assert answer.status_code == 200 and HELD not in answer.text, (rel, answer.text)
            return sorted(row["name"] for row in answer.json()["entries"])

        assert names("data/state") == ["notes.txt", "other.json"]
        for folder in ("peer_links", f"peer_links/{LINK}", f"peer_links/{LINK}/replies", "peer_tls", "peer"):
            assert names(f"data/state/{folder}") == [], folder
        if linked:
            assert names("data/notes") == ["plain.txt", "to-state"]
            assert names("data/notes/to-state") == ["notes.txt", "other.json"]
            assert names("data/notes/to-links") == [] and names(f"data/notes/to-links/{LINK}") == []


def test_files_refuses_every_route_on_peer_state(tmp_path, monkeypatch):
    """Read, download, content, write, delete, copy and move all refuse each protected file and folder, under every
    spelling; nothing protected changes."""
    data = tmp_path / "data"
    made = _peer_state(data)
    files = [path.relative_to(tmp_path).as_posix() for path in made.values()]
    if _link(data / "notes" / "to-registry", made["registry"]):
        files.append("data/notes/to-registry")
    if (data / "STATE").exists():  # a case-insensitive disk: another spelling of the same file
        files.append("data/STATE/PEER_LINKS.JSON")
    folders = ["data/state/peer_links", f"data/state/peer_links/{LINK}", "data/state/peer_tls", "data/state/peer"]
    if _link(data / "notes" / "to-links", data / "state" / "peer_links"):
        folders.append("data/notes/to-links")
    with _files(tmp_path, data, monkeypatch) as client:
        for rel in files:
            for route in ("/api/files/read", "/api/files/download", "/api/files/content"):
                answer = client.get(route, params={"path": rel})
                assert answer.status_code == 403 and HELD not in answer.text, (route, rel, answer.status_code)
            written = client.post("/api/files/write", json={"path": rel, "content": "changed"})
            assert written.status_code == 403, (rel, written.status_code)
        for rel in files + folders:
            assert client.post("/api/files/delete", json={"path": rel}).status_code == 403, rel
            for mode in ("copy", "move"):
                moved = client.post("/api/files/transfer",
                                    json={"source_path": rel, "destination_dir": "data/notes", "mode": mode})
                assert moved.status_code == 403, (mode, rel, moved.status_code)
    for path in made.values():
        assert json.loads(path.read_text(encoding="utf-8")) == {"held": HELD}, path
    assert sorted(path.name for path in (data / "notes").iterdir() if not path.is_symlink()) == ["plain.txt"]


@pytest.mark.parametrize("held", ["peer_links.json", "server_port.bindings.json", ".peer_links.json.tmp.1.2.abcd1234",
                                  f"c-{LINK}.json", "peer_tls/door.pem", f"peer/l-{LINK}.json"])
def test_files_refuses_to_delete_or_move_a_folder_holding_peer_state(tmp_path, monkeypatch, held):
    """A folder is refused as a whole while anything protected is inside it, however deep."""
    data = tmp_path / "data"
    (data / "state" / held).parent.mkdir(parents=True)
    (data / "state" / held).write_text(json.dumps({"held": HELD}), encoding="utf-8")
    (tmp_path / "elsewhere").mkdir()
    with _files(tmp_path, data, monkeypatch) as client:
        for rel in ("data/state", "data"):
            assert client.post("/api/files/delete", json={"path": rel}).status_code == 403, rel
            for mode in ("copy", "move"):
                moved = client.post("/api/files/transfer",
                                    json={"source_path": rel, "destination_dir": "elsewhere", "mode": mode})
                assert moved.status_code == 403, (mode, rel, moved.status_code)
    assert (data / "state" / held).exists() and not any((tmp_path / "elsewhere").iterdir())


def test_files_creates_no_peer_state(tmp_path, monkeypatch):
    """No write, new folder, upload or transfer lands where protected peer state would be, though none is there yet,
    in any case; ordinary new state still lands."""
    data = tmp_path / "data"
    state = data / "state"
    (state / "peer_links" / LINK).mkdir(parents=True)
    (data / "notes" / "peer_tls").mkdir(parents=True)
    for name in ("plain.txt", "server_port.bindings.json"):
        (data / "notes" / name).write_text("ordinary", encoding="utf-8")
    with _files(tmp_path, data, monkeypatch) as client:
        for rel in ("data/state/peer_links.json", "data/state/server_port.bindings.json", "data/state/PEER_LINKS.JSON",
                    "data/state/.peer_links.json.editing", f"data/state/c-{LINK}.json", "data/state/peer_tls/door.pem",
                    f"data/state/peer_links/{LINK}/token.json", f"data/state/peer_links/{LINK}/note.txt"):
            created = client.post("/api/files/write", json={"path": rel, "content": "new", "create": True})
            assert created.status_code == 403, (rel, created.status_code)
        for folder, name in (("data/state", "peer_tls"), ("data/state", "peer"), ("data/state", "PEER_TLS"),
                             ("data/state", "peer_links.json"), (f"data/state/peer_links/{LINK}", "replies")):
            made = client.post("/api/files/mkdir", json={"path": folder, "name": name})
            assert made.status_code == 403, (folder, name, made.status_code)
        for folder, name in (("data/state", "peer_links.json"), ("data/state", "server_port.bindings.json"),
                             ("data/state", "door.pem"), ("data/state", "token.json"), ("data/state", "c-1.json"),
                             (f"data/state/peer_links/{LINK}", "note.txt")):
            sent = client.post("/api/files/upload", data={"path": folder}, files={"file": (name, b"new")})
            assert sent.status_code == 403, (folder, name, sent.status_code)
        for source, folder in (("data/notes/server_port.bindings.json", "data/state"),
                               ("data/notes/plain.txt", f"data/state/peer_links/{LINK}"),
                               ("data/notes/peer_tls", "data/state")):
            for mode in ("copy", "move"):
                moved = client.post("/api/files/transfer",
                                    json={"source_path": source, "destination_dir": folder, "mode": mode})
                assert moved.status_code == 403, (source, folder, mode, moved.status_code)
        assert client.post("/api/files/write", json={"path": "data/state/ordinary.txt", "content": "new",
                                                      "create": True}).status_code == 200
        assert client.post("/api/files/mkdir", json={"path": "data/state", "name": "ordinary"}).status_code == 200
        assert client.post("/api/files/upload", data={"path": "data/state"},
                           files={"file": ("uploaded.txt", b"new")}).status_code == 200
    assert sorted(path.name for path in state.iterdir()) == ["ordinary", "ordinary.txt", "peer_links", "uploaded.txt"]
    assert not any((state / "peer_links" / LINK).iterdir())


def test_peer_state_is_recognised_by_both_predicates(tmp_path):
    """``may_be_secret_file`` (names only) marks every protected item a candidate and ``is_secret_file`` confirms it,
    existing or not, in any case, by a link, a hard link, or a ``state`` or protected folder that is itself a link;
    the same names outside ``state`` or deeper in it than its own files, and ordinary state, are not protected."""
    from ouroboros.peer_link_store import is_secret_file, may_be_secret_file

    data = tmp_path / "data"
    made, state = _peer_state(data), data / "state"
    for path in made.values():
        assert may_be_secret_file(path) and is_secret_file(path, data), path
    for name in ("peer_links", "peer_tls", "peer", "PEER_TLS", "PEER_LINKS.JSON", ".Server_Port.Bindings.JSON.tmp.1",
                 "door.pem.lock", f".c-{LINK}.json.uploading", "token.json", "door.pem", ".peer_links.json.tmp.1",
                 "peer_links.json.lock", f"peer_links/{LINK}/token.json", "peer_tls/door.pem"):
        assert may_be_secret_file(state / name) and is_secret_file(state / name, data), name
    for folder in ("peer_links", "peer_tls", "peer"):
        assert is_secret_file(state / folder / "new" / "deeper.txt", data), folder
    for ordinary in (state / "other.json", state / "notes.txt", state / "peer_links.json.bak", data / "peer_links.json",
                     data / "notes" / "peer_links.json", data / "notes" / "peer" / "x.txt", data / "notes"):
        assert not is_secret_file(ordinary, data), ordinary
    for deeper in ("skills/x/token.json", "somewhere/door.pem", f"projects/p/c-{LINK}.json",
                   "skills/x/.token.json.tmp.1", "somewhere/peer_links.json",
                   "somewhere/server_port.bindings.json.lock", "skills/peer_tls/door.pem"):
        assert not is_secret_file(state / deeper, data), f"a file of that name below state is not peer state: {deeper}"
    assert not may_be_secret_file(state / "other.json") and not may_be_secret_file(data / "notes" / "plain.txt")
    assert may_be_secret_file(data / "notes" / "plain.txt", state / "peer_links" / LINK), "listed through a link"
    os.link(made["registry"], data / "notes" / "registry-copy")
    os.link(made["bindings"], data / "notes" / "bindings-copy")
    for copy in ("registry-copy", "bindings-copy"):
        assert is_secret_file(data / "notes" / copy, data), copy
    if _link(state / "token.json", data / "notes" / "plain.txt"):
        assert is_secret_file(state / "token.json", data), "a link in a peer state file's place, judged as given"
    if _link(data / "notes" / "to-links", state / "peer_links"):
        assert is_secret_file(data / "notes" / "to-links" / LINK / "note.txt", data)
        assert is_secret_file(data / "notes" / "to-links" / "new.txt", data)
    real = tmp_path / "elsewhere"
    (real / "state" / "peer_links" / LINK).mkdir(parents=True)
    (real / "links").mkdir()
    moved = tmp_path / "moved"
    (moved / "state").mkdir(parents=True)
    if _link(tmp_path / "linked-data", real) and _link(moved / "state" / "peer_links", real / "links"):
        relocated = tmp_path / "linked-data"  # its state folder is real/state, reached through a link
        assert is_secret_file(real / "state" / "peer_links.json", relocated)
        assert is_secret_file(real / "state" / "peer_links" / LINK / "note.txt", relocated)
        assert is_secret_file(real / "links" / LINK / "note.txt", moved), "a protected folder that is a link"
        assert not is_secret_file(real / "notes.txt", moved)


def _hosting_state(data: pathlib.Path) -> dict[str, pathlib.Path]:
    """The Windows hosting state: its state file, its list of trusted passkeys, copies set aside as unreadable, the
    writers' landing files and an elevated step's stage folder, each file holding ``HELD``, beside ordinary state."""
    state = data / "state"
    made = {
        "hosting state": state / "win_hosting.json",
        "set aside": state / "win_hosting.json.unreadable-1796700000000000000",
        "state landing": state / ".win_hosting.json.tmp.1.2.abcd1234",
        "passkey list": state / "win_hosting_passkeys.json",
        "passkey landing": state / ".win_hosting_passkeys.json.tmp.1.2.abcd1234",
        "passkey set aside": state / "win_hosting_passkeys.json.unreadable-1796700000000000000",
        "stage result": state / "win_hosting_stage" / "op-1" / "result.json",
        "stage params": state / "win_hosting_stage" / "op-1" / "params.json",
        "stage script": state / "win_hosting_stage" / "op-1" / "script.ps1",
    }
    for path in made.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"held": HELD}), encoding="utf-8")
    (state / "other.json").write_text("{}", encoding="utf-8")
    (data / "notes").mkdir()
    (data / "notes" / "plain.txt").write_text("ordinary", encoding="utf-8")
    return made


def test_files_never_reach_windows_hosting_state(tmp_path, monkeypatch):
    """The hosting state file, its set-aside copies and the stage folder are protected on every Files route: not
    listed, read, written, created, uploaded, copied, moved or deleted; nothing in them changes."""
    data = tmp_path / "data"
    made = _hosting_state(data)
    files = [path.relative_to(tmp_path).as_posix() for path in made.values()]
    folders = ["data/state/win_hosting_stage", "data/state/win_hosting_stage/op-1"]
    with _files(tmp_path, data, monkeypatch) as client:
        def names(rel: str) -> list[str]:
            answer = client.get("/api/files/list", params={"path": rel})
            assert answer.status_code == 200 and HELD not in answer.text, (rel, answer.text)
            return sorted(row["name"] for row in answer.json()["entries"])

        assert names("data/state") == ["other.json"]
        for folder in folders:
            assert names(folder) == [], folder
        for rel in files:
            for route in ("/api/files/read", "/api/files/download", "/api/files/content"):
                answer = client.get(route, params={"path": rel})
                assert answer.status_code == 403 and HELD not in answer.text, (route, rel, answer.status_code)
            assert client.post("/api/files/write", json={"path": rel, "content": "changed"}).status_code == 403, rel
        for rel in files + folders:
            assert client.post("/api/files/delete", json={"path": rel}).status_code == 403, rel
            for mode in ("copy", "move"):
                moved = client.post("/api/files/transfer",
                                    json={"source_path": rel, "destination_dir": "data/notes", "mode": mode})
                assert moved.status_code == 403, (mode, rel, moved.status_code)
        for rel in ("data/state/win_hosting.json.unreadable-5", "data/state/win_hosting_stage/op-2/result.json",
                    "data/state/.win_hosting_passkeys.json.editing", "data/state/WIN_HOSTING_PASSKEYS.JSON"):
            created = client.post("/api/files/write", json={"path": rel, "content": "new", "create": True})
            assert created.status_code == 403, (rel, created.status_code)
        for folder, name in (("data/state", "win_hosting.json"), ("data/state", "win_hosting.json.unreadable-7"),
                             ("data/state", "win_hosting_passkeys.json"), ("data/state", "Win_Hosting_Passkeys.JSON"),
                             ("data/state/win_hosting_stage/op-1", "result.json")):
            sent = client.post("/api/files/upload", data={"path": folder}, files={"file": (name, b"new")})
            assert sent.status_code == 403, (folder, name, sent.status_code)
        assert client.post("/api/files/mkdir", json={"path": "data/state/win_hosting_stage",
                                                      "name": "op-3"}).status_code == 403
        for mode in ("copy", "move"):
            moved = client.post("/api/files/transfer", json={"source_path": "data/notes/plain.txt", "mode": mode,
                                                             "destination_dir": "data/state/win_hosting_stage/op-1"})
            assert moved.status_code == 403, (mode, moved.status_code)
    for path in made.values():
        assert json.loads(path.read_text(encoding="utf-8")) == {"held": HELD}, path
    assert sorted(path.name for path in (data / "state" / "win_hosting_stage" / "op-1").iterdir()) == [
        "params.json", "result.json", "script.ps1"]


def test_hosting_state_is_recognised_by_both_predicates(tmp_path):
    """The hosting state file and its passkey list (with hard links of them, in any case, and their writers' and
    Files' staging siblings), a copy set aside with a numeric suffix and anything in the stage folder are protected; another suffix, the same names elsewhere and ordinary state are not."""
    from ouroboros.peer_link_store import is_secret_file, may_be_secret_file

    data = tmp_path / "data"
    made, state = _hosting_state(data), data / "state"
    for path in made.values():
        assert may_be_secret_file(path) and is_secret_file(path, data), path
    for name in ("WIN_HOSTING.JSON", "win_hosting.json.unreadable-12", "win_hosting_stage/new/result.json",
                 "win_hosting_stage", "win_hosting.json.lock", "Win_Hosting_Passkeys.Json",
                 "win_hosting_passkeys.json.lock", ".win_hosting_passkeys.json.uploading",
                 ".win_hosting_passkeys.json.editing", "win_hosting_passkeys.json.unreadable-3"):
        assert may_be_secret_file(state / name) and is_secret_file(state / name, data), name
    for ordinary in (state / "win_hosting.json.unreadable-x", state / "win_hosting.json.bak",
                     data / "win_hosting.json", state / "skills" / "x" / "win_hosting.json",
                     state / "win_hosting_passkeys.json.bak", data / "win_hosting_passkeys.json"):
        assert not is_secret_file(ordinary, data), ordinary
    os.link(made["hosting state"], data / "notes" / "hosting-copy")
    assert is_secret_file(data / "notes" / "hosting-copy", data)
    os.link(made["passkey list"], data / "notes" / "passkeys-copy")
    assert is_secret_file(data / "notes" / "passkeys-copy", data), "the passkey list under another name"
    assert is_secret_file(data / "state" / ".." / "state" / "win_hosting_passkeys.json", data), "another path spelling"


def test_identity_proves_nothing_on_a_disk_without_file_ids(tmp_path, monkeypatch):
    """A file system that reports no file id (``st_ino`` 0, as some Windows volumes do) gives every file the same
    identity: an ordinary file is then not taken for peer state, and peer state is still known by its name."""
    from ouroboros import peer_link_store

    data = tmp_path / "data"
    made = _peer_state(data)
    real_stat = os.stat

    def without_ids(path, *args, **kwargs):
        found = real_stat(path, *args, **kwargs)
        return os.stat_result((found.st_mode, 0, found.st_dev, found.st_nlink, found.st_uid, found.st_gid,
                               found.st_size, int(found.st_atime), int(found.st_mtime), int(found.st_ctime)))

    monkeypatch.setattr(peer_link_store.os, "stat", without_ids)
    for ordinary in (data / "state" / "other.json", data / "state" / "notes.txt", data / "notes" / "plain.txt"):
        assert not peer_link_store.is_secret_file(ordinary, data), ordinary
    for name in ("registry", "bindings", "key", "door key", "channel descriptor"):
        assert peer_link_store.is_secret_file(made[name], data), name


def test_files_serves_a_file_below_state_named_like_peer_state(tmp_path, monkeypatch):
    """Peer state file names count directly in ``state`` only: a skill's or a project's own file of such a name deeper
    in it is listed, read and written like any file, while the peer state beside it stays refused."""
    data = tmp_path / "data"
    _peer_state(data)
    names = sorted(("token.json", "door.pem", f"c-{LINK}.json", "peer_links.json"))
    for folder in ("skills/x", "projects/p"):
        (data / "state" / folder).mkdir(parents=True)
        for name in names:
            (data / "state" / folder / name).write_text("ordinary", encoding="utf-8")
    with _files(tmp_path, data, monkeypatch) as client:
        for folder in ("skills/x", "projects/p"):
            listed = client.get("/api/files/list", params={"path": f"data/state/{folder}"}).json()
            assert sorted(row["name"] for row in listed["entries"]) == names, folder
            for name in names:
                rel = f"data/state/{folder}/{name}"
                read = client.get("/api/files/read", params={"path": rel})
                assert read.status_code == 200 and "ordinary" in read.text, (rel, read.status_code)
                assert client.post("/api/files/write", json={"path": rel, "content": "changed"}).status_code == 200
        for rel in ("data/state/peer_links.json", "data/state/peer_tls/door.pem",
                    f"data/state/peer_links/{LINK}/token.json"):
            assert client.get("/api/files/read", params={"path": rel}).status_code == 403, rel


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes; the Windows DACL is checked live below")
def test_link_registry_is_written_owner_only(tmp_path):
    """Every write of the registry leaves it readable by this account alone, one an earlier version wrote readable
    by others included."""
    from ouroboros import peer_link_store

    registry = peer_link_store.registry_path(tmp_path)
    peer_link_store.update_registry(tmp_path, lambda document: None)
    assert stat.S_IMODE(registry.stat().st_mode) == 0o600
    registry.chmod(0o644)
    peer_link_store.update_registry(tmp_path, lambda document: document["invites"].clear())
    assert stat.S_IMODE(registry.stat().st_mode) == 0o600
    assert peer_link_store.read_registry(tmp_path)["revision"] == 2
    registry.write_text("[]", encoding="utf-8")
    with pytest.raises(peer_link_store.PeerLinkError) as unreadable:
        peer_link_store.update_registry(tmp_path, lambda document: None)
    assert unreadable.value.code == "peer_links_unreadable" and registry.read_text(encoding="utf-8") == "[]"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes; the Windows DACL is checked live below")
def test_service_bindings_record_is_written_owner_only(tmp_path):
    """Recording and retiring a binding leave the record readable by this account alone, one an earlier version
    wrote readable by others included; the other services' bindings stay."""
    from ouroboros import server_process

    path = tmp_path / "state" / "server_port.bindings.json"
    main = server_process.record_service_binding(tmp_path, "main", "127.0.0.1", 3000, pid=os.getpid())
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.chmod(0o644)
    model = server_process.record_service_binding(tmp_path, "local_model", "127.0.0.1", 3001, pid=os.getpid())
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    path.chmod(0o644)
    server_process.clear_service_binding(tmp_path, "local_model", model)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert server_process.read_service_bindings(tmp_path) == {"main": main}


@pytest.mark.skipif(sys.platform != "win32", reason="the owner-only DACL exists on Windows only")
def test_live_registry_and_bindings_record_are_owner_only_on_windows(tmp_path):
    from ouroboros import peer_link_store, server_process
    from ouroboros.platform_layer import windows_tcp_owner

    peer_link_store.update_registry(tmp_path, lambda document: None)
    server_process.record_service_binding(tmp_path, "main", "127.0.0.1", 3000, pid=os.getpid())
    for path in (peer_link_store.registry_path(tmp_path), tmp_path / "state" / "server_port.bindings.json"):
        with open(path, "rb") as handle:
            windows_tcp_owner.verify_windows_private_handle(handle.fileno())


def test_verified_service_binding_is_a_live_regular_record(tmp_path):
    """The binding a client may trust is the recorded one of a live process; no record, no binding for the service,
    a link in the record's place, a malformed record or a binding whose process ended is the CLI's unreachable
    server."""
    from ouroboros import server_process
    from ouroboros.cli import ConnectionCLIError
    from ouroboros.process_custody import process_fingerprint

    path = tmp_path / "state" / "server_port.bindings.json"
    with pytest.raises(ConnectionCLIError):
        server_process.read_verified_service_binding(tmp_path)
    main = server_process.record_service_binding(tmp_path, "main", "127.0.0.1", 3000, pid=os.getpid())
    assert server_process.read_verified_service_binding(tmp_path) == main
    with pytest.raises(ConnectionCLIError):
        server_process.read_verified_service_binding(tmp_path, "host_service")
    ended = int(subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True,
                               text=True, check=True, timeout=60).stdout)
    # The process identity the platform records: Windows names its creation time, POSIX its birth (QUAL-18).
    another = ({"creation_time": "another-start"} if main["fingerprint"].get("source") == "windows_creation_time"
               else process_fingerprint(os.getppid()))
    for record in ({"main": {**main, "pid": ended}},
                   {"main": {**main, "fingerprint": {**main["fingerprint"], **another}}}):
        path.write_text(json.dumps(record), encoding="utf-8")
        with pytest.raises(ConnectionCLIError):
            server_process.read_verified_service_binding(tmp_path)
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConnectionCLIError):
        server_process.read_verified_service_binding(tmp_path)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps({"main": main}), encoding="utf-8")
    path.unlink()
    if _link(path, elsewhere):
        with pytest.raises(ConnectionCLIError):
            server_process.read_verified_service_binding(tmp_path)


def test_verified_service_binding_on_windows_reads_only_a_private_record(tmp_path, monkeypatch):
    """On Windows the record is read only from a handle whose owner is this account and whose DACL lets no other
    account in; a record failing either, or whose security cannot be read, is refused. The Win32 security reads are
    recorded here and the process check is the POSIX test's above; the live Windows tests run the native ones."""
    from ouroboros import platform_layer, server_process
    from ouroboros.cli import ConnectionCLIError

    main = server_process.record_service_binding(tmp_path, "main", "127.0.0.1", 3000, pid=os.getpid())
    tcp, security = platform_layer.windows_tcp_owner, {"read": (USER, OWNER_ONLY)}

    def read_security(fd: int) -> tuple:
        if security["read"] is None:
            raise OSError("GetSecurityInfo failed with Win32 error 6")
        return security["read"]

    monkeypatch.setattr(server_process, "service_binding_is_live", lambda binding: binding == main)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(tcp, "_current_account_sids", lambda: {USER}, raising=False)
    monkeypatch.setattr(tcp, "_handle_security", read_security, raising=False)
    assert server_process.read_verified_service_binding(tmp_path) == main
    for refused in ((OTHER, OWNER_ONLY), (USER, WIDER), (USER, None), None):
        security["read"] = refused
        with pytest.raises(ConnectionCLIError):
            server_process.read_verified_service_binding(tmp_path)


@pytest.mark.skipif(sys.platform != "win32", reason="the recorded creation time is a Windows process fact")
def test_live_verified_service_binding_checks_the_creation_time(tmp_path):
    from ouroboros import server_process
    from ouroboros.cli import ConnectionCLIError
    from ouroboros.utils import write_owner_only_bytes

    main = server_process.record_service_binding(tmp_path, "main", "127.0.0.1", 3000, pid=os.getpid())
    assert main["fingerprint"]["source"] == "windows_creation_time"
    assert server_process.read_verified_service_binding(tmp_path) == main
    path = tmp_path / "state" / "server_port.bindings.json"
    other = {**main, "fingerprint": {**main["fingerprint"], "creation_time": "1"}}
    write_owner_only_bytes(path, json.dumps({"main": other}).encode("utf-8"))
    with pytest.raises(ConnectionCLIError):
        server_process.read_verified_service_binding(tmp_path)


def test_redactor_masks_every_invitation_version(monkeypatch):
    """Invitations of versions 1, 2 and 3 are masked by the first pass alone, and by the projection that keeps
    text."""
    from ouroboros import observability, utils
    from ouroboros.redaction import redact_projection

    invitations = [f"ouroboros-invite:{version}:ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for version in (1, 2, 3)]
    for invitation in invitations:
        kept = str(redact_projection({"note": f"paste this at the other one: {invitation}"}).value)
        assert invitation not in kept and "ABCDEFGHIJKLMNOPQRSTUVWXYZ" not in kept, kept
    monkeypatch.setattr(observability, "redact_projection",
                        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("projection unavailable")))
    for invitation in invitations:
        masked = utils.sanitize_tool_result_for_log(f"created invitation {invitation} for the other one")
        assert invitation not in masked and "***REDACTED***" in masked, masked
