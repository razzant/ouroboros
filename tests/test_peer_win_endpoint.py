"""Windows opener channel descriptor and its pre-first-byte verified transports (``peer_win_endpoint``).

The Win32 calls (owner-only DACL, kernel TCP table) are replaced by recorders here so the descriptor
rules and the "nothing is sent to an unproven port" guarantee are exercised on every platform;
``test_platform_tcp_owner`` covers the live Win32 side on Windows.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import socket
import struct
import threading

import httpx
import pytest

from ouroboros import peer_channel, peer_win_endpoint, platform_layer
from ouroboros.peer_link_store import PeerLinkError
from ouroboros.peer_win_endpoint import WindowsChannelEndpoint

LINK = "link_win_desc"
BIRTH = "win-filetime:1337"


def _sid(authority: int, *subs: int) -> bytes:
    return bytes([1, len(subs)]) + authority.to_bytes(6, "big") + b"".join(s.to_bytes(4, "little") for s in subs)


def _acl(*entries: tuple[int, int, bytes]) -> bytes:  # (ACE type, access mask, SID) as Windows lays them out
    body = b"".join(struct.pack("<BBHI", kind, 0, 8 + len(sid), mask) + sid for kind, mask, sid in entries)
    return struct.pack("<BBHHH", 2, 0, 8 + len(body), len(entries), 0) + body


USER, OTHER = _sid(5, 21, 11, 22, 33, 1104), _sid(5, 21, 11, 22, 33, 1105)
OWNER_ONLY = _acl((0, 0x1F01FF, _sid(3, 4)))  # D:P(A;;FA;;;OW), what restrict_to_owner writes


@pytest.fixture()
def win_state(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """A data root whose owner-only checks and process identities are recorded, not Win32. ``births[pid]``: that
    process runs with this start time (``None``: it runs, its start time cannot be read); absent: no such process."""
    root = tmp_path / "data"
    root.mkdir()
    births: dict[int, str | None] = {}
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "ensure_windows_owner_only_dir",
                        lambda path, **_k: (pathlib.Path(path).mkdir(parents=True, exist_ok=True), pathlib.Path(path))[1])
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_owner_is_current_account", lambda path: True)
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_current_account_sids", lambda: {USER}, raising=False)
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_handle_security", lambda fd: (USER, OWNER_ONLY),
                        raising=False)
    monkeypatch.setattr(platform_layer, "restrict_to_owner", lambda path: None, raising=False)
    monkeypatch.setattr(platform_layer, "process_start_time", lambda pid: births.get(pid) or "")
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda pid: pid not in births)
    return root, births


def _endpoint(port: int = 50101, pid: int = 4242, session: str = "0000000000a1") -> WindowsChannelEndpoint:
    return WindowsChannelEndpoint(LINK, session, session, port, pid, BIRTH)


def test_descriptor_is_published_atomically_and_live_only_while_its_ssh_runs(win_state) -> None:
    root, births = win_state
    path = peer_win_endpoint.write_descriptor(root, _endpoint())
    assert path.name == f"l-{peer_channel.link_tag(LINK)}.json"
    assert json.loads(path.read_text(encoding="utf-8"))["generation"] == "0000000000a1"
    assert [entry.name for entry in path.parent.iterdir()] == [path.name]  # no temporary left behind
    assert peer_win_endpoint.read_descriptor(root, LINK) == _endpoint()
    assert peer_win_endpoint.live_endpoint(root, LINK) is None  # pid 4242 has no birth: not running
    births[4242] = BIRTH
    assert peer_win_endpoint.live_endpoint(root, LINK) == _endpoint()
    births[4242] = "win-filetime:reused-pid"
    assert peer_win_endpoint.live_endpoint(root, LINK) is None


@pytest.mark.parametrize("field,value", [("generation", "0000000000b2"), ("host", "0.0.0.0"), ("port", 0),
                                         ("ssh_pid", -1), ("ssh_birth", ""), ("version", 2), ("link_id", "other")])
def test_malformed_descriptors_are_absent(win_state, field: str, value) -> None:
    root, _ = win_state
    path = peer_win_endpoint.write_descriptor(root, _endpoint())
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw[field] = value
    path.write_text(json.dumps(raw), encoding="utf-8")
    assert peer_win_endpoint.read_descriptor(root, LINK) is None


def test_removal_is_guarded_by_generation_and_sweep_keeps_live_ones(win_state) -> None:
    root, births = win_state
    peer_win_endpoint.write_descriptor(root, _endpoint(session="0000000000a2"))
    assert peer_win_endpoint.remove_descriptor(root, LINK, generation="0000000000a1") is False  # a later rise owns it
    assert peer_win_endpoint.read_descriptor(root, LINK) is not None
    assert peer_win_endpoint.remove_descriptor(root, LINK, generation="0000000000a2") is True
    peer_win_endpoint.write_descriptor(root, _endpoint(session="0000000000a3"))
    other = WindowsChannelEndpoint("link_other", "0000000000c1", "0000000000c1", 50102, 5151, BIRTH)
    peer_win_endpoint.write_descriptor(root, other)
    births[5151] = BIRTH
    removed = peer_win_endpoint.sweep_dead_descriptors(root)
    assert removed == [f"l-{peer_channel.link_tag(LINK)}.json"]
    assert peer_win_endpoint.read_descriptor(root, "link_other") == other
    assert peer_win_endpoint.remove_descriptor(root, "link_other") is True  # revoke: unconditional


def test_descriptor_symlink_is_not_followed(win_state, tmp_path: pathlib.Path) -> None:
    root, _ = win_state
    path = peer_win_endpoint.write_descriptor(root, _endpoint())
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    path.unlink()
    try:
        path.symlink_to(elsewhere)
    except OSError:
        pytest.skip("symlinks unavailable")
    assert peer_win_endpoint.read_descriptor(root, LINK) is None


def test_descriptor_dacl_is_closed_before_its_first_byte(win_state, monkeypatch: pytest.MonkeyPatch) -> None:
    root, _ = win_state
    sizes: list[int] = []
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(platform_layer, "restrict_to_owner", lambda path: sizes.append(os.path.getsize(path)),
                        raising=False)
    peer_win_endpoint.write_descriptor(root, _endpoint())
    assert sizes == [0]


def test_descriptor_owned_by_another_account_is_never_trusted(win_state, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file left in ``state/peer`` by another local account names a live process; nothing may send to it."""
    root, births = win_state
    path = peer_win_endpoint.write_descriptor(root, _endpoint())
    births[4242] = BIRTH  # its ssh_pid and ssh_birth match a running process
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_owner_is_current_account",
                        lambda candidate: pathlib.Path(candidate) != path)
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_handle_security", lambda fd: (OTHER, OWNER_ONLY),
                        raising=False)
    assert peer_win_endpoint.read_descriptor(root, LINK) is None
    assert peer_win_endpoint.live_endpoint(root, LINK) is None
    assert peer_win_endpoint.sweep_dead_descriptors(root) == [path.name] and not path.exists()


@pytest.mark.parametrize("dacl", [
    _acl((0, 0x1F01FF, _sid(3, 4)), (0, 0x120116, _sid(1, 0))),  # owner-only plus Everyone: write (FW)
    _acl((0, 0x1F01FF, _sid(3, 4)), (0, 0x1200A9, OTHER)),  # plus another account: read and execute
    None,  # a null DACL lets every account in
], ids=["foreign-write", "foreign-read", "null-dacl"])
def test_a5_a_descriptor_another_account_may_open_is_never_trusted(win_state, monkeypatch: pytest.MonkeyPatch,
                                                                   dacl) -> None:
    """Our own file whose DACL also lets another account in could have been rewritten by it: never trusted."""
    root, births = win_state
    path = peer_win_endpoint.write_descriptor(root, _endpoint())
    births[4242] = BIRTH  # it names a running process
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_handle_security", lambda fd: (USER, dacl), raising=False)
    assert peer_win_endpoint.read_descriptor(root, LINK) is None
    assert peer_win_endpoint.live_endpoint(root, LINK) is None
    assert peer_win_endpoint.sweep_dead_descriptors(root) == [path.name] and not path.exists()


def test_a5_the_descriptor_is_checked_and_read_through_one_handle(win_state, monkeypatch: pytest.MonkeyPatch,
                                                                 tmp_path: pathlib.Path) -> None:
    """Owner and DACL are checked on the handle the JSON is read from: a file put in its place by path after the
    check began is never what gets read."""
    root, _ = win_state
    path = peer_win_endpoint.write_descriptor(root, _endpoint(port=50101))
    planted = tmp_path / "planted.json"
    planted.write_text(json.dumps(_endpoint(port=50666).to_dict()), encoding="utf-8")
    swaps: list[pathlib.Path] = []

    def swap_during_check(result):
        def check(_target):
            if not swaps:
                # Windows can rename this open file to a free name, but cannot overwrite it in place.
                if os.name == "nt":
                    path.rename(tmp_path / "original.json")
                os.replace(planted, path)
                swaps.append(path)
            return result
        return check

    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_owner_is_current_account", swap_during_check(True))
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_handle_security", swap_during_check((USER, OWNER_ONLY)),
                        raising=False)
    assert peer_win_endpoint.read_descriptor(root, LINK) == _endpoint(port=50101)
    assert swaps == [path]
    assert json.loads(path.read_text(encoding="utf-8")) == _endpoint(port=50666).to_dict()


_HELD = "The process cannot access the file because it is being used by another process"


def _two_links(root: pathlib.Path, births: dict) -> tuple[pathlib.Path, pathlib.Path]:
    """This link's descriptor, its ssh.exe gone (no such process), and another link's, whose ssh.exe runs."""
    dead = peer_win_endpoint.write_descriptor(root, _endpoint())
    live = peer_win_endpoint.write_descriptor(
        root, WindowsChannelEndpoint("link_other", "0000000000c1", "0000000000c1", 50102, 5151, BIRTH))
    births[5151] = BIRTH
    return dead, live


@pytest.mark.parametrize("check", ["io", "violation"])
def test_r16_b2_nothing_is_removed_in_a_directory_this_sweep_did_not_verify(win_state, monkeypatch: pytest.MonkeyPatch,
                                                                             check: str) -> None:
    """B2 (Astra R14): a sweep removes only inside ``state/peer`` it verified in the same call. A check that could
    not finish, or one that found the directory not private, leaves every entry for a later sweep."""
    root, births = win_state
    dead, live = _two_links(root, births)

    def unverified(_path: pathlib.Path, **_k) -> pathlib.Path:
        if check == "io":
            raise PermissionError(13, _HELD)
        raise platform_layer.windows_tcp_owner.PrivatePathViolation("state\\peer is not owned by the current account")

    monkeypatch.setattr(platform_layer.windows_tcp_owner, "ensure_windows_owner_only_dir", unverified)
    assert peer_win_endpoint.sweep_dead_descriptors(root) == [] and dead.exists() and live.exists()


class _UnreadableNow:
    """An open descriptor file whose bytes cannot be read right now (another process locked a range)."""

    def __init__(self, handle) -> None:
        self._handle = handle

    def __enter__(self) -> "_UnreadableNow":
        return self

    def __exit__(self, *_exc) -> None:
        self._handle.close()

    def fileno(self) -> int:
        return self._handle.fileno()

    def read(self, *_a) -> bytes:
        raise OSError(33, "The process cannot access the file because another process has locked a portion of it")


@pytest.mark.parametrize("check", ["open", "security", "account", "read", "identity"])
def test_r16_b2_a_check_that_could_not_finish_keeps_another_link_s_live_descriptor(
        win_state, monkeypatch: pytest.MonkeyPatch, check: str) -> None:
    """B2 (Astra R14): the boot sweep (every link) meets another link's descriptor, its ssh.exe running, that it cannot
    open, verify (the file's security, this account's SIDs) or read right now, or whose process identity it cannot
    read. None of that is a ground: the file stays for a later read. This link's, its ssh.exe gone, is removed."""
    from ouroboros import confined_files

    root, births = win_state
    dead, live = _two_links(root, births)
    inode, opened, seen = live.stat().st_ino, confined_files.open_regular_file, {}

    def open_now(directory, name, **kw):
        if check == "open" and name == live.name:
            raise PermissionError(13, _HELD)
        handle, observed = opened(directory, name, **kw)
        return (_UnreadableNow(handle) if check == "read" and name == live.name else handle), observed

    def security(fd: int) -> tuple:
        seen["live"] = os.fstat(fd).st_ino == inode
        if check == "security" and seen["live"]:
            raise OSError("GetSecurityInfo failed with Win32 error 6")
        return USER, OWNER_ONLY

    def account() -> set:
        if check == "account" and seen.get("live"):
            raise OSError("this token's default owner SID could not be read")
        return {USER}

    monkeypatch.setattr(confined_files, "open_regular_file", open_now)
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_handle_security", security, raising=False)
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "_current_account_sids", account, raising=False)
    if check == "identity":  # it runs, but its start time cannot be read now (access denied, a failed time read)
        births[5151] = None
    assert peer_win_endpoint.sweep_dead_descriptors(root) == [dead.name]
    assert live.exists() and not dead.exists()


@pytest.mark.parametrize("ground", ["no-such-process", "pid-reused", "foreign-owner", "open-dacl", "link", "malformed",
                                    "other-version"])
def test_r16_b2_positive_grounds_still_remove_a_descriptor(win_state, monkeypatch: pytest.MonkeyPatch,
                                                           tmp_path: pathlib.Path, ground: str) -> None:
    """B2: what still removes one: its ssh.exe provably gone (no such process; its start time read and different), a
    file verified untrusted (another account's, open to one, a link) or read whole and malformed or of another version.
    The other link's live descriptor stays."""
    root, births = win_state
    dead, live = _two_links(root, births)
    births[4242] = BIRTH  # this link's ssh.exe runs, unless the ground says otherwise
    if ground == "no-such-process":
        del births[4242]
    elif ground == "pid-reused":
        births[4242] = "win-filetime:reused-pid"
    elif ground in ("foreign-owner", "open-dacl"):
        inode = dead.stat().st_ino
        answer = (OTHER, OWNER_ONLY) if ground == "foreign-owner" else (USER, _acl((0, 0x1F01FF, _sid(3, 4)),
                                                                                  (0, 0x120116, _sid(1, 0))))
        monkeypatch.setattr(platform_layer.windows_tcp_owner, "_handle_security",
                            lambda fd: answer if os.fstat(fd).st_ino == inode else (USER, OWNER_ONLY), raising=False)
    elif ground == "link":
        elsewhere = tmp_path / "elsewhere.json"
        elsewhere.write_bytes(dead.read_bytes())
        dead.unlink()
        try:
            dead.symlink_to(elsewhere)
        except OSError:
            pytest.skip("symlinks unavailable")
    else:
        raw = json.loads(dead.read_text(encoding="utf-8"))
        dead.write_text("{not json" if ground == "malformed" else json.dumps({**raw, "version": 2}), encoding="utf-8")
    assert peer_win_endpoint.sweep_dead_descriptors(root) == [dead.name]
    assert live.exists() and not os.path.lexists(dead)


def test_r16_b2_a_generation_guarded_removal_never_unlinks_what_it_could_not_read(
        win_state, monkeypatch: pytest.MonkeyPatch) -> None:
    """Teardown (``remove_descriptor(generation=…)``) unlinks only after a read naming its own generation: a descriptor
    it cannot open right now stays. Revocation (no generation) stays unconditional."""
    from ouroboros import confined_files

    root, _ = win_state
    path, opened = peer_win_endpoint.write_descriptor(root, _endpoint()), confined_files.open_regular_file

    def held(*_a, **_k):
        raise PermissionError(13, _HELD)

    monkeypatch.setattr(confined_files, "open_regular_file", held)
    assert peer_win_endpoint.remove_descriptor(root, LINK, generation="0000000000a1") is False and path.exists()
    monkeypatch.setattr(confined_files, "open_regular_file", opened)
    assert peer_win_endpoint.remove_descriptor(root, LINK, generation="0000000000a1") is True and not path.exists()


class _RecordingServer:
    """A loopback TCP listener that records every byte it receives and answers one HTTP 200."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(8)
        self.port = self.sock.getsockname()[1]
        self.received = bytearray()
        self._stop = False
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        self.sock.settimeout(0.1)
        while not self._stop:
            try:
                conn, _ = self.sock.accept()
            except (TimeoutError, socket.timeout, OSError):
                continue
            with conn:
                conn.settimeout(1.0)
                try:
                    while b"\r\n\r\n" not in self.received:
                        chunk = conn.recv(4096)
                        if not chunk:
                            break
                        self.received += chunk
                    if self.received:
                        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                except OSError:
                    pass

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=2)
        self.sock.close()


@pytest.fixture()
def recording_server():
    server = _RecordingServer()
    yield server
    server.close()


def _proof(monkeypatch: pytest.MonkeyPatch, verdict: bool) -> list[dict]:
    calls: list[dict] = []

    def verify(**kw):
        calls.append(kw)
        return (True, "") if verdict else (False, "the channel port is held by [777], not the SSH process")

    monkeypatch.setattr(platform_layer.windows_tcp_owner, "verify_windows_loopback_tcp_peer", verify)
    return calls


def test_unproven_port_receives_zero_bytes(recording_server, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _proof(monkeypatch, False)
    endpoint = _endpoint(port=recording_server.port)
    with httpx.Client(transport=peer_win_endpoint.sync_transport(endpoint), base_url="http://peer.localhost") as client:
        with pytest.raises(httpx.ConnectError, match="not verified"):
            client.post("/api/letters", content=b"secret letter body", headers={"X-Ouroboros-Link": "link.key"})
    assert calls and calls[0]["remote_port"] == recording_server.port and calls[0]["expected_pid"] == 4242
    assert bytes(recording_server.received) == b""


def test_proven_port_carries_the_request_and_ignores_the_url_host(recording_server,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    _proof(monkeypatch, True)
    endpoint = _endpoint(port=recording_server.port)
    with httpx.Client(transport=peer_win_endpoint.sync_transport(endpoint), base_url="http://peer.localhost:1") as client:
        assert client.get("/api/letters/x").text == "ok"
    assert recording_server.received.startswith(b"GET /api/letters/x HTTP/1.1")
    assert b"host: peer.localhost" in recording_server.received.lower()


def test_async_transport_refuses_before_the_first_byte(recording_server, monkeypatch: pytest.MonkeyPatch) -> None:
    _proof(monkeypatch, False)
    endpoint = _endpoint(port=recording_server.port)

    async def send() -> None:
        async with httpx.AsyncClient(transport=await peer_win_endpoint.async_transport(endpoint),
                                     base_url="http://peer.localhost") as client:
            await client.post("/api/letters", content=b"body")

    with pytest.raises(httpx.ConnectError):
        asyncio.run(send())
    assert bytes(recording_server.received) == b""


def test_transports_replace_and_close_httpx_private_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guard on httpx's private ``_pool`` seam: if it moves, this fails instead of sending unverified."""
    import httpcore

    closed: list[object] = []
    for cls, name in ((httpcore.ConnectionPool, "close"), (httpcore.AsyncConnectionPool, "aclose")):
        original = getattr(cls, name)
        if name == "close":
            monkeypatch.setattr(cls, name, lambda self, _o=original: (closed.append(self), _o(self))[1])
        else:
            async def aclose(self, _o=original):
                closed.append(self)
                await _o(self)
            monkeypatch.setattr(cls, name, aclose)
    sync = peer_win_endpoint.sync_transport(_endpoint())
    assert type(sync._pool) is httpcore.ConnectionPool
    assert type(sync._pool._network_backend).__name__ == "VerifiedWindowsSyncBackend"
    assert len(closed) == 1 and closed[0] is not sync._pool
    asynchronous = asyncio.run(peer_win_endpoint.async_transport(_endpoint()))
    assert type(asynchronous._pool) is httpcore.AsyncConnectionPool
    assert type(asynchronous._pool._network_backend).__name__ == "VerifiedWindowsAsyncBackend"
    assert len(closed) == 2 and closed[1] is not asynchronous._pool
    sync.close()


def test_windows_opener_resolution_reads_only_live_descriptors(win_state, monkeypatch: pytest.MonkeyPatch) -> None:
    root, births = win_state
    monkeypatch.setattr(peer_channel, "IS_WINDOWS", True)
    with pytest.raises(PeerLinkError) as missing:
        peer_channel.verify_opener_endpoint(root, LINK)
    assert missing.value.code == "channel_end_missing"
    peer_win_endpoint.write_descriptor(root, _endpoint())
    births[4242] = BIRTH
    assert peer_channel.verify_opener_endpoint(root, LINK) == _endpoint()

    class Link:
        drive_root, link_id, channel_role = str(root), LINK, peer_channel.ROLE_OPENER

    assert peer_channel.resolve_channel_endpoint(Link()) == _endpoint()
    Link.channel_role = peer_channel.ROLE_RECEIVER  # a Windows receiver has no channel end
    assert peer_channel.resolve_channel_endpoint(Link()) is None
