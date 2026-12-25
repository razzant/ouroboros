"""Tests T1 and T2 for the dedicated POSIX letters door (ouroboros/peer_door.py & peer_channel.py)."""
from __future__ import annotations

import asyncio
import contextlib
import gc
import os
import pathlib
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from ouroboros import peer_channel, peer_door, peer_link_store, peer_links
from ouroboros.install_identity import acting_as
from tests._peer_letters_shared import init_control_state, introduce, ready_queue, receiver_client

_POSIX_DOOR_ONLY = pytest.mark.skipif(
    not peer_channel.is_door_supported(),
    reason="POSIX Unix-domain letters door only",
)
_WINDOWS_DOOR_ONLY = pytest.mark.skipif(sys.platform != "win32", reason="Windows loopback letters door only")


def _serve_door_in_thread(root: pathlib.Path):
    """Run ``peer_door.serve_peer_door`` on a dedicated asyncio event loop thread; returns (boot, stop_fn)."""
    ready = threading.Event()
    stop_ev = threading.Event()
    err: list[BaseException] = []
    boot = SimpleNamespace(peer_door_task=None, peer_door_server=None, peer_door_listener=ExitStack())

    def _runner():
        async def _main():
            try:
                await peer_door.serve_peer_door(root, boot)
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)
            finally:
                ready.set()
            while not stop_ev.is_set():
                await asyncio.sleep(0.02)
            from ouroboros.server_boot import stop_embedded_services

            await stop_embedded_services(boot)

        asyncio.run(_main())

    thread = threading.Thread(target=_runner, name="test-peer-door", daemon=True)
    thread.start()
    assert ready.wait(timeout=10.0), "peer door startup timed out"
    if err:
        raise err[0]

    def _stop():
        stop_ev.set()
        thread.join(timeout=10.0)

    return boot, _stop


# ── T1: Letters door surface, auth isolation, and main-port separation ───────

def _b_link(pair, *, channel: bool) -> None:
    """B's link row as the door (the v2 channel receiver row) or the main port (a url row) admits it: a link key
    counts only at a door its link uses (``server_auth.peer_admission``)."""
    def change(document: dict) -> None:
        row = document["links"][pair.link_id]
        if channel:
            row.update(transport="channel", channel_role="receiver", channel_session="000000000001")
        else:
            for key in ("transport", "channel_role", "channel_session"):
                row.pop(key, None)

    peer_link_store.update_registry(pair.root_b, change)


def test_t1_door_refuses_owner_routes_without_network_password(tmp_path, monkeypatch):
    """Without any network password configured, the letters door refuses every owner/UI/WS route,
    refuses valid link keys on non-letter routes, never treats owner password/cookie as owner,
    and requires an invitation token on /api/peer-links/introduce."""
    monkeypatch.delenv("OUROBOROS_NETWORK_PASSWORD", raising=False)
    pair = introduce(tmp_path, monkeypatch)
    _b_link(pair, channel=True)
    door_app = peer_door.create_peer_door_app(pair.root_b)

    async def _as_b(scope, receive, send):
        with acting_as(pair.root_b):
            await door_app(scope, receive, send)

    owner_paths = [
        ("GET", "/"),
        ("GET", "/api/state"),
        ("GET", "/api/settings"),
        ("GET", "/api/tasks"),
        ("GET", "/api/files/list"),
        ("POST", "/api/peer-links/invite"),
        ("POST", "/api/peer-links/accept"),
        ("POST", f"/api/peer-links/{pair.link_id}/confirm"),
        ("POST", f"/api/peer-links/{pair.link_id}/revoke"),
        ("GET", f"/api/peer-links/{pair.link_id}"),
    ]

    with TestClient(_as_b, base_url="http://peer.localhost", client=None) as client:
        # 1. Requests without peer headers to owner/UI routes are refused.
        for method, path in owner_paths:
            resp = client.request(method, path)
            assert resp.status_code == 403, (method, path, resp.status_code, resp.text)
            assert resp.json()["refusal_code"] == "peer_route_forbidden", (path, resp.json())

        # 2. WebSocket through the door is refused with 4403 (with or without link key).
        for hdrs in ({}, pair.headers()):
            with pytest.raises(WebSocketDisconnect) as closed:
                with client.websocket_connect("/ws", headers=hdrs):
                    pass
            assert closed.value.code == 4403

        # 3. A valid link key on any non-letter route is refused.
        for method, path in owner_paths:
            resp = client.request(method, path, headers=pair.headers())
            assert resp.status_code == 403, (method, path, resp.status_code, resp.text)
            assert resp.json()["refusal_code"] == "peer_route_forbidden"

        # 4. Owner password header or valid session cookie never grants owner authority on the door.
        from ouroboros.server_auth import AUTH_COOKIE_NAME, _session_value, password_digest

        monkeypatch.setenv("OUROBOROS_NETWORK_PASSWORD", "top-secret-pw")
        cookie = _session_value(password_digest("top-secret-pw"))
        for hdrs in (
            {"X-Ouroboros-Password": "top-secret-pw"},
            {"Authorization": "Bearer top-secret-pw"},
            {"Cookie": f"{AUTH_COOKIE_NAME}={cookie}"},
        ):
            r_state = client.get("/api/state", headers=hdrs)
            assert r_state.status_code == 403 and r_state.json()["refusal_code"] == "peer_route_forbidden"
            r_inv = client.post("/api/peer-links/invite", json={"may_start": True}, headers=hdrs)
            assert r_inv.status_code == 403 and r_inv.json()["refusal_code"] == "peer_route_forbidden"

        # 5. /api/peer-links/introduce requires a valid invitation token.
        no_tok = client.post("/api/peer-links/introduce", json={})
        assert no_tok.status_code == 401 and no_tok.json()["refusal_code"] == "invite_unknown"
        bad_tok = client.post(
            "/api/peer-links/introduce",
            json={"link_id": "a" * 32, "install_id": "x", "url": "http://127.0.0.1:9", "key_sha256": "0" * 64},
            headers={"X-Ouroboros-Invite": "not-a-real-token"},
        )
        assert bad_tok.status_code == 401 and bad_tok.json()["refusal_code"] == "invite_unknown"

        # 6. A valid link key DOES reach letter routes even with client=None (UDS scope).
        missing = client.get("/api/letters/no-such-letter", headers=pair.headers())
        assert missing.status_code == 404 and missing.json()["refusal_code"] == "letter_not_found"


def test_t1_main_port_never_routes_letters_channel(tmp_path, monkeypatch):
    """On the main port, POST /api/letters/channel never reaches api_letters_channel
    (refused 403 peer_route_forbidden with link key; 404/405 without)."""
    pair = introduce(tmp_path, monkeypatch)
    called: list[str] = []
    monkeypatch.setattr(
        peer_channel, "set_channel_session",
        lambda *a, **k: (called.append("reached"), {"ok": True})[1],
    )
    with receiver_client(pair, monkeypatch) as client:
        with_key = client.post(
            "/api/letters/channel",
            json={"session": "000000000001"},
            headers=pair.headers(),
        )
        assert with_key.status_code == 403 and with_key.json()["refusal_code"] == "peer_route_forbidden"
        without_key = client.post("/api/letters/channel", json={"session": "000000000001"})
        assert without_key.status_code in {404, 405}
    assert called == [], "POST /api/letters/channel must never reach the announce handler on the main port"


def test_t1_get_and_head_letter_id_channel_allowed_on_both_listeners(tmp_path, monkeypatch):
    """C14: Only POST /api/letters/channel is door-only; GET and HEAD for letter_id=='channel'
    work on both the main port and the dedicated letters door (404 absent, 200 present), each for a link that
    uses it."""
    pair = introduce(tmp_path, monkeypatch)
    ready_queue(monkeypatch, pair.root_b)
    door_app = peer_door.create_peer_door_app(pair.root_b)

    async def _as_b(scope, receive, send):
        with acting_as(pair.root_b):
            await door_app(scope, receive, send)

    with receiver_client(pair, monkeypatch) as main_client, TestClient(
        _as_b, base_url="http://peer.localhost", client=None
    ) as door_client:
        # Before letter "channel" exists: GET and HEAD return 404 letter_not_found on both listeners.
        for client, channel in ((main_client, False), (door_client, True)):
            _b_link(pair, channel=channel)
            g_absent = client.get("/api/letters/channel", headers=pair.headers())
            assert g_absent.status_code == 404 and g_absent.json()["refusal_code"] == "letter_not_found"
            h_absent = client.head("/api/letters/channel", headers=pair.headers())
            assert h_absent.status_code == 404

        # Create a real work letter whose letter_id is literally "channel".
        _b_link(pair, channel=False)
        created = main_client.post(
            "/api/letters",
            json={"letter_id": "channel", "text": "Count files", "protocol": 1},
            headers=pair.headers(),
        )
        assert created.status_code == 200, created.text

        # GET and HEAD return 200 on both main port and dedicated door; POST stays 403 on main port.
        for client, channel in ((main_client, False), (door_client, True)):
            _b_link(pair, channel=channel)
            g_present = client.get("/api/letters/channel", headers=pair.headers())
            assert g_present.status_code == 200 and g_present.json()["letter_id"] == "channel"
            h_present = client.head("/api/letters/channel", headers=pair.headers())
            assert h_present.status_code == 200
        _b_link(pair, channel=False)
        post_main = main_client.post("/api/letters/channel", json={"session": "000000000001"}, headers=pair.headers())
        assert post_main.status_code == 403 and post_main.json()["refusal_code"] == "peer_route_forbidden"


def test_t1_door_defers_assignment_while_supervisor_not_ready(tmp_path, monkeypatch):
    """C12: The letters door shares supervisor_ready_event with the main app so work assignments
    are deferred 503 unconfirmed during startup recovery even after workers exist."""
    pair = introduce(tmp_path, monkeypatch)
    _b_link(pair, channel=True)
    ready_queue(monkeypatch, pair.root_b)
    ready_ev = threading.Event()  # unset: startup recovery still running
    door_app = peer_door.create_peer_door_app(pair.root_b, supervisor_ready_event=ready_ev, repo_dir=pair.repo)

    async def _as_b(scope, receive, send):
        with acting_as(pair.root_b):
            await door_app(scope, receive, send)

    with TestClient(_as_b, base_url="http://peer.localhost", client=None) as door_client:
        resp = door_client.post(
            "/api/letters",
            json={"letter_id": "boot-race-1", "text": "Do work during startup", "protocol": 1},
            headers=pair.headers(),
        )
        assert resp.status_code == 503, (resp.status_code, resp.text)
        body = resp.json()
        assert body["error"] == "unconfirmed"
        assert "supervisor is still starting" in str(body.get("detail") or "")
        assert pair.row("boot-race-1") == {}, "no task admitted before supervisor_ready_event is set"

        # Once startup completes, the same letter is admitted cleanly.
        ready_ev.set()
        ok = door_client.post(
            "/api/letters",
            json={"letter_id": "boot-race-1", "text": "Do work during startup", "protocol": 1},
            headers=pair.headers(),
        )
        assert ok.status_code == 200 and ok.json()["state"] == "accepted_running", ok.text
        assert pair.row("boot-race-1")

    # Verify server.lifespan wires supervisor_ready_event & repo_dir through server_boot.serve_peer_door -> peer_door.
    captured: dict = {}

    async def _fake_serve(root, boot, *, supervisor_ready_event=None, repo_dir=None):
        captured.update(root=root, boot=boot, ready=supervisor_ready_event, repo_dir=repo_dir)

    import types
    import server
    from ouroboros import config, server_boot

    monkeypatch.setattr(peer_door, "serve_peer_door", _fake_serve)
    monkeypatch.setattr(server, "BOOT", types.SimpleNamespace(reset=lambda: None, serving=lambda: None, stopping=lambda: None))
    monkeypatch.setattr(server, "admit_data_root", lambda *_: None)
    monkeypatch.setattr(server_boot, "prepare_process_scope", lambda *_: None)
    monkeypatch.setattr(server.store_switch, "start", lambda *_a, **_k: None)
    monkeypatch.setattr(server.store_switch, "when_ready", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "bind_body_lifespan", lambda *_a, **_k: (lambda: None))
    monkeypatch.setattr(server.served_ui, "apply", lambda *_: None)
    monkeypatch.setattr(config, "initialize_runtime_mode_baseline", lambda: None)
    monkeypatch.setattr(config, "load_settings", lambda: {})
    monkeypatch.setattr(server, "has_startup_ready_provider", lambda _s: False)
    monkeypatch.setattr(server, "_set_ws_event_loop", lambda *_: None)
    monkeypatch.setattr(server, "_supervisor_thread", None)
    monkeypatch.setattr(server, "_supervisor_ready", ready_ev)
    monkeypatch.setattr(server, "_supervisor_stop", threading.Event())
    monkeypatch.setattr(server, "_extensions_ready", threading.Event())
    monkeypatch.setattr(server, "begin_owned_stop", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "stop_owned_work", lambda *_a, **_k: None)
    monkeypatch.setattr(server_boot, "stop_extension_loop", lambda: None)
    monkeypatch.setattr(server, "_shutdown_supervisor_event_bus", lambda: None)

    recorded_steps: list[tuple] = []

    def _capture_boot(steps, *, stop=None):
        recorded_steps.extend(steps)

    monkeypatch.setattr(server, "start_boot_coordinator", _capture_boot)
    app = types.SimpleNamespace(state=types.SimpleNamespace(drive_root=pair.root_b))

    async def _exercise_lifespan():
        async with server.lifespan(app):
            door_steps = [fn for name, fn in recorded_steps if name == "peer_door"]
            assert len(door_steps) == 1, recorded_steps
            await asyncio.to_thread(door_steps[0])

    asyncio.run(_exercise_lifespan())
    assert captured["root"] == pair.root_b
    assert captured["ready"] is ready_ev
    assert captured["repo_dir"] == server.REPO_DIR


# ── T2: Door directory permissions, lstat verification, path length, no XDG ─

def _hosting_refused_and_main_port_working(root: pathlib.Path, remote=(501, "peer_door_unsupported")) -> None:
    """No POSIX letters door, so no v2 invitation is hosted here: the door directory is a typed 501
    ``peer_door_unsupported`` and a remote invite is refused with ``remote``; the main port's owner API and v1 invites
    keep working."""
    from starlette.applications import Starlette

    from ouroboros.gateway.router import collect_routes
    from ouroboros.server_auth import NetworkAuthGate

    for hosting in (peer_channel.resolve_door_dir, peer_channel.require_door_running):
        with pytest.raises(peer_link_store.PeerLinkError) as refused:
            hosting(root)
        assert (refused.value.code, refused.value.status) == ("peer_door_unsupported", 501)
    starlette_app = Starlette(routes=collect_routes(data_dir=root))
    starlette_app.state.drive_root = root
    starlette_app.state.repo_dir = pathlib.Path(__file__).resolve().parents[1]
    gate = NetworkAuthGate(starlette_app)

    async def _scoped(scope, receive, send):
        with acting_as(root):
            await gate(scope, receive, send)

    with TestClient(_scoped, base_url="http://127.0.0.1:8772") as client:
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/places").status_code == 200
        r_remote = client.post("/api/peer-links/invite", json={"remote": True, "may_start": False})
        assert (r_remote.status_code, r_remote.json()["refusal_code"]) == remote
        r_local = client.post(
            "/api/peer-links/invite",
            json={"own_url": "http://127.0.0.1:8772", "may_start": False},
        )
        assert r_local.status_code == 200 and r_local.json()["invite"].startswith("ouroboros-invite:1:")


def test_t2_unsupported_platform_refuses_door_and_keeps_main_port_working(tmp_path, monkeypatch):
    """C8: on a platform with neither letters door (no Unix-domain sockets and not Windows; simulated, so it runs on
    Windows too, where the door below listens), door start records typed peer_door_unsupported and starts nothing,
    remote invites refuse 501, and main-port owner API + v1 invites keep working."""
    monkeypatch.setattr(peer_channel, "is_door_supported", lambda: False)
    monkeypatch.setattr(peer_channel, "is_channel_supported", lambda: False)
    monkeypatch.setattr(peer_links, "remote_invite_version", lambda: 2)  # v3 is the invitation of Windows alone
    root = tmp_path / "inst" / "data"
    (root / "memory").mkdir(parents=True)
    init_control_state(root, enabled=False)

    boot, stop = _serve_door_in_thread(root)
    try:
        st = peer_channel.door_status(root)
        assert st["listening"] is False and st["error_code"] == "peer_door_unsupported", st
        assert boot.peer_door_task is None and boot.peer_door_server is None
        _hosting_refused_and_main_port_working(root)
    finally:
        stop()


def _door_answer(port: int) -> tuple[int, dict]:
    """A loopback ``GET /api/state`` to the Windows door from this process, which is no SSH channel of this
    installation: the status code and the JSON body."""
    import json

    with socket.create_connection(("127.0.0.1", port), timeout=10) as conn:
        conn.sendall(b"GET /api/state HTTP/1.1\r\nHost: peer.localhost\r\nConnection: close\r\n\r\n")
        answer = b"".join(iter(lambda: conn.recv(65536), b""))
    head, _, body = answer.partition(b"\r\n\r\n")
    return int(head.split()[1]), json.loads(body)


@_WINDOWS_DOOR_ONLY
def test_t2_windows_door_listens_for_its_ssh_channels_and_hosts_no_remote_invite(tmp_path):
    """C8 on Windows: the door listens on an exclusive ``127.0.0.1`` port registered as ``win_tcp``, the end this
    installation's own SSH channels deliver to; a loopback client that is not one of them is refused there. It hosts no
    invitation: a v2 link cannot be hosted on Windows (a typed 501), and a remote invite needs the TLS door, which no
    server armed here. The main port keeps working."""
    root = tmp_path / "win_inst" / "data"
    (root / "memory").mkdir(parents=True)
    init_control_state(root, enabled=False)

    boot, stop = _serve_door_in_thread(root)
    try:
        _started(boot)
        st = peer_channel.door_status(root)
        port = int(st.get("port") or 0)
        assert (st["listening"], st["error_code"], st.get("transport")) == (True, "", "win_tcp") and port > 0, st
        assert peer_channel.require_local_door_running(root) == (st["door_dir"], f"127.0.0.1:{port}") == (
            st["door_dir"], st["socket_path"])
        with pytest.raises(peer_link_store.PeerLinkError, match="macOS or Linux"):
            peer_channel.require_door_running(root)
        _hosting_refused_and_main_port_working(root, remote=(503, "peer_door_not_running"))
        status, body = _door_answer(port)
        assert (status, body["refusal_code"]) == (403, "peer_route_forbidden"), body
        assert "not an SSH channel of this installation" in body["detail"], body
    finally:
        stop()


@_POSIX_DOOR_ONLY
def test_t2_door_dir_0700_socket_0600_and_live_uds_serving(tmp_path):
    """Starting the door creates a 0700 directory and a 0600 door.sock and serves HTTP over UDS."""
    short_dir = pathlib.Path(tempfile.mkdtemp(prefix="obd-", dir="/tmp"))
    root = short_dir / "inst"
    root.mkdir()
    boot, stop = _serve_door_in_thread(root)
    try:
        status = peer_channel.door_status(root)
        assert status["listening"] is True, status
        door_dir = pathlib.Path(status["door_dir"])
        sock_path = pathlib.Path(status["socket_path"])
        assert stat.S_IMODE(os.lstat(door_dir).st_mode) == 0o700
        assert stat.S_ISSOCK(os.lstat(sock_path).st_mode)
        assert stat.S_IMODE(os.lstat(sock_path).st_mode) == 0o600
        # Real UDS HTTP request hits the door and gets peer_route_forbidden on /api/state.
        with peer_channel.peer_http_client(channel_path=sock_path, timeout_sec=5.0) as client:
            resp = client.get("/api/state")
            assert resp.status_code == 403 and resp.json()["refusal_code"] == "peer_route_forbidden"
    finally:
        stop()
        sock_still = pathlib.Path(status["socket_path"]).exists() if "status" in locals() else False
        shutil.rmtree(short_dir, ignore_errors=True)
    assert not sock_still, "door socket unlinked on clean shutdown"


@_POSIX_DOOR_ONLY
def test_t2_door_refuses_bad_mode_symlink_and_foreign_owner_without_failing_server(tmp_path, monkeypatch):
    """Wrong mode, symlink directory, or foreign UID prevent door startup with typed status
    and leave the main server able to continue."""
    # Case 1: wrong mode (0755)
    with tempfile.TemporaryDirectory(prefix="ob-t2m-", dir="/tmp") as folder:
        root_mode = pathlib.Path(folder)
        door_dir = peer_channel.resolve_door_dir(root_mode)
        door_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(door_dir, 0o755)
        boot, stop = _serve_door_in_thread(root_mode)
        try:
            st = peer_channel.door_status(root_mode)
            assert st["listening"] is False and st["error_code"] == "peer_door_dir_invalid", st
        finally:
            stop()
            os.chmod(door_dir, 0o700)
            door_dir.rmdir()

    # Case 2: symlink door dir
    target = tmp_path / "real_target"
    target.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="ob-t2s-", dir="/tmp") as folder:
        root_sym = pathlib.Path(folder)
        door_dir = peer_channel.resolve_door_dir(root_sym)
        door_dir.parent.mkdir(parents=True, exist_ok=True)
        if door_dir.exists() or door_dir.is_symlink():
            door_dir.unlink()
        os.symlink(target, door_dir)
        with pytest.raises(peer_link_store.PeerLinkError) as exc:
            peer_channel.ensure_door_dir(root_sym, create=True)
        assert exc.value.code == "peer_door_dir_invalid"

    # Case 3: foreign UID on door dir
    short_uid = pathlib.Path(tempfile.mkdtemp(prefix="obu-", dir="/tmp"))
    try:
        root_uid = short_uid / "u"
        root_uid.mkdir()
        real_dir = peer_channel.ensure_door_dir(root_uid, create=True)
        real_lstat = os.lstat

        def _fake_lstat(path, *a, **k):
            res = real_lstat(path, *a, **k)
            if pathlib.Path(path) == real_dir:
                return SimpleNamespace(st_mode=res.st_mode, st_uid=res.st_uid + 1, st_ino=res.st_ino)
            return res

        monkeypatch.setattr(os, "lstat", _fake_lstat)
        with pytest.raises(peer_link_store.PeerLinkError) as exc:
            peer_channel.verify_door_dir(root_uid)
        assert exc.value.code == "peer_door_dir_invalid"
    finally:
        shutil.rmtree(short_uid, ignore_errors=True)


@_POSIX_DOOR_ONLY
def test_t2_long_data_dir_falls_back_to_short_deterministic_path_ignoring_xdg(tmp_path, monkeypatch):
    """A data_dir > 104 bytes yields /tmp/ouroboros-peer-<uid>/<16hex> with longest socket <= 100 bytes,
    and XDG_RUNTIME_DIR never influences the chosen path."""
    long_dir = tmp_path / ("very_long_directory_segment_" * 4) / "data"
    long_dir.mkdir(parents=True)
    assert len(str(long_dir).encode("utf-8")) > 104

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "xdg-run"))
    path_with_xdg = peer_channel.resolve_door_dir(long_dir)
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    path_without_xdg = peer_channel.resolve_door_dir(long_dir)

    assert path_with_xdg == path_without_xdg
    assert str(path_with_xdg).startswith(f"/tmp/ouroboros-peer-{os.getuid()}/")
    longest = path_with_xdg / f"r-{'0' * 16}-{'0' * 12}.sock"
    assert len(str(longest).encode("utf-8")) <= peer_channel.MAX_SOCKET_PATH_BYTES


@_POSIX_DOOR_ONLY
def test_q6_introduce_enforces_listener_transport_identity(tmp_path, monkeypatch):
    """Q6: v1 invitations are accepted only on the main port; v2 invitations only on the letters door."""
    import hashlib
    from starlette.applications import Starlette
    from ouroboros.gateway.router import collect_routes
    from ouroboros.server_auth import NetworkAuthGate

    short_dir = pathlib.Path(tempfile.mkdtemp(prefix="obq6-", dir="/tmp"))
    try:
        root_b = short_dir / "b" / "data"
        (root_b / "memory").mkdir(parents=True)
        init_control_state(root_b, enabled=False)

        # Build both apps: main port (door_only=False) and letters door (door_only=True).
        main_starlette = Starlette(routes=collect_routes(data_dir=root_b))
        main_starlette.state.drive_root = root_b
        main_starlette.state.repo_dir = pathlib.Path(__file__).resolve().parents[1]
        main_app = NetworkAuthGate(main_starlette)

        door_app = peer_door.create_peer_door_app(root_b)
        _boot, stop_door = _serve_door_in_thread(root_b)
        try:
            with acting_as(root_b):
                v1_inv = peer_links.create_invite(root_b, own_url="http://127.0.0.1:8771", may_start=False)
                v1_parsed = peer_links.parse_invite(v1_inv["invite"])
                v2_inv = peer_links.create_invite(root_b, may_start=False, remote=True)
                v2_parsed = peer_links.parse_invite(v2_inv["invite"])
                sess = peer_channel.next_channel_session()

                # 1. Valid v1 invite + v1 body sent to the letters door -> 400 invite_transport_mismatch, invite NOT consumed.
                v1_body = {
                    "link_id": v1_parsed["link_id"], "install_id": "inst-a",
                    "url": "http://127.0.0.1:8772", "label": "A",
                    "key_sha256": hashlib.sha256(b"k1").hexdigest(), "protocol": 1,
                }
                with TestClient(door_app) as door_client:
                    r1 = door_client.post("/api/peer-links/introduce", json=v1_body,
                                          headers={"X-Ouroboros-Invite": v1_parsed["token"]})
                assert r1.status_code == 400 and r1.json().get("refusal_code") == "invite_transport_mismatch", r1.text

                # 2. Valid v2 invite + v2 body sent to the main port -> 400 invite_transport_mismatch, invite NOT consumed.
                # Create the receiver socket so v2 introduce passes verify_channel_socket on unmodified code.
                import socket as _sock
                r_sock_path = peer_channel.receiver_socket_path(root_b, v2_parsed["link_id"], sess)
                rs = _sock.socket(_sock.AF_UNIX, _sock.SOCK_STREAM)
                rs.bind(str(r_sock_path))
                os.chmod(r_sock_path, 0o600)
                try:
                    v2_body = {
                        "link_id": v2_parsed["link_id"], "install_id": "inst-a",
                        "session": sess, "label": "A",
                        "key_sha256": hashlib.sha256(b"k2").hexdigest(), "protocol": 1,
                    }
                    with TestClient(main_app, client=("127.0.0.1", 12345)) as main_client:
                        r2 = main_client.post("/api/peer-links/introduce", json=v2_body,
                                              headers={"X-Ouroboros-Invite": v2_parsed["token"]})
                    assert r2.status_code == 400 and r2.json().get("refusal_code") == "invite_transport_mismatch", r2.text
                finally:
                    rs.close()
                    r_sock_path.unlink(missing_ok=True)

                # Both invites remain unused in the registry.
                reg = peer_link_store.read_registry(root_b)
                assert v1_parsed["link_id"] not in reg["links"]
                assert v2_parsed["link_id"] not in reg["links"]
        finally:
            stop_door()
    finally:
        shutil.rmtree(short_dir, ignore_errors=True)


# ── C2: a Windows door port stays bound while an owned ssh.exe -R may still forward to it ──

def _port_free(port: int) -> bool:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        probe.bind(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        probe.close()


@pytest.fixture()
def windows_door(tmp_path, monkeypatch):
    """The Windows door path on a real uvicorn; a plain loopback listener stands in for the exclusive bind."""
    from ouroboros import peer_ssh_manager, peer_win_ssh

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    state = SimpleNamespace(port=listener.getsockname()[1], listener=listener, stops=[], alive=[], settled=[])

    @contextlib.contextmanager
    def bound(root, *, main_port):
        try:
            yield listener, tmp_path, f"127.0.0.1:{state.port}"
        finally:
            listener.close()

    def stop_all(timeout_sec: float = 3.0):
        state.stops.append(timeout_sec)
        if isinstance(state.alive, (BaseException, type)):
            raise state.alive  # an exception class raises a fresh instance that retains no caller frame
        return list(state.alive)

    monkeypatch.setattr(peer_door, "IS_WINDOWS", True)
    monkeypatch.setattr(peer_door, "_DOOR_HOLDS", [], raising=False)
    monkeypatch.setattr(peer_channel, "is_channel_supported", lambda: True)
    monkeypatch.setattr(peer_door, "bound_peer_door_socket", bound)
    monkeypatch.setattr(peer_door, "main_server_port", lambda root: None)
    monkeypatch.setattr(peer_win_ssh, "door_client_verifier", lambda door_port: (lambda client_port: (False, "test")))
    monkeypatch.setattr(peer_ssh_manager, "stop_all_for_shutdown", stop_all)
    state.root = tmp_path / "data"
    (state.root / "memory").mkdir(parents=True)
    yield state
    listener.close()


def _started(boot) -> None:
    deadline = time.monotonic() + 10
    while not getattr(boot.peer_door_server, "started", False):
        assert time.monotonic() < deadline, "the door's uvicorn never started"
        time.sleep(0.02)


def _join_settle_threads() -> None:
    for thread in threading.enumerate():
        if thread.name == "peer-door-ssh-settle":
            thread.join(timeout=10)


@pytest.mark.parametrize("outcome,held", [([4242], True), (RuntimeError("stop raised"), True), ([], False)])
def test_c2_shutdown_keeps_the_windows_door_port_until_owned_ssh_is_confirmed_stopped(windows_door, outcome, held):
    windows_door.alive = outcome
    boot, stop = _serve_door_in_thread(windows_door.root)
    try:
        _started(boot)
        stop()  # stop_embedded_services: uvicorn shuts down and closes what it served
        _join_settle_threads()
        assert windows_door.stops == [3.0]  # one SSH stop: the door's own done-callback does not stop again
        assert _port_free(windows_door.port) is (not held)
        assert (windows_door.listener.fileno() != -1) is held
    finally:
        boot.peer_door_listener.close()
    assert _port_free(windows_door.port)


@pytest.mark.parametrize("outcome,held", [([4242], True), ([], False)])
def test_c2_a_door_that_ends_by_itself_settles_ssh_before_releasing_its_port(windows_door, outcome, held):
    windows_door.alive = outcome
    boot, stop = _serve_door_in_thread(windows_door.root)
    try:
        _started(boot)
        boot.peer_door_server.should_exit = True  # the door ended without a server shutdown
        deadline = time.monotonic() + 10
        while not boot.peer_door_task.done() or not windows_door.stops:  # its done-callback starts the settle
            assert time.monotonic() < deadline
            time.sleep(0.02)
        _join_settle_threads()
        assert windows_door.stops == [3.0]
        assert _port_free(windows_door.port) is (not held)
    finally:
        stop()
        boot.peer_door_listener.close()


def test_a2_the_held_door_outlives_its_server_session_until_ssh_is_confirmed_stopped(windows_door):
    """A2: after an unconfirmed SSH stop the original door socket stays bound even once the server session
    (``boot``) that opened it is dropped and collected; only a later confirmed stop releases it."""
    windows_door.alive = [4242]
    boot, stop = _serve_door_in_thread(windows_door.root)
    _started(boot)
    stop()
    _join_settle_threads()
    boot.marker = marker = ExitStack()  # referenced by nothing but the session: collected only with it
    session = weakref.ref(marker)
    del boot, marker
    gc.collect()
    assert session() is None, "the test must really drop the server session"
    assert not _port_free(windows_door.port) and windows_door.listener.fileno() != -1
    assert peer_door.settle_door_listener(ExitStack(), []) is False  # a later stop confirmed: nothing owned is alive
    assert _port_free(windows_door.port) and windows_door.listener.fileno() == -1


class _DoorServerFailingOnShutdown:
    """Stands in for the door's uvicorn: serves until asked to exit, closes what it served, then fails."""

    def __init__(self, config):
        self.config, self.started, self.should_exit = config, False, False

    async def serve(self, sockets=None):
        self.started = True
        while not self.should_exit:
            await asyncio.sleep(0.01)
        for sock in sockets or ():
            sock.close()
        raise OSError("the door's server failed while shutting down")


@pytest.mark.parametrize("outcome,held", [([4242], True), (RuntimeError, True), ([], False)])
def test_f1_a_door_task_that_raises_during_shutdown_still_hands_its_socket_to_the_hold(
        windows_door, monkeypatch, outcome, held):
    """F1: the door task ends with an exception during server shutdown, when its own done-callback is already
    disabled. The original door socket still reaches the process-lifetime hold while our ssh.exe is reported
    alive (or its stop is unconfirmed), and stays bound after the server session is dropped and collected."""
    from ouroboros import server_process
    from ouroboros.server_boot import stop_embedded_services

    monkeypatch.setattr(server_process, "_embedded_uvicorn_server", _DoorServerFailingOnShutdown)
    windows_door.alive = outcome

    async def serve_then_stop() -> weakref.ref:
        boot = SimpleNamespace(peer_door_task=None, peer_door_server=None, peer_door_listener=ExitStack())
        await peer_door.serve_peer_door(windows_door.root, boot)
        while not boot.peer_door_server.started:
            await asyncio.sleep(0.01)
        boot.marker = marker = ExitStack()  # referenced by nothing but the session: collected only with it
        session = weakref.ref(marker)
        with contextlib.suppress(OSError):
            await stop_embedded_services(boot)
        assert boot.peer_door_task.done() and isinstance(boot.peer_door_task.exception(), OSError)
        return session

    session = asyncio.run(serve_then_stop())
    gc.collect()
    assert session() is None, "the test must really drop the server session"
    assert windows_door.stops == [3.0]
    assert _port_free(windows_door.port) is (not held)
    assert (windows_door.listener.fileno() != -1) is held
    assert peer_door.settle_door_listener(ExitStack(), []) is False  # a later stop confirmed: nothing owned is alive
    assert _port_free(windows_door.port) and windows_door.listener.fileno() == -1


def test_r5_a_door_that_raises_while_stopping_does_not_skip_the_rest_of_shutdown(monkeypatch, caplog):
    """Opus wave 4 (2): the door task ends with an exception while it is being stopped. The error is logged and the
    shutdown goes on: the Host Service is still stopped and its listener closed (and server.py's later steps, such
    as ``stop_owned_work``, are reached because nothing propagates)."""
    from ouroboros import peer_ssh_manager
    from ouroboros.server_boot import stop_embedded_services

    monkeypatch.setattr(peer_ssh_manager, "stop_all_for_shutdown", lambda _timeout: [])

    async def scenario() -> tuple:
        async def door_fails() -> None:
            raise OSError("the door's server failed while shutting down")

        host_server = SimpleNamespace(should_exit=False)

        async def host_serves() -> None:
            while not host_server.should_exit:
                await asyncio.sleep(0.01)

        door, host = asyncio.create_task(door_fails()), asyncio.create_task(host_serves())
        await asyncio.sleep(0.02)
        closed: list[str] = []
        boot = SimpleNamespace(peer_door_server=SimpleNamespace(should_exit=False), peer_door_task=door,
                               peer_door_listener=None, host_service_server=host_server, host_service_task=host,
                               host_service_listener=SimpleNamespace(close=lambda: closed.append("host")))
        await stop_embedded_services(boot)
        return host.done(), closed, door.done()

    host_done, closed, door_done = asyncio.run(scenario())
    assert host_done and closed == ["host"] and door_done
    assert "the peer letters door failed while stopping: OSError: the door's server failed" in caplog.text


def test_n_door_a_socket_that_cannot_be_duplicated_is_a_clear_bind_failure(windows_door, monkeypatch):
    """N-door: if Windows refuses to duplicate the door socket, the door is reported as not started (503
    ``peer_door_bind_failed``), never as listening while nothing serves."""

    class _NoDuplicate(socket.socket):
        def dup(self):
            raise OSError("WSADuplicateSocketW failed")

    sock = _NoDuplicate(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    port = sock.getsockname()[1]

    @contextlib.contextmanager
    def bound(root, *, main_port):
        try:
            yield sock, windows_door.root, f"127.0.0.1:{port}"
        finally:
            sock.close()

    monkeypatch.setattr(peer_door, "bound_peer_door_socket", bound)
    boot = SimpleNamespace(peer_door_task=None, peer_door_server=None, peer_door_listener=ExitStack())

    async def serve() -> None:
        with contextlib.suppress(OSError):
            await peer_door.serve_peer_door(windows_door.root, boot)

    try:
        asyncio.run(serve())
        status = peer_channel.door_status(windows_door.root)
        assert (status["listening"], status["error_code"]) == (False, "peer_door_bind_failed")
        assert boot.peer_door_task is None and sock.fileno() == -1 and _port_free(port)
    finally:
        peer_channel.unregister_door_status(windows_door.root)
        sock.close()


# ── R7 H2, R8 G1: every tunnel ssh.exe inherits its own handle to the Windows door's listener ──

def _door_registry(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> list:
    """The Windows door's bind path on any platform: a plain loopback listener stands in for the exclusive bind; each
    listener lent to a tunnel ``ssh.exe`` is recorded (the loan itself is ``("loan", listener)``)."""
    from ouroboros import peer_win_endpoint, platform_tcp_owner

    def listener(port: int = 0) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", port))
        sock.listen(1)
        return sock

    lent: list = []
    monkeypatch.setattr(peer_door, "_DOOR_SOCKETS", {})
    monkeypatch.setattr(platform_tcp_owner, "bind_windows_exclusive_loopback", listener)
    monkeypatch.setattr(platform_tcp_owner, "lend_listener", lambda sock: (lent.append(sock), ("loan", sock))[1])
    monkeypatch.setattr(peer_channel, "ensure_door_dir", lambda root, create=True: tmp_path)
    monkeypatch.setattr(peer_win_endpoint, "sweep_dead_descriptors", lambda root: [])
    return lent


def test_r8_g1_the_door_lends_only_a_listener_it_still_holds(tmp_path, monkeypatch):
    """G1: ``lend_door_listener`` lends the door's own listener on the rise's port (for one ``CreateProcess`` to
    inherit), and only while the door holds it: another port, or this one once the door closed it, raises
    ``DoorListenerGone`` (a retryable refusal; no tunnel is created)."""
    lent = _door_registry(tmp_path, monkeypatch)
    with peer_door._bound_windows_socket(tmp_path, main_port=None) as (sock, _door_dir, address):
        port = sock.getsockname()[1]
        assert address == f"127.0.0.1:{port}"
        assert peer_door.lend_door_listener(port) == ("loan", sock) and lent == [sock]
        with pytest.raises(peer_door.DoorListenerGone, match="no letters door listener"):
            peer_door.lend_door_listener(port + 1)
    assert sock.fileno() == -1 and peer_door._DOOR_SOCKETS == {}
    with pytest.raises(peer_door.DoorListenerGone, match=f"no letters door listener on port {port}"):
        peer_door.lend_door_listener(port)
    assert lent == [sock]


_WINDOWS_ONLY = pytest.mark.skipif(sys.platform != "win32", reason="a listener kept by another process's handle")
# A tunnel ssh.exe's stand-in: it never uses the handle it inherited, says on its stdout that it runs and its own PID (a
# redirected std handle still reaches it beside the handle list), leaves that PID in ``<stop file>.pid`` too and runs
# until its stop file appears.
_HOLDER = ("import os, sys, time\n"
           "with open(sys.argv[1] + '.tmp', 'w') as pid_file:\n"
           "    pid_file.write(str(os.getpid()))\n"
           "os.replace(sys.argv[1] + '.tmp', sys.argv[1] + '.pid')\n"
           "print('running', os.getpid(), flush=True)\n"
           "end = time.monotonic() + 300\n"
           "while not os.path.exists(sys.argv[1]) and time.monotonic() < end:\n"
           "    time.sleep(0.05)\n")


def _interpreter(argv: list[str]) -> tuple[list[str], dict[str, str]]:
    """``argv`` started by this interpreter itself, so the PID ``Popen`` reports is the one that runs the script: a venv
    ``python.exe`` (as in the qualification run) is a redirector that would run it in a second process of its own,
    which inherits the listener as well (a run-6 record named the redirectors, not the binder that created it)."""
    from ouroboros.platform_layer import direct_python_command

    command, extra = direct_python_command([sys.executable, *argv])
    return command, {**os.environ, **extra}


def _listening(port: int) -> list[int]:
    """Owner PIDs of the kernel's LISTEN rows for exactly ``127.0.0.1:port``."""
    from ouroboros import platform_tcp_owner as tcp

    return sorted(row.pid for row in tcp._read_rows(tcp._TCP_TABLE_OWNER_PID_LISTENER)
                  if row.state == tcp._MIB_TCP_STATE_LISTEN and row.laddr == ("127.0.0.1", port))


def _bind_refused(port: int, *, reuse: bool) -> bool:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if reuse:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", port))
        return False
    except OSError:
        return True
    finally:
        probe.close()


def _held_by_the_child_alone(port: int, stop, facts: dict) -> None:
    """While only the child holds the door's listener: exactly one row listens, the one ``facts["creator"]`` bound
    (the table keeps the PID that issued the bind, even after that process closed its handles or exited), no bind of
    ``127.0.0.1:port`` succeeds, and a wildcard listener on the port gets no connection for ``127.0.0.1`` (the held
    listener's backlog takes it). ``stop()`` ends the child; then the address is free and the wildcard gets those
    connections."""
    from ouroboros import platform_tcp_owner as tcp

    facts["listen_pids"] = _listening(port)
    assert facts["listen_pids"] == [facts["creator"]], f"127.0.0.1:{port} is not the door's listener alone: {facts}"
    with pytest.raises(OSError):
        tcp.bind_windows_exclusive_loopback(port).close()
    assert _bind_refused(port, reuse=False) and _bind_refused(port, reuse=True), facts
    wildcard = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        try:
            wildcard.bind(("0.0.0.0", port))
            wildcard.listen(4)
            facts["wildcard"] = "bound"
        except OSError as exc:
            facts["wildcard"] = f"refused: {exc}"
        client = socket.create_connection(("127.0.0.1", port), timeout=5)  # answered: the held listener's backlog
        try:
            if facts["wildcard"] == "bound":
                wildcard.settimeout(1.0)
                with pytest.raises(socket.timeout):
                    wildcard.accept()[0].close()
        finally:
            client.close()
        stop()
        deadline = time.monotonic() + 5
        while _listening(port):
            assert time.monotonic() < deadline, f"127.0.0.1:{port} still listens after the child ended: {facts}"
            time.sleep(0.05)
        if facts["wildcard"] == "bound":  # control: with the listener gone the wildcard gets 127.0.0.1's connections
            wildcard.settimeout(5.0)
            client = socket.create_connection(("127.0.0.1", port), timeout=5)
            accepted = wildcard.accept()[0]
            client.close()
            accepted.settimeout(5.0)
            with contextlib.suppress(OSError):
                accepted.recv(1)  # the client's FIN first: no connection is left waiting on the door's port
            accepted.close()
    finally:
        wildcard.close()
    deadline = time.monotonic() + 5
    while not _port_free(port):
        assert time.monotonic() < deadline, f"127.0.0.1:{port} was not freed: {facts}"
        time.sleep(0.05)
    print(f"H2 native: {facts}")


@_WINDOWS_ONLY
def test_r7_h2_native_a_contained_tunnel_child_alone_keeps_the_door_address(tmp_path):
    """H2 and G1, native: a child created the way a tunnel ssh.exe is (suspended, inheriting its own handle to the
    door's listener through its handle list, the loan released once ``CreateProcess`` returned, then its Job, then
    resumed) keeps exactly ``127.0.0.1:P`` listening after this process closed every handle of its own, and frees it
    within 5 s of its end. Its redirected stdout still reaches it."""
    from ouroboros import peer_win_ssh

    stop_file = tmp_path / "stop"
    command, env = _interpreter(["-c", _HOLDER, str(stop_file)])
    with peer_door._bound_windows_socket(tmp_path, main_port=None) as (sock, _door_dir, _address):
        port = sock.getsockname()[1]
        loan = peer_door.lend_door_listener(port)
        try:
            child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     **peer_win_ssh.windows_suspended_spawn_kwargs(), **loan.popen_kwargs())
        finally:
            loan.release()
        try:
            peer_win_ssh.contain_suspended_ssh(child, lambda: False)
        except BaseException:
            child.kill()
            child.wait(timeout=30)
            peer_win_ssh.release_windows_job(child)
            child.stdout.close()
            raise
    with pytest.raises(peer_door.DoorListenerGone):
        peer_door.lend_door_listener(port)  # this process holds nothing on that port any more

    def stop() -> None:
        stop_file.write_text("stop", encoding="utf-8")
        child.wait(timeout=30)

    try:
        said: list[bytes] = []
        reader = threading.Thread(target=lambda: said.append(child.stdout.readline()), daemon=True)
        reader.start()
        reader.join(30)
        assert said and said[0].split() == [b"running", str(child.pid).encode()], (said, child.pid)  # no redirector
        _held_by_the_child_alone(port, stop, {"variant": "contained", "creator": os.getpid(), "holder": child.pid})
    finally:
        if child.poll() is None:
            stop_file.write_text("stop", encoding="utf-8")
            child.wait(timeout=30)
        peer_win_ssh.release_windows_job(child)
        child.stdout.close()


# The process that binds the door, as the product does; it lends the listener to a suspended child (inherited through
# its handle list), resumes it, closes its own socket and exits. No Job: the child must outlive this parent, which
# kill-on-close would not allow. It starts the holder's interpreter itself, as the test starts this one (_interpreter).
_BINDER = """
import os, subprocess, sys
from ouroboros import peer_door, platform_layer
from ouroboros.peer_win_ssh import windows_suspended_spawn_kwargs

root, holder, stop = sys.argv[1:4]
command, extra = platform_layer.direct_python_command([sys.executable, "-c", holder, stop])
with peer_door._bound_windows_socket(root, main_port=None) as (sock, _door_dir, _address):
    port = sock.getsockname()[1]
    loan = peer_door.lend_door_listener(port)
    try:
        child = subprocess.Popen(command, env={**os.environ, **extra}, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 **windows_suspended_spawn_kwargs(), **loan.popen_kwargs())
    finally:
        loan.release()
    if not platform_layer.resume_process(child.pid):
        child.kill()
        raise SystemExit("the child could not be resumed")
print(port, child.pid, os.getpid(), flush=True)
"""


@_WINDOWS_ONLY
def test_r7_h2_native_the_door_address_outlives_the_process_that_bound_it(tmp_path):
    """H2 and G1, native: the process that bound the door has exited (every handle of its own closed by its exit too)
    while the child that inherited the listener runs: exactly ``127.0.0.1:P`` stays listening as above, and is free
    within 5 s of the child's end."""
    import _winapi

    stop_file = tmp_path / "stop"
    command, env = _interpreter(["-c", _BINDER, str(tmp_path), _HOLDER, str(stop_file)])
    binder = subprocess.Popen(command, env=env, cwd=pathlib.Path(peer_door.__file__).resolve().parents[1],
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = binder.communicate(timeout=120)
    assert binder.returncode == 0, err.decode("utf-8", "replace")
    port, pid, bound_by = (int(word) for word in out.split())
    assert bound_by == binder.pid, (bound_by, binder.pid)  # the process started is the one that bound: no redirector
    child = _winapi.OpenProcess(0x00100000 | 0x1000, False, pid)  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
    try:
        assert _winapi.GetExitCodeProcess(child) == 259, "the child must still run"  # STILL_ACTIVE
        said, deadline = pathlib.Path(f"{stop_file}.pid"), time.monotonic() + 30
        while not said.exists():
            assert time.monotonic() < deadline, "the child never said its PID"
            time.sleep(0.05)
        assert int(said.read_text(encoding="utf-8")) == pid  # the child the binder resumed runs the holder: no redirector

        def stop() -> None:
            stop_file.write_text("stop", encoding="utf-8")
            assert _winapi.WaitForSingleObject(child, 30000) == 0

        _held_by_the_child_alone(port, stop, {"variant": "binder exited", "creator": binder.pid, "holder": pid})
    finally:
        if _winapi.WaitForSingleObject(child, 0) != 0:
            stop_file.write_text("stop", encoding="utf-8")
            _winapi.WaitForSingleObject(child, 30000)
        _winapi.CloseHandle(child)


def test_p6_peer_door_endpoints_and_shapes_match_mounted_routes():
    """P6: endpoint_index.PEER_DOOR_ENDPOINTS and PEER_DOOR_SHAPES stay in lockstep with peer_door_routes()."""
    from ouroboros.gateway import endpoint_index

    mounted = {
        f"{method} {route.path}"
        for route in peer_door.peer_door_routes()
        for method in sorted(route.methods or ())
        if method != "HEAD"
    }
    indexed = set(endpoint_index.PEER_DOOR_ENDPOINTS)
    assert indexed == mounted, f"indexed={sorted(indexed)} mounted={sorted(mounted)}"
    assert set(endpoint_index.PEER_DOOR_SHAPES).issubset(indexed)
