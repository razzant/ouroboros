"""Test T7: non-interactive CLI commands for linked Ouroboroses (ouroboros/cli_peer.py)."""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import pathlib
import shutil
import socket
import tempfile
import threading
from types import SimpleNamespace

import pytest
import uvicorn
from starlette.applications import Starlette

from ouroboros import cli, cli_local_http, peer_channel, peer_door, peer_links, server_process
from ouroboros.gateway.router import collect_routes
from ouroboros.install_identity import acting_as
from ouroboros.server_auth import NetworkAuthGate
from tests._peer_letters_shared import init_control_state
from tests.test_cli_peer_local import _Loopback
from tests.test_peer_channel import UnixSocketForwarder

_POSIX_DOOR_ONLY = pytest.mark.skipif(
    not peer_channel.is_door_supported(),
    reason="POSIX Unix-domain letters door only",
)


@pytest.fixture(autouse=True)
def _only_this_installation(tmp_path, monkeypatch):
    """``ouroboros link`` reaches only the main server recorded for its data root (``cli_local_http``). Each test
    starts from an empty root of its own, and a stale URL setting names a closed port."""
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "no-server"))
    monkeypatch.setenv("OUROBOROS_URL", "http://127.0.0.1:9")
    monkeypatch.delenv("OUROBOROS_CLIENT_PORT_FILE", raising=False)


def _recorded_main_server(root: pathlib.Path, monkeypatch, answer) -> _Loopback:
    """The main server of the CLI's data root ``root``, recorded for this process, answering with ``answer``."""
    server = _Loopback(answer)
    server_process.record_service_binding(root, "main", "127.0.0.1", server.port, pid=os.getpid())
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    return server


@contextlib.contextmanager
def _running_owner_server_with_door(root: pathlib.Path, *, start_door: bool = True):
    """Run one real main HTTP server (ephemeral loopback port) + optional POSIX letters door."""
    (root / "memory").mkdir(parents=True, exist_ok=True)
    init_control_state(root, enabled=False)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.listen(64)
    binding = server_process.record_service_binding(root, "main", "127.0.0.1", port, pid=os.getpid())

    starlette_app = Starlette(routes=collect_routes(data_dir=root))
    starlette_app.state.drive_root = root
    starlette_app.state.repo_dir = pathlib.Path(__file__).resolve().parents[1]
    gate = NetworkAuthGate(starlette_app)

    async def _scoped(scope, receive, send):
        with acting_as(root):
            await gate(scope, receive, send)

    ready = threading.Event()
    stop_ev = threading.Event()
    boot = SimpleNamespace(peer_door_task=None, peer_door_server=None, peer_door_listener=contextlib.ExitStack())
    err: list[BaseException] = []

    def _run():
        async def _main():
            from ouroboros.server_boot import stop_embedded_services
            from ouroboros.server_process import _embedded_uvicorn_server

            main_srv = _embedded_uvicorn_server(uvicorn.Config(_scoped, log_level="warning", log_config=None))
            main_task = asyncio.create_task(main_srv.serve(sockets=[sock]))
            try:
                if start_door:
                    await peer_door.serve_peer_door(root, boot)
            except BaseException as exc:  # noqa: BLE001
                err.append(exc)
            finally:
                ready.set()
            while not stop_ev.is_set():
                await asyncio.sleep(0.02)
            main_srv.should_exit = True
            with contextlib.suppress(Exception):
                await asyncio.wait_for(main_task, timeout=5.0)
            await stop_embedded_services(boot)

        asyncio.run(_main())

    thread = threading.Thread(target=_run, name="test-cli-peer-srv", daemon=True)
    thread.start()
    assert ready.wait(timeout=10.0)
    if err:
        raise err[0]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        stop_ev.set()
        thread.join(timeout=10.0)
        with contextlib.suppress(OSError):
            sock.close()
        server_process.clear_service_binding(root, "main", binding)


def _run_cli(capsys, argv: list[str]) -> tuple[int, str, str]:
    code = cli.main(argv)
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@_POSIX_DOOR_ONLY
def test_t7_cli_link_lifecycle_json_and_pending_code(tmp_path, monkeypatch, capsys):
    """link invite --remote, show (pending code + list), confirm, revoke work non-interactively with --json."""
    short_dir = pathlib.Path(tempfile.mkdtemp(prefix="obcli-", dir="/tmp"))
    try:
        root_b = short_dir / "b" / "data"
        root_a = short_dir / "a" / "data"
        (root_a / "memory").mkdir(parents=True)
        init_control_state(root_a, enabled=False)

        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root_b))
        with _running_owner_server_with_door(root_b, start_door=True):
            # 1. link invite --remote --may-start --json
            rc, out, _ = _run_cli(capsys, [
                "link", "invite", "--remote", "--may-start",
                "--label", "Laptop", "--own-label", "ServerB", "--note", "Run checks", "--json",
            ])
            assert rc == 0, out
            invited = json.loads(out)
            assert invited["invite"].startswith("ouroboros-invite:2:"), invited
            assert invited["remote"] is True and invited["door_dir"]
            link_id = invited["link_id"]

            # 2. A accepts via channel forwarder -> link on B is pending with 6-digit code.
            peer_channel.ensure_door_dir(root_a, create=True)
            sess = peer_channel.next_channel_session()
            door_b = pathlib.Path(peer_channel.door_status(root_b)["socket_path"])
            sock_l = peer_channel.opener_socket_path(root_a, link_id)
            sock_r = peer_channel.receiver_socket_path(root_b, link_id, sess)
            fwd_l = UnixSocketForwarder(sock_l, door_b, mode="forward")
            fwd_r = UnixSocketForwarder(sock_r, door_b, mode="forward")  # placeholder socket for introduce lstat
            try:
                with acting_as(root_a):
                    accepted_a = peer_links.accept_invite(root_a, invited["invite"], session=sess,
                                                          label="ServerB", own_label="Laptop", may_start=False)
            finally:
                fwd_l.close()
                fwd_r.close()

            # 3. link show <link_id> --json returns pending 6-digit verification code!
            rc, out, _ = _run_cli(capsys, ["link", "show", link_id, "--json"])
            assert rc == 0, out
            shown = json.loads(out)["link"]
            assert shown["link_id"] == link_id
            assert shown["code"] == accepted_a["code"] and len(shown["code"]) == 6
            assert shown["code_check"] == "pending"

            # 4. link confirm <link_id> --json confirms and activates.
            rc, out, _ = _run_cli(capsys, ["link", "confirm", link_id, "--json"])
            assert rc == 0, out
            confirmed = json.loads(out)
            assert confirmed["code_check"] == "confirmed" and confirmed["state"] == "active"

            # 5. link show --json lists all links with channel metadata.
            rc, out, _ = _run_cli(capsys, ["link", "show", "--json"])
            assert rc == 0, out
            listed = json.loads(out)["links"]
            assert len(listed) == 1 and listed[0]["link_id"] == link_id and listed[0]["transport"] == "channel"

            # 6. link revoke <link_id> --json revokes.
            rc, out, _ = _run_cli(capsys, ["link", "revoke", link_id, "--json"])
            assert rc == 0, out
            revoked = json.loads(out)
            assert revoked["state"] == "removed" and revoked["revoked_at"]
            for selector, key in (([link_id], "link"), ([], "links")):
                rc, out, _ = _run_cli(capsys, ["link", "show", *selector, "--json"])
                assert rc == 0, out
                shown = json.loads(out)[key]
                shown = shown[0] if isinstance(shown, list) else shown
                assert shown["state"] == "removed", shown
                rc, out, _ = _run_cli(capsys, ["link", "show", *selector])
                assert rc == 0 and "state=removed" in out, out

            # 7. Unknown link returns non-zero exit code + typed refusal JSON.
            rc, out, _ = _run_cli(capsys, ["link", "show", "0" * 32, "--json"])
            assert rc != 0
            err_payload = json.loads(out)
            assert err_payload["ok"] is False and err_payload["refusal_code"] == "link_unknown"
    finally:
        shutil.rmtree(short_dir, ignore_errors=True)


def test_t7_cli_typed_refusals_when_door_stopped_or_unsupported(tmp_path, monkeypatch, capsys):
    """Typed non-zero refusals while no door that hosts an invitation runs, and on a system that has none."""
    root = tmp_path / "nodoor" / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    with _running_owner_server_with_door(root, start_door=False):
        # The door of this system's own invitation (POSIX door, TLS door on Windows) is not running -> typed refusal
        rc, out, _ = _run_cli(capsys, ["link", "invite", "--remote", "--json"])
        assert rc != 0
        payload = json.loads(out)
        assert payload["ok"] is False and payload["refusal_code"] == "peer_door_not_running", payload

        # Neither Unix-domain sockets nor Windows -> peer_door_unsupported
        monkeypatch.setattr(peer_links, "remote_invite_version", lambda: 2)
        monkeypatch.setattr(peer_channel, "is_door_supported", lambda: False)
        rc2, out2, _ = _run_cli(capsys, ["link", "invite", "--remote", "--json"])
        assert rc2 != 0
        payload2 = json.loads(out2)
        assert payload2["ok"] is False and payload2["refusal_code"] == "peer_door_unsupported", payload2


def test_cli_link_show_keeps_the_pairing_read_when_places_cannot_be_read(monkeypatch, capsys):
    """A failed place read must not discard an already-observed pairing code or print two JSON objects."""
    from ouroboros.cli import CLIError

    link_id = "a" * 32
    pairing = {"link_id": link_id, "place_id": "place-1", "code": "123456", "code_check": "pending"}

    class _FakeClient:
        def request(self, method: str, path: str, body=None):
            if path == f"/api/peer-links/{link_id}":
                return {"link": pairing}
            if path == "/api/places":
                err = CLIError("places unavailable")
                err.status_code = 503
                err.payload = {"error": "places_unreadable", "refusal_code": "places_unreadable"}
                raise err
            raise AssertionError(f"unexpected call: {method} {path}")

    monkeypatch.setattr(cli_local_http, "owner_client", lambda: _FakeClient())
    rc, out, _ = _run_cli(capsys, ["link", "show", link_id, "--json"])
    assert rc == 0, (rc, out)
    assert json.loads(out) == {"link": pairing, "place": None, "place_error": "places_unreadable"}


def test_cli_link_show_does_not_replace_pairing_code_with_place_projection(monkeypatch, capsys):
    link_id = "b" * 32
    pairing = {"link_id": link_id, "place_id": "place-1", "code": "", "code_check": "pending"}

    class _FakeClient:
        def request(self, method: str, path: str, body=None):
            if path == f"/api/peer-links/{link_id}":
                return {"link": pairing}
            if path == "/api/places":
                return {"places": [{"connector": "ouroboros", "place_id": "place-1", "state": "active",
                                    "link": {"link_id": link_id, "code": "654321", "code_check": "confirmed"}}]}
            raise AssertionError(f"unexpected call: {method} {path}")

    monkeypatch.setattr(cli_local_http, "owner_client", lambda: _FakeClient())
    rc, out, _ = _run_cli(capsys, ["link", "show", link_id, "--json"])
    assert rc == 0, (rc, out)
    link = json.loads(out)["link"]
    assert (link["code"], link["code_check"], link["state"]) == ("", "pending", "active")


def test_t7_cli_has_no_accept_or_channel_subcommands():
    """Delivery 1 CLI omits link accept and link channel."""
    parser = cli.build_parser()
    for removed in ("accept", "channel"):
        with pytest.raises(SystemExit):
            parser.parse_args(["link", removed])


def test_the_help_of_a_remote_invitation_names_the_version_of_each_system(capsys):
    """Astra #19: ``--remote`` writes a v2 invitation on macOS or Linux and a v3 one on Windows."""
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["link", "invite", "--help"])
    words = " ".join(capsys.readouterr().out.split())
    assert "v2 on macOS or Linux, v3 on Windows" in words and "(v2)" not in words


def test_p1_cli_link_show_excludes_unlinked_places_and_reports_unreadable_registry(monkeypatch, capsys):
    """P1: link show lists only real link records (never substituting conversation_id for an unlinked
    residual place) and preserves a typed error when peer_links.json is unreadable."""

    unlinked_place = {
        "place_id": "place-residual", "connector": "ouroboros", "label": "RefusedPeer",
        "conversation_id": "deadbeef" * 4, "state": "paused",
        "link": None, "peer": {"mine": True, "may_start": False},
        "peer_effective": {"messages": False, "assignments": False, "reason": "unlinked"},
    }
    real_place = {
        "place_id": "place-real", "connector": "ouroboros", "label": "RealPeer",
        "conversation_id": "1" * 32, "state": "active",
        "link": {"link_id": "1" * 32, "code": "654321", "code_check": "confirmed",
                 "peer_install_id": "inst-p", "created_at": "2026-11-27T00:00:00Z", "revoked_at": ""},
        "peer": {"mine": True, "may_start": True},
        "peer_effective": {"messages": True, "assignments": True, "reason": ""},
    }
    unreadable_place = {
        "place_id": "place-err", "connector": "ouroboros", "label": "Corrupt",
        "conversation_id": "2" * 32, "state": "active",
        "link": None, "peer": {"mine": True, "may_start": False},
        "peer_effective": {"messages": None, "assignments": None, "reason": "unknown"},
    }

    # Case 1: unlinked residual place is excluded; only real link is returned.
    class _ClientList:
        def request(self, method, path, body=None):
            assert method == "GET" and path == "/api/places"
            return {"places": [unlinked_place, real_place]}

    monkeypatch.setattr(cli_local_http, "owner_client", lambda: _ClientList())
    rc, out, _ = _run_cli(capsys, ["link", "show", "--json"])
    assert rc == 0, out
    links = json.loads(out)["links"]
    assert [row["link_id"] for row in links] == ["1" * 32], links

    # Case 2: unreadable peer_links.json yields typed nonzero error, not empty list or fake link_id.
    class _ClientUnreadable:
        def request(self, method, path, body=None):
            return {"places": [unreadable_place]}

    monkeypatch.setattr(cli_local_http, "owner_client", lambda: _ClientUnreadable())
    rc2, out2, _ = _run_cli(capsys, ["link", "show", "--json"])
    assert rc2 != 0, (rc2, out2)
    payload2 = json.loads(out2)
    assert payload2["ok"] is False and payload2["refusal_code"] == "peer_links_unreadable", payload2


def _broken_after_health(broken):
    """Answer ``/api/health``; every other request gets ``broken`` (raw bytes, ``"reset"`` or no answer)."""
    return lambda method, path, body: (200, {}, b'{"ok": true}') if path == "/api/health" else broken


def test_p2_cli_peer_handles_interrupted_http_response_with_typed_json(tmp_path, monkeypatch, capsys):
    """P2: IncompleteRead / RemoteDisconnected / ConnectionResetError emit one typed JSON error
    with nonzero exit and mark mutating POSTs as outcome='unknown'."""
    partial = b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 64\r\n\r\n{"partial":'
    for broken in (partial, None, "reset"):  # IncompleteRead, RemoteDisconnected, ConnectionResetError
        server = _recorded_main_server(tmp_path / "data", monkeypatch, _broken_after_health(broken))
        try:
            # Mutating POST (link revoke): typed JSON, nonzero exit, outcome='unknown'.
            rc_post, out_post, _ = _run_cli(capsys, ["link", "revoke", "a" * 32, "--json"])
            assert rc_post != 0, (rc_post, out_post)
            post_body = json.loads(out_post)
            assert post_body["ok"] is False and post_body["error"] == "response_interrupted", post_body
            assert post_body.get("outcome") == "unknown", post_body

            # Read-only GET (link show): typed JSON, nonzero exit.
            rc_get, out_get, _ = _run_cli(capsys, ["link", "show", "--json"])
            assert rc_get != 0, (rc_get, out_get)
            get_body = json.loads(out_get)
            assert get_body["ok"] is False and get_body["error"] == "response_interrupted", get_body
        finally:
            server.close()


def test_c2_cli_peer_truncated_http_error_body_reports_response_interrupted(tmp_path, monkeypatch, capsys):
    """C2: Truncated/interrupted HTTP error body (a 503 whose body breaks off: IncompleteRead) is caught cleanly
    as StreamInterruptedCLIError with status_code preserved and emits typed JSON."""
    truncated = (b'HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: 64\r\n\r\n'
                 b'{"error": "partial')
    server = _recorded_main_server(tmp_path / "data", monkeypatch, _broken_after_health(truncated))
    try:
        rc_post, out_post, _ = _run_cli(capsys, ["link", "revoke", "b" * 32, "--json"])
        assert rc_post == 2, (rc_post, out_post)
        post_body = json.loads(out_post)
        assert post_body["ok"] is False and post_body["error"] == "response_interrupted", post_body
        assert post_body.get("status") == 503 and post_body.get("outcome") == "unknown", post_body

        rc_get, out_get, _ = _run_cli(capsys, ["link", "show", "--json"])
        assert rc_get == 2, (rc_get, out_get)
        get_body = json.loads(out_get)
        assert get_body["ok"] is False and get_body["error"] == "response_interrupted", get_body
        assert get_body.get("status") == 503 and "outcome" not in get_body, get_body
    finally:
        server.close()
