"""``ouroboros link ...`` reaches only this installation's own main server (``cli_local_http``, ``cli_peer``).

The port comes from the live ``main`` service binding of this data root, and the dial is literal ``127.0.0.1``.
No proxy, redirect, ``--url``, ``OUROBOROS_URL``, port file, default port or launcher record is used. On Windows
the connection must have been accepted by the recorded server process (pid and birth) before the first byte is
sent; other listeners on the port do not decide that. Output JSON is ASCII, ``--label-b64`` carries a label
through any shell, ``link door`` reads the TLS door, and an invocation creates no file. The Windows main
listener probes and binds its port with ``SO_EXCLUSIVEADDRUSE`` (``server_entrypoint``).

Each test points ``OUROBOROS_URL`` at a recording listener of its own: code that still read it reaches that
listener, so its bytes are counted instead of going to any other server on this computer.
"""
from __future__ import annotations

import base64
import contextlib
import errno
import http.client
import json
import os
import pathlib
import socket
import stat
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from types import SimpleNamespace

import pytest

from ouroboros import cli, platform_layer, platform_tcp_owner, server_entrypoint, server_process
from ouroboros.platform_tcp_owner import TcpRow
from ouroboros.process_custody import process_fingerprint

_REPO = pathlib.Path(__file__).resolve().parents[1]
_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="live Winsock options and the Win32 TCP table")
_LISTEN, _ESTAB = 2, 5
_SERVER, _OTHER, _BIRTH = 4242, 777, "133700000000000000"
_EXCLUSIVE = getattr(socket, "SO_EXCLUSIVEADDRUSE", -5)  # Winsock's ~SO_REUSEADDR
_LINK = "c" * 32
_PAIRING = {"link_id": _LINK, "place_id": "place-1", "code": "123456", "code_check": "pending"}
_DOOR = {"transport": "win_tls", "door_port": 50123, "socket_path": "", "door_cert_sha256": "ab" * 32}
_PLACE_LABEL = "Сервер Антона"
_COMMANDS = {  # argv -> its requests, each sent after its own /api/health
    "invite": (["link", "invite", "--remote", "--json"], [("POST", "/api/peer-links/invite")]),
    "show": (["link", "show", _LINK, "--json"], [("GET", f"/api/peer-links/{_LINK}"), ("GET", "/api/places")]),
    "list": (["link", "show", "--json"], [("GET", "/api/places")]),
    "confirm": (["link", "confirm", _LINK, "--json"], [("POST", f"/api/peer-links/{_LINK}/confirm")]),
    "revoke": (["link", "revoke", _LINK, "--json"], [("POST", f"/api/peer-links/{_LINK}/revoke")]),
    "door": (["link", "door", "--json"], [("GET", "/api/peer-links/door")]),
}


class _Loopback:
    """A listener on ``127.0.0.1`` that records each accepted connection (peer, every byte received) and answers
    with ``answer(method, path, body) -> (status, headers, body)``, raw bytes sent as they are, ``"reset"`` (an
    abortive close), or ``None`` (closed unanswered)."""

    def __init__(self, answer=None, sock: socket.socket | None = None) -> None:
        self.answer, self.connections, self._busy, self._events = answer, [], 0, 0
        self._sock = sock or socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sock is None:
            self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self._sock.settimeout(0.05)
        self.port = self._sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, name="cli-peer-local-listener", daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set() and self._sock.fileno() != -1:
            try:
                conn, peer = self._sock.accept()
            except OSError:  # the accept timeout
                continue
            self._busy, self._events = self._busy + 1, self._events + 1
            try:
                with conn:
                    self._handle(conn, peer)
            finally:
                self._busy, self._events = self._busy - 1, self._events + 1

    def _handle(self, conn: socket.socket, peer) -> None:
        record = {"peer": tuple(peer[:2]), "raw": b"", "method": "", "path": "", "body": b""}
        self.connections.append(record)
        conn.settimeout(2.0)
        data = b""
        try:
            while b"\r\n\r\n" not in data:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                data += chunk
            head, sep, body = data.partition(b"\r\n\r\n")
            if sep:
                request_line, *lines = head.decode("latin-1").split("\r\n")
                headers = {name.strip().lower(): value.strip()
                           for name, _, value in (line.partition(":") for line in lines)}
                while len(body) < int(headers.get("content-length") or 0):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    body += chunk
                method, path = request_line.split(" ")[:2]
                record.update(method=method, path=path, body=body)
                data = head + sep + body
        except OSError:
            pass
        record["raw"] = data
        asked = self.answer and record["method"]
        reply = self.answer(record["method"], record["path"], record["body"]) if asked else None
        if reply is None:
            return
        if reply == "reset":
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            return
        if isinstance(reply, bytes):
            with contextlib.suppress(OSError):
                conn.sendall(reply)
            return
        status, extra, payload = reply
        headers = {"Content-Type": "application/json", "Content-Length": str(len(payload)), "Connection": "close",
                   **extra}
        head = "\r\n".join([f"HTTP/1.1 {status} {http.client.responses.get(status, 'Status')}",
                            *(f"{name}: {value}" for name, value in headers.items())])
        with contextlib.suppress(OSError):
            conn.sendall(head.encode("latin-1") + b"\r\n\r\n" + payload)

    def settle(self, quiet: float = 0.25, limit: float = 5.0) -> list[dict]:
        """The connections, once no new one has arrived for ``quiet`` seconds."""
        end = time.monotonic() + limit
        while time.monotonic() < end:
            seen = self._events
            time.sleep(quiet)
            if seen == self._events and not self._busy:
                break
        return self.connections

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2)
        self._sock.close()


@pytest.fixture
def loopback():
    made: list[_Loopback] = []

    def make(answer=None, sock: socket.socket | None = None) -> _Loopback:
        made.append(_Loopback(answer, sock))
        return made[-1]

    yield make
    for server in made:
        server.close()


@pytest.fixture(autouse=True)
def installation(tmp_path, monkeypatch, loopback):
    """A fresh data root, with ``OUROBOROS_URL`` naming a recording listener that has to stay untouched."""
    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.delenv("OUROBOROS_CLIENT_PORT_FILE", raising=False)
    decoy = loopback()
    monkeypatch.setenv("OUROBOROS_URL", decoy.url)
    return SimpleNamespace(root=root, decoy=decoy)


def _owner(method: str, path: str, body: bytes):
    """This installation's main server answering the link commands."""
    answers = {
        ("GET", "/api/health"): {"status": "ok"},
        ("POST", "/api/peer-links/invite"): {"link_id": _LINK, "invite": "ouroboros-invite:2:example",
                                             "expires_at": "2026-12-08T12:15:00Z", "remote": True,
                                             "door_dir": "/tmp/door"},
        ("GET", f"/api/peer-links/{_LINK}"): {"link": _PAIRING},
        ("GET", "/api/places"): {"places": [{"connector": "ouroboros", "place_id": "place-1", "label": _PLACE_LABEL,
                                             "state": "active", "link": {"link_id": _LINK, "code": "123456",
                                                                         "code_check": "pending"}}]},
        ("POST", f"/api/peer-links/{_LINK}/confirm"): {"link_id": _LINK, "code": "123456", "code_check": "confirmed",
                                                        "state": "active"},
        ("POST", f"/api/peer-links/{_LINK}/revoke"): {"link_id": _LINK, "state": "removed",
                                                       "revoked_at": "2026-12-08T12:00:00Z"},
        ("GET", "/api/peer-links/door"): _DOOR,
    }
    if (method, path) in answers:
        return 200, {}, json.dumps(answers[(method, path)], ensure_ascii=False).encode("utf-8")
    return 404, {}, b'{"error": "not_found"}'


def _record_main(root: pathlib.Path, port: int, host: str = "127.0.0.1") -> dict:
    """The main server binding, recorded as the server records it, for this test process."""
    return server_process.record_service_binding(root, "main", host, port, pid=os.getpid())


def _cli(capsys, argv: list[str]) -> tuple[int, str, str]:
    try:
        code = cli.main(argv)
    except SystemExit as exc:  # argparse refusing an unknown command or option
        code = exc.code if isinstance(exc.code, int) else 2
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _simulated_windows(monkeypatch, port: int, owners: list[int]) -> list[dict]:
    """Run the CLI's Windows path on any platform. The recorded main server is pid ``_SERVER``; ``owners`` names,
    per connection in order, the process the TCP table shows as having accepted it. A listener of another process
    on ``0.0.0.0:port`` is always in the table and must not decide the check either way."""
    binding = {"pid": _SERVER, "host": "127.0.0.1", "port": port,
               "fingerprint": {"source": "windows_creation_time", "creation_time": _BIRTH}}
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(server_process, "read_verified_service_binding", lambda _root, service="main": dict(binding))
    real, calls = platform_tcp_owner.verify_windows_loopback_tcp_peer, []

    def verify(**kw):
        owner = owners[min(len(calls), len(owners) - 1)]
        calls.append(kw)
        rows = [TcpRow(_LISTEN, ("127.0.0.1", port), ("0.0.0.0", 0), _SERVER),
                TcpRow(_LISTEN, ("0.0.0.0", port), ("0.0.0.0", 0), _OTHER),
                TcpRow(_ESTAB, ("127.0.0.1", port), ("127.0.0.1", kw["local_port"]), owner),
                TcpRow(_ESTAB, ("127.0.0.1", kw["local_port"]), ("127.0.0.1", port), os.getpid())]
        return real(**{**kw, "deadline_sec": 0.0, "read_rows": lambda: rows,
                       "birth_of": lambda pid: _BIRTH if pid == _SERVER else ""})

    monkeypatch.setattr(platform_tcp_owner, "verify_windows_loopback_tcp_peer", verify)
    return calls


@pytest.mark.parametrize("recorded", ["absent", "replaced", "launcher_only"])
def test_without_a_live_main_binding_no_link_command_connects_anywhere(recorded, installation, loopback, capsys,
                                                                       monkeypatch):
    """Only the live recorded main server is a target: no default port, port file, launcher record or
    ``OUROBOROS_URL`` stands in for it, so every command ends as ``server_unreachable`` with no connection."""
    owner, state = loopback(_owner), installation.root / "state"
    if recorded == "replaced":  # the recorded identity no longer names a running process
        binding = _record_main(installation.root, owner.port)
        binding["fingerprint"].update({"creation_time": "1"} if os.name == "nt" else process_fingerprint(os.getppid()))
        (state / "server_port.bindings.json").write_text(json.dumps({"main": binding}), encoding="utf-8")
    if recorded == "launcher_only":
        (state / "server_port").write_text(str(owner.port), encoding="utf-8")
        monkeypatch.setenv("OUROBOROS_PORT_FILE", str(state / "server_port"))
        (state / "server_process.json").write_text(json.dumps(
            {"pid": os.getpid(), "port": owner.port, "server_path": sys.argv[0] or "pytest"}), encoding="utf-8")
    results = {name: _cli(capsys, argv) for name, (argv, _) in _COMMANDS.items()}
    assert installation.decoy.settle() == [] and owner.settle() == [], "a link command connected without a live binding"
    for name, (code, out, _err) in results.items():
        payload = json.loads(out)
        assert code == 2 and payload["refusal_code"] == "server_unreachable", (name, code, payload)
        assert payload["ok"] is False and "outcome" not in payload, (name, payload)


@pytest.mark.parametrize("name", sorted(_COMMANDS))
@pytest.mark.parametrize("refused_at", ["health", "request"])
def test_on_windows_a_connection_another_process_accepted_receives_no_byte(name, refused_at, installation, loopback,
                                                                           capsys, monkeypatch):
    """Each request has its own connection, checked before its first byte: one the recorded main server did not
    accept is closed unused, and the command is ``server_unreachable`` (nothing was sent, so no unknown outcome)."""
    server = loopback(_owner)
    monkeypatch.setenv("OUROBOROS_URL", server.url)  # code that still read it would send its bytes there
    answered = 0 if refused_at == "health" else 1
    calls = _simulated_windows(monkeypatch, server.port, [_SERVER] * answered + [_OTHER])
    code, out, _ = _cli(capsys, _COMMANDS[name][0])
    sent = [connection["raw"] for connection in server.settle()]
    assert len(sent) == answered + 1 and sent[answered] == b"", sent
    assert all(raw.startswith(b"GET /api/health HTTP/1.1\r\n") for raw in sent[:answered]), sent
    payload = json.loads(out)
    assert code == 2 and payload["refusal_code"] == "server_unreachable" and "outcome" not in payload, payload
    assert [call["require_sole_listener"] for call in calls] == [False] * len(sent)
    assert {(call["remote_port"], call["expected_pid"], call["expected_birth"]) for call in calls} == {
        (server.port, _SERVER, _BIRTH)}


def test_on_windows_the_place_read_of_link_show_is_checked_like_every_request(installation, loopback, capsys,
                                                                             monkeypatch):
    server = loopback(_owner)
    monkeypatch.setenv("OUROBOROS_URL", server.url)
    _simulated_windows(monkeypatch, server.port, [_SERVER, _SERVER, _OTHER])
    code, out, _ = _cli(capsys, _COMMANDS["show"][0])
    sent = [connection["raw"] for connection in server.settle()]
    assert len(sent) == 3 and sent[2] == b"", sent
    assert sent[1].startswith(f"GET /api/peer-links/{_LINK} HTTP/1.1\r\n".encode()), sent
    assert code == 0 and json.loads(out) == {"link": _PAIRING, "place": None, "place_error": "server_unreachable"}


def test_on_windows_other_listeners_on_the_port_do_not_refuse_the_recorded_server(installation, loopback, capsys,
                                                                                 monkeypatch):
    """The accepted connection's owner decides; a listener of another process on ``0.0.0.0:port`` is in the
    table throughout and every command still completes. Each request follows its own ``/api/health``."""
    server = loopback(_owner)
    monkeypatch.setenv("OUROBOROS_URL", server.url)
    calls = _simulated_windows(monkeypatch, server.port, [_SERVER])
    for name, (argv, requests) in _COMMANDS.items():
        before = len(server.settle())
        code, out, _ = _cli(capsys, argv)
        assert code == 0 and out.isascii(), (name, out)
        expected = [step for request in requests for step in (("GET", "/api/health"), request)]
        assert [(c["method"], c["path"]) for c in server.settle()[before:]] == expected, name
    assert len(calls) == len(server.connections)


def test_link_requests_use_no_proxy_from_the_environment_or_the_system(installation, loopback, capsys, monkeypatch):
    owner, proxy = loopback(_owner), loopback()
    _record_main(installation.root, owner.port)
    monkeypatch.setenv("OUROBOROS_URL", owner.url)  # an older discovery reaches the same server, through the proxy
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(key, proxy.url)
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(key, raising=False)
    # the system's proxy settings (on Windows the registry)
    monkeypatch.setattr(urllib.request, "getproxies", lambda: {"http": proxy.url, "https": proxy.url})
    monkeypatch.setattr(urllib.request, "_opener", None)
    results = {name: _cli(capsys, _COMMANDS[name][0]) for name in ("invite", "show", "door")}
    assert proxy.settle() == [], "a link request went to a proxy"
    assert {name: result[0] for name, result in results.items()} == {"invite": 0, "show": 0, "door": 0}, results
    paths = [connection["path"] for connection in owner.settle()]
    assert paths[:2] == ["/api/health", "/api/peer-links/invite"] and "/api/peer-links/door" in paths


def test_a_redirect_is_refused_and_never_followed(installation, loopback, capsys, monkeypatch):
    elsewhere = loopback(_owner)

    def redirecting(method, path, body):
        if path == "/api/health":
            return _owner(method, path, body)
        return 302, {"Location": elsewhere.url + path}, b""

    owner = loopback(redirecting)
    _record_main(installation.root, owner.port)
    monkeypatch.setenv("OUROBOROS_URL", owner.url)
    results = {name: _cli(capsys, _COMMANDS[name][0]) for name in ("invite", "show", "list", "door")}
    assert elsewhere.settle() == [], "a redirect was followed"
    for name, (code, out, _err) in results.items():
        payload = json.loads(out)
        assert code == 1 and payload["refusal_code"] == "request_failed" and payload["status"] == 302, (name, payload)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "localhost", "::1"])
def test_link_commands_dial_literal_127_0_0_1_whatever_host_is_recorded_or_named(host, installation, loopback, capsys,
                                                                                  monkeypatch):
    owner = loopback(_owner)
    _record_main(installation.root, owner.port, host=host)
    monkeypatch.setenv("OUROBOROS_URL", f"http://localhost:{installation.decoy.port}")
    resolved, real = [], socket.getaddrinfo

    def getaddrinfo(name, *args, **kwargs):
        resolved.append(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
    code, out, _ = _cli(capsys, _COMMANDS["show"][0])
    assert resolved == [] and installation.decoy.settle() == [], resolved
    assert code == 0, out
    assert {connection["peer"][0] for connection in owner.settle()} == {"127.0.0.1"}


_LABELS = {"cyrillic": "Ноутбук Антона", "quotes": 'say "hi" & \'bye\'', "cmd": "%COMSPEC% %PATH% !x! ^& ^|",
           "sh": "a | b > c $(whoami) `id`; d", "emoji-480-bytes": "😀" * 120, "cyrillic-512-bytes": "я" * 256}


@pytest.mark.parametrize("label", list(_LABELS.values()), ids=list(_LABELS))
@pytest.mark.parametrize("padded", [False, True])
def test_label_b64_carries_a_label_through_any_shell_unchanged(label, padded, installation, loopback, capsys,
                                                               monkeypatch):
    owner = loopback(_owner)
    _record_main(installation.root, owner.port)
    monkeypatch.setenv("OUROBOROS_URL", owner.url)
    encoded = base64.urlsafe_b64encode(label.encode("utf-8")).decode("ascii")
    argv = ["link", "invite", "--remote", "--label-b64", encoded if padded else encoded.rstrip("="), "--json"]
    code, out, _ = _cli(capsys, argv)
    assert code == 0 and out.isascii(), out
    invites = [c for c in owner.settle() if c["path"] == "/api/peer-links/invite"]
    assert len(invites) == 1 and json.loads(invites[0]["body"])["label"] == label


_MALFORMED = {"514-bytes": base64.urlsafe_b64encode(("я" * 257).encode("utf-8")).decode("ascii"),
              "space-and-bang": "not base64!", "standard-alphabet": "ab+/", "one-char-tail": "abcde",
              "three-pads": "YQ===", "not-utf8": base64.urlsafe_b64encode(b"\xff\xfe").decode("ascii")}


@pytest.mark.parametrize("value", list(_MALFORMED.values()), ids=list(_MALFORMED))
def test_label_b64_refuses_oversize_or_malformed_input_before_any_request(value, installation, loopback, capsys,
                                                                          monkeypatch):
    owner = loopback(_owner)
    _record_main(installation.root, owner.port)
    monkeypatch.setenv("OUROBOROS_URL", owner.url)
    code, out, _ = _cli(capsys, ["link", "invite", "--remote", "--label-b64", value, "--json"])
    assert owner.settle() == [], "a malformed label was sent"
    payload = json.loads(out)
    assert code == 2 and payload["refusal_code"] == "invalid_request" and out.isascii(), payload


def test_label_and_label_b64_are_exclusive():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["link", "invite", "--label", "x", "--label-b64", "eA"])


def test_link_json_output_is_ascii_for_answers_and_refusals(installation, loopback, capsys, monkeypatch):
    detail = "Коды не совпали: «123456» ≠ «654321»"

    def answer(method, path, body):
        if path.endswith("/confirm"):
            return 409, {}, json.dumps({"error": "remote_code_mismatch", "refusal_code": "remote_code_mismatch",
                                        "detail": detail}, ensure_ascii=False).encode("utf-8")
        return _owner(method, path, body)

    owner = loopback(answer)
    _record_main(installation.root, owner.port)
    monkeypatch.setenv("OUROBOROS_URL", owner.url)
    code, out, _ = _cli(capsys, _COMMANDS["list"][0])
    assert code == 0 and out.isascii(), out
    assert json.loads(out)["links"][0]["peer_label"] == _PLACE_LABEL
    code, out, _ = _cli(capsys, _COMMANDS["confirm"][0])
    assert code == 1 and out.isascii(), out
    assert json.loads(out)["detail"] == detail


def test_link_door_reports_the_tls_door_or_its_typed_refusal(installation, loopback, capsys, monkeypatch):
    running = [True]

    def answer(method, path, body):
        if path == "/api/peer-links/door" and not running[0]:
            return 503, {}, json.dumps({"error": "peer_door_not_running", "refusal_code": "peer_door_not_running",
                                        "detail": "the TLS letters door is not running"}).encode("utf-8")
        return _owner(method, path, body)

    owner = loopback(answer)
    _record_main(installation.root, owner.port)
    monkeypatch.setenv("OUROBOROS_URL", owner.url)
    code, out, _ = _cli(capsys, _COMMANDS["door"][0])
    assert code == 0 and json.loads(out) == _DOOR, out
    running[0] = False
    code, out, _ = _cli(capsys, _COMMANDS["door"][0])
    payload = json.loads(out)
    assert code == 1 and payload["refusal_code"] == "peer_door_not_running" and payload["status"] == 503, payload
    code, out, err = _cli(capsys, ["link", "door"])
    assert code == 1 and out == "" and "peer_door_not_running" in err


def test_the_door_route_reads_the_running_tls_door_and_refuses_when_none_runs(tmp_path):
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros import peer_channel
    from ouroboros.gateway.peer_letters_api import peer_owner_routes

    root = tmp_path / "door-data"
    root.mkdir()
    app = Starlette(routes=peer_owner_routes())
    app.state.drive_root = root
    with TestClient(app) as client:
        try:
            peer_channel.unregister_tls_door_status(root)
            stopped = client.get("/api/peer-links/door")
            peer_channel.register_tls_door_status(root, listening=True, door_port=50123, transport="win_tls",
                                                  door_cert_sha256="ab" * 32)
            running = client.get("/api/peer-links/door")
            peer_channel.register_tls_door_status(root, listening=False, error_code="peer_door_bind_failed",
                                                  error="the door port could not be bound")
            failed = client.get("/api/peer-links/door")
        finally:
            peer_channel.unregister_tls_door_status(root)
    assert stopped.status_code == 503 and stopped.json()["refusal_code"] == "peer_door_not_running", stopped.text
    assert running.status_code == 200 and running.json() == _DOOR, running.text
    assert running.headers["cache-control"] == "no-store"
    assert failed.status_code == 503 and failed.json()["refusal_code"] == "peer_door_bind_failed", failed.text


def test_link_commands_refuse_an_explicit_url(installation, loopback, capsys):
    other = loopback(_owner)
    code, out, _ = _cli(capsys, ["--url", other.url, "link", "show", "--json"])
    assert other.settle() == [], "--url was used"
    payload = json.loads(out)
    assert code == 2 and payload["refusal_code"] == "invalid_request", payload


_DRIVER = """
import contextlib, io, json, sys
from ouroboros import cli
results = []
for argv in json.loads(sys.argv[1]):
    out = io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            code = cli.main(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 2
    results.append([code, out.getvalue()])
sys.stdout.write(json.dumps(results))
"""


def _tree(*roots: pathlib.Path) -> dict[str, tuple[int, int, int]]:
    entries = {}
    for root in roots:
        for path in [root, *sorted(root.rglob("*"))]:
            st = path.lstat()
            entries[str(path)] = (stat.S_IFMT(st.st_mode), st.st_size, st.st_mtime_ns)
    return entries


def test_link_commands_create_no_file(tmp_path, installation, loopback):
    """A remote ``ouroboros link ...`` writes nothing: not in its data root, its home or its working folder.
    Only the main server writes, through its API."""
    fresh = tmp_path / "fresh"
    home, app, work = fresh / "home", fresh / "app", fresh / "work"
    data = app / "data"
    for folder in (home, work, data / "state"):
        folder.mkdir(parents=True)
    owner = loopback(_owner)
    _record_main(data, owner.port)
    env = {"PATH": os.environ.get("PATH", ""), "HOME": str(home), "USERPROFILE": str(home),
           "APPDATA": str(home / "AppData" / "Roaming"), "LOCALAPPDATA": str(home / "AppData" / "Local"),
           "OUROBOROS_APP_ROOT": str(app), "OUROBOROS_DATA_DIR": str(data), "OUROBOROS_URL": installation.decoy.url,
           "PYTHONPATH": str(_REPO), "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",
           "TMPDIR": os.environ.get("TMPDIR", "/tmp")}
    env.update({key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP")
                if key in os.environ})
    before = _tree(home, app, work)
    run = subprocess.run([sys.executable, "-c", _DRIVER, json.dumps([argv for argv, _ in _COMMANDS.values()])],
                         cwd=work, env=env, capture_output=True, text=True, timeout=180)
    assert run.returncode == 0, run.stderr[-4000:]
    results = json.loads(run.stdout)
    assert [code for code, _ in results] == [0] * len(_COMMANDS), results
    assert installation.decoy.settle() == []
    after = _tree(home, app, work)
    assert {path: after.get(path) for path in set(before) | set(after) if before.get(path) != after.get(path)} == {}


def test_windows_cli_wrapper_runs_the_cli_with_utf8_io():
    raw = (_REPO / "packaging" / "cli" / "ouroboros.cmd").read_bytes()
    lines = raw.split(b"\r\n")
    assert raw.endswith(b"\r\n") and all(b"\n" not in line and b"\r" not in line for line in lines), raw
    index = lines.index(b'set "PYTHONDONTWRITEBYTECODE=1"')
    assert lines[index + 1:index + 3] == [b'set "PYTHONUTF8=1"', b'set "PYTHONIOENCODING=utf-8"'], lines


class _FakeSocket:
    def __init__(self, family=socket.AF_INET, kind=socket.SOCK_STREAM) -> None:
        self.family, self.options, self.address = family, [], None

    def setsockopt(self, level, name, value) -> None:
        self.options.append((level, name, value))

    def bind(self, address) -> None:
        self.address = (address[0], address[1] or 50999)

    def getsockname(self):
        return self.address

    def close(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()


@pytest.mark.parametrize("windows", [True, False])
def test_the_main_port_probe_and_its_bind_use_one_address_rule(windows, tmp_path, monkeypatch):
    """Windows: ``SO_EXCLUSIVEADDRUSE`` in both, so the probe answers as the bind will. macOS, Linux: SO_REUSEADDR."""
    made: list[_FakeSocket] = []

    def make(family=socket.AF_INET, kind=socket.SOCK_STREAM, *rest):
        made.append(_FakeSocket(family, kind))
        return made[-1]

    monkeypatch.setattr(server_entrypoint, "socket", SimpleNamespace(
        socket=make, AF_INET=socket.AF_INET, AF_INET6=socket.AF_INET6, SOCK_STREAM=socket.SOCK_STREAM,
        SOL_SOCKET=socket.SOL_SOCKET, SO_REUSEADDR=socket.SO_REUSEADDR))
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", windows)
    monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)  # options only
    rule = (socket.SOL_SOCKET, _EXCLUSIVE if windows else socket.SO_REUSEADDR, 1)
    assert server_entrypoint._bind_refusal("127.0.0.1", 50999) is None
    with server_entrypoint.bound_service_socket(tmp_path, "main", "127.0.0.1", 0):
        pass
    assert [fake.options for fake in made] == [[rule], [rule]]


@_WINDOWS
def test_windows_main_listener_holds_its_address_exclusively(tmp_path):
    with server_entrypoint.bound_service_socket(tmp_path, "main", "127.0.0.1", 0) as listener:
        listener.listen(8)
        port = listener.getsockname()[1]
        assert listener.getsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE) == 1
        assert server_entrypoint._bind_refusal("127.0.0.1", port) is not None  # the probe answers as a bind would
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as second:
            second.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            with pytest.raises(OSError):
                second.bind(("127.0.0.1", port))
    assert server_entrypoint._bind_refusal("127.0.0.1", port) is None


def test_the_main_port_probe_hands_on_the_answer_itself(monkeypatch):
    """The system's own error, never "busy"; a name no resolver takes and a number no port has are answers too, in the
    words the real socket says them, never a traceback."""
    for host, port, code, raised in (("a\0b", 0, errno.EINVAL, (TypeError, ValueError)), ("127.0.0.1", 70000, errno.ERANGE, OverflowError)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as real, pytest.raises(raised) as said:
            real.bind((host, port))
        refusal = server_entrypoint._bind_refusal(host, port)
        assert (refusal.errno, refusal.strerror) == (code, str(said.value))
    answer = OSError(errno.EADDRNOTAVAIL, "the system's own words")

    class Refusing(_FakeSocket):
        def bind(self, address) -> None:
            raise answer

    monkeypatch.setattr(server_entrypoint, "socket", SimpleNamespace(
        socket=Refusing, AF_INET=socket.AF_INET, SOCK_STREAM=socket.SOCK_STREAM, SOL_SOCKET=socket.SOL_SOCKET,
        SO_REUSEADDR=socket.SO_REUSEADDR))
    assert server_entrypoint._bind_refusal("192.0.2.1", 0) is answer


_WILDCARD_LISTENER = ("import socket, sys, time\n"
                      "s = socket.socket()\n"
                      "s.bind(('0.0.0.0', int(sys.argv[1])))\n"
                      "s.listen(1)\n"
                      "print('listening', flush=True)\n"
                      "time.sleep(120)\n")


@_WINDOWS
def test_windows_main_port_call_is_decided_by_the_process_that_accepted_it(installation, loopback, capsys):
    """Live TCP table: a listener of another process on ``0.0.0.0:port`` does not refuse the recorded server; a
    binding that names that other process is refused before any byte, since our listener accepted."""
    with server_entrypoint.bound_service_socket(installation.root, "main", "127.0.0.1", 0) as listener:
        server = loopback(_owner, sock=listener)
        child = subprocess.Popen([sys.executable, "-c", _WILDCARD_LISTENER, str(server.port)],
                                 stdout=subprocess.PIPE, text=True)
        try:
            assert child.stdout.readline().strip() == "listening"
            code, out, _ = _cli(capsys, _COMMANDS["door"][0])
            assert code == 0 and json.loads(out) == _DOOR, out
            server_process.record_service_binding(installation.root, "main", "127.0.0.1", server.port, pid=child.pid)
            before = len(server.settle())
            code, out, _ = _cli(capsys, _COMMANDS["door"][0])
            assert [c["raw"] for c in server.settle()[before:]] == [b""]
            assert code == 2 and json.loads(out)["refusal_code"] == "server_unreachable", out
        finally:
            child.kill()
            child.wait(timeout=10)


def test_the_channel_check_of_a_windows_opener_keeps_the_sole_listener_rule(loopback, monkeypatch):
    """Only the CLI's call to its own main server opts out; the opener's channel check keeps the default."""
    from ouroboros import peer_win_endpoint
    from tests.test_peer_win_endpoint import _endpoint

    calls: list[dict] = []
    monkeypatch.setattr(platform_tcp_owner, "verify_windows_loopback_tcp_peer",
                        lambda **kw: (calls.append(kw), (True, ""))[1])
    server = loopback()
    with socket.create_connection(("127.0.0.1", server.port), timeout=2) as sock:
        peer_win_endpoint.verify_endpoint_socket(_endpoint(port=server.port), sock)
    assert len(calls) == 1 and calls[0].get("require_sole_listener", True) is True
