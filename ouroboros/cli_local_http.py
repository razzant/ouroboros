"""The peer CLI's one connection to its own installation: the recorded main server on literal ``127.0.0.1``.

``ouroboros link ...`` runs as the owner on this computer, often started over SSH by a linked Ouroboros. It
reaches only this data root's main server. The port is that server's live ``main`` service binding
(``server_process.read_verified_service_binding``), never ``--url``, ``OUROBOROS_URL``, the port file, a default
port or the launcher's record, and nothing is started. Every request opens its own connection to
``("127.0.0.1", port)`` with no name resolution, uses no proxy from the environment or the system, and follows
no redirect. On Windows the connection must have been accepted by the recorded server process (its pid and
birth, read from the kernel TCP table) before its first byte is sent; anything else closes it unused as
``ConnectionCLIError``. The accepted connection's owner decides; other listeners on the port do not. Nothing
here writes a file.
"""
from __future__ import annotations

import http.client
import json
import socket
from typing import Any, Callable

from ouroboros.cli import CLIError, ConnectionCLIError, StreamInterruptedCLIError

LOOPBACK = "127.0.0.1"
TIMEOUT_SEC = 30.0


def main_binding(root: Any = None) -> dict:
    """The live ``main`` binding of this data root, or of ``root`` when a caller names one (a desktop agent's note to
    the installation that wrote to it); ``ConnectionCLIError`` when absent, replaced or unusable."""
    from ouroboros import server_process
    from ouroboros.launch_roots import data_dir

    try:
        binding = server_process.read_verified_service_binding(data_dir() if root is None else root, "main")
        port = binding.get("port")
        if type(port) is not int or not 0 < port < 65536:
            raise ValueError(f"the recorded port {port!r} is not a TCP port")
    except ConnectionCLIError:
        raise
    except Exception as exc:  # noqa: BLE001 - any unusable record means no server to reach
        raise ConnectionCLIError(f"the recorded main server binding cannot be used: {exc}") from exc
    return binding


def _creation_time(pid: int) -> str:
    from ouroboros import server_process

    try:
        return server_process._windows_service_creation_time(pid)
    except (OSError, ValueError):
        return ""  # an unreadable birth is a refusal


def check_accepted(sock: socket.socket, binding: dict) -> None:
    """Refuse (``ConnectionCLIError``) unless ``sock`` is the client end of ``127.0.0.1 -> 127.0.0.1:port`` and,
    on Windows, the recorded main server process accepted it."""
    from ouroboros import platform_layer, platform_tcp_owner

    port = int(binding["port"])
    local, peer = sock.getsockname()[:2], sock.getpeername()[:2]
    if local[0] != LOOPBACK or tuple(peer) != (LOOPBACK, port):
        raise ConnectionCLIError(f"the connection to {LOOPBACK}:{port} did not stay on IPv4 loopback")
    if not platform_layer.IS_WINDOWS:
        return
    fingerprint = binding.get("fingerprint") if isinstance(binding.get("fingerprint"), dict) else {}
    pid, birth = binding.get("pid"), str(fingerprint.get("creation_time") or "")
    if type(pid) is not int or pid <= 0 or not birth:
        raise ConnectionCLIError("the recorded main server names no process identity")
    ok, why = platform_tcp_owner.verify_windows_loopback_tcp_peer(
        local_port=int(local[1]), remote_port=port, expected_pid=pid, expected_birth=birth,
        birth_of=_creation_time, require_sole_listener=False,
    )
    if not ok:
        raise ConnectionCLIError(f"{LOOPBACK}:{port} was not accepted by this installation's main server: {why}")


class _VerifiedLocalHTTPConnection(http.client.HTTPConnection):
    """An HTTP connection whose socket passes ``check_accepted`` before ``http.client`` may write to it."""

    def __init__(self, binding: dict, timeout: float) -> None:
        super().__init__(LOOPBACK, int(binding["port"]), timeout=timeout)
        self._binding = binding

    def connect(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(self.timeout)
            sock.connect((LOOPBACK, self.port))  # a literal IPv4 address: nothing is resolved
            check_accepted(sock, self._binding)
        except OSError as exc:
            sock.close()
            raise ConnectionCLIError(f"cannot reach the Ouroboros server at {LOOPBACK}:{self.port}: {exc}") from exc
        except BaseException:
            sock.close()
            raise
        self.sock = sock


def _decode(status: int, raw: str, base_url: str) -> Any:
    if 300 <= status < 400:
        err = CLIError(f"HTTP {status}: {base_url} answered with a redirect, which is not followed")
        err.status_code, err.payload = status, None  # type: ignore[attr-defined]
        raise err
    if status >= 400:
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        payload = parsed if isinstance(parsed, dict) else None
        err = CLIError(f"HTTP {status}: {(payload or {}).get('error') or raw or 'refused'}")
        err.status_code, err.payload = status, payload  # type: ignore[attr-defined]
        raise err
    if not raw.strip():
        return {}
    try:
        return json.loads(raw)
    except ValueError:
        return raw


class LocalOwnerClient:
    """Requests to the recorded main server, each on its own verified connection.

    ``request`` raises ``ConnectionCLIError`` when no verified connection opened (nothing was sent),
    ``StreamInterruptedCLIError`` when the exchange broke off after the request began (its outcome is
    unknown), and ``CLIError`` with ``status_code`` and ``payload`` for an HTTP refusal or a redirect."""

    # A per-request client can abandon an ordinary write during connection or accepted-peer verification.
    before_send: Callable[[], None] | None = None

    def __init__(self, binding: dict, timeout: float = TIMEOUT_SEC) -> None:
        self.binding, self.timeout = binding, timeout
        self.base_url = f"http://{LOOPBACK}:{int(binding['port'])}"

    def request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Accept": "application/json", **({"Content-Type": "application/json"} if data is not None else {})}
        return self.request_body(method, path, data, headers)

    def request_body(self, method: str, path: str, data: Any, headers: dict[str, str]) -> Any:
        """Send an already encoded body (including streaming multipart) on the same checked transport."""
        connection = _VerifiedLocalHTTPConnection(self.binding, self.timeout)
        status = 0
        try:
            connection.connect()
            if self.before_send is not None:
                self.before_send()
            try:
                connection.request(method.upper(), path, body=data, headers=headers)
                response = connection.getresponse()
                status = response.status
                raw = response.read().decode("utf-8", errors="replace")
            except (http.client.HTTPException, OSError) as exc:
                err = StreamInterruptedCLIError(
                    f"response from Ouroboros server at {self.base_url} was interrupted: {exc}")
                if status >= 400:
                    err.status_code = status  # type: ignore[attr-defined]
                raise err from exc
        finally:
            connection.close()
        return _decode(status, raw, self.base_url)


def owner_client() -> LocalOwnerClient:
    """A client of this data root's recorded main server, once its ``/api/health`` has answered."""
    client = LocalOwnerClient(main_binding())
    client.request("GET", "/api/health")
    return client
