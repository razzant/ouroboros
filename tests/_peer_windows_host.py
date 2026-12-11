"""A Windows host of a v3 link, emulated on this computer for tests of its opener.

The host is a second data root whose real letters door serves TLS on ``127.0.0.1`` (``_Door`` of the pinned-channel
tests). Its sshd is a fake ``ssh`` program: the shell it runs answers the probe and reads only its own command form, the
``ouroboros link`` behind it is a small script over that root, ``-L`` ends at a TCP port, and ``-R 127.0.0.1:0`` listens
on a free port and prints it, as the ControlMaster client does.
"""
from __future__ import annotations

import contextlib
import json
import os
import pathlib
import shutil
import sys
import tempfile
import textwrap
import time
from typing import Any, Callable

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import (
    install_identity,
    peer_channel,
    peer_link_store,
    peer_replies,
    peer_ssh_manager,
    platform_tcp_owner,
)
from ouroboros.gateway.peer_letters_api import peer_owner_routes
from ouroboros.install_identity import acting_as
from tests._peer_letters_shared import init_control_state
from tests.test_peer_channel_tls import _Door, _identity, _loopback_listener, _third_identity
from tests.test_peer_ssh_manager import _FAKE_SSH_MANAGER_BODY
from tests.test_peer_tls_door import _boot_doors

ALIAS = "win-pc"
PROBE = "echo OURO_SHELL %COMSPEC% $PSHOME $COMSPEC $OS"


def _body(text: str) -> str:
    return textwrap.dedent(text).strip("\n") + "\n"


def _swap(source: str, start: str, end: str, new: str) -> str:
    """``source`` with the text from ``start`` up to ``end`` replaced; both must occur exactly once."""
    assert source.count(start) == 1 and source.count(end) == 1, (start, end)
    return source[:source.index(start)] + new + source[source.index(end):]


# The manager stand's fake ssh with TCP ends on either side of a forward, a printed ``-R`` port and a Windows shell.
_PROXY = _body(r'''
    import re

    _END = r"127\.0\.0\.1:\d+|[^:]+"

    def split_spec(spec):
        found = re.fullmatch(f"({_END}):({_END})", spec)
        if not found:
            sys.stderr.write(f"Bad forwarding specification '{spec}'\n")
            raise SystemExit(255)
        return found.groups()

    def address(end):
        host, _, port = end.rpartition(":")
        return (socket.AF_INET, (host, int(port))) if host else (socket.AF_UNIX, end)

    def start_proxy(listen, target, broken=None):
        family, where = address(listen)
        if family == socket.AF_UNIX:
            p = pathlib.Path(where)
            if p.exists() or p.is_symlink():
                p.unlink()
        srv = socket.socket(family, socket.SOCK_STREAM)
        srv.bind(where)
        if family == socket.AF_UNIX:
            os.chmod(where, 0o600)
        srv.listen(32)

        def accept_loop():
            while True:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    break
                try:
                    if broken is not None and broken():
                        raise OSError("this return path is broken")
                    family_to, to = address(target)
                    up = socket.socket(family_to, socket.SOCK_STREAM)
                    up.connect(to)
                except OSError:
                    conn.close()
                    continue
                threading.Thread(target=relay, args=(conn, up), daemon=True).start()
                threading.Thread(target=relay, args=(up, conn), daemon=True).start()

        threading.Thread(target=accept_loop, daemon=True).start()
        return srv

    PROBES = {
        "cmd": "OURO_SHELL C:\\Windows\\system32\\cmd.exe $PSHOME $COMSPEC $OS\r\n",
        "powershell": "OURO_SHELL\r\n%COMSPEC%\r\nC:\\Windows\\System32\\WindowsPowerShell\\v1.0\r\n",
        "git_bash": "OURO_SHELL %COMSPEC% C:\\Windows\\system32\\cmd.exe Windows_NT\n",
    }
    REFUSED = {
        "cmd": (1, "", "'/bin/sh' is not recognized as an internal or external command,\r\noperable program or batch file.\r\n"),
        "powershell": (1, "", "At line:1 char:4\r\nMissing '(' after 'if' in if statement.\r\n"),
        "git_bash": (2, "", "bash: -c: line 1: syntax error near unexpected token `('\n"),
    }
    TAILS = {
        "cmd": r'\("%LOCALAPPDATA%\\Ouroboros\\bin\\ouroboros\.cmd" (link [^)]*)\)',
        "powershell": r"& \$c (link [^;]*); exit \$LASTEXITCODE",
    }

    def run_remote_shell(cmd_str):
        st = load_state()
        if st.get("remote_cmd_mode") == "fail":
            return int(st.get("remote_cmd_rc", 255)), "", st.get("remote_cmd_stderr", "Permission denied (publickey).")
        shell = st["remote_shell"]
        if cmd_str == "echo OURO_SHELL %COMSPEC% $PSHOME $COMSPEC $OS":
            return 0, PROBES[shell], ""
        found = re.search(TAILS.get(shell, r"(?!)"), cmd_str)
        if not found:
            return REFUSED[shell]
        if st.get("remote_cli_mode") == "missing":
            return 127, "", "ouroboros_cli_not_found\r\n"
        done = subprocess.run([sys.executable, st["remote_cli"], *found.group(1).split(" ")], capture_output=True,
                              text=True, errors="replace")
        return done.returncode, done.stdout.replace("\n", "\r\n"), done.stderr

''')

_FORWARD = _body(r'''
    elif act == "forward":
        printed = ""
        for spec in req.get("forwards_l", []):
            proxies.append(start_proxy(*split_spec(spec)))
        for spec in req.get("forwards_r", []):
            listen, target = split_spec(spec)
            proxies.append(start_proxy(listen, target, lambda: load_state().get("return_broken")))
            if listen.endswith(":0"):
                printed = str(proxies[-1].getsockname()[1]) + "\n"
        printed = load_state().get("printed_port", printed) if req.get("forwards_r") else ""
        conn.sendall(json.dumps({"rc": 0, "stdout": printed, "stderr": ""}).encode("utf-8"))
''')


def _fake_ssh_text() -> str:
    text = _swap(_FAKE_SSH_MANAGER_BODY, "def start_proxy(", "def run_master(", _PROXY)
    text = _swap(text, '            elif act == "forward":\n', '            elif act == "exec":\n',
                 textwrap.indent(_FORWARD, " " * 12))
    line = '        if resp.get("stderr"): sys.stderr.write(resp["stderr"])\n'
    assert text.count(line) == 1
    return text.replace(line, line + '        sys.stdout.write(resp.get("stdout", ""))\n')


FAKE_HOST_CLI = _body(r'''
    import json, os, pathlib, sys
    sys.path.insert(0, os.environ["FAKE_REPO_ROOT"])
    root = pathlib.Path(os.environ["FAKE_HOST_ROOT"])
    os.environ["OUROBOROS_DATA_DIR"] = str(root)
    from ouroboros import peer_door, peer_link_store, peer_links
    from ouroboros.cli_peer import _label_from_b64
    from ouroboros.install_identity import acting_as

    door = json.loads(pathlib.Path(os.environ["FAKE_HOST_DOOR"]).read_text(encoding="utf-8"))
    peer_links.remote_invite_version = lambda: 3  # this host is a Windows computer
    peer_door.ensure_tls_door_running = lambda _root: {"listening": True, **door}
    args = sys.argv[1:]
    sub = args[1]
    assert args[0] == "link" and "--json" in args and not any(arg.startswith("--label=") for arg in args), args
    try:
        with acting_as(root):
            if sub == "invite":
                label = _label_from_b64(args[args.index("--label-b64") + 1]) if "--label-b64" in args else ""
                out = peer_links.create_invite(root, may_start="--may-start" in args, remote="--remote" in args, label=label)
            elif sub == "show":
                if args[2] not in peer_link_store.read_registry(root)["links"]:
                    raise peer_link_store.PeerLinkError("link_unknown", "not found", 401)
                out = {"link": peer_links.link_view(root, args[2])}
            elif sub == "door":
                if not door["door_port"]:
                    raise peer_link_store.PeerLinkError("peer_door_not_running", "the TLS letters door is not running", 503)
                out = {"transport": "tls", "socket_path": "", **door}
            else:
                out = {"link": {"confirm": peer_links.confirm, "revoke": peer_links.revoke}[sub](root, args[2])}
            print(json.dumps(out))
    except peer_link_store.PeerLinkError as exc:
        print(json.dumps({"refusal_code": exc.code, "detail": str(exc), "status": exc.status}))
        sys.exit(1)
''')


def wait_until(predicate: Callable[[], Any], what: Any = "timed out", timeout: float = 20.0) -> Any:
    """Poll ``predicate`` until it is true and return its value; ``what`` (text, or a call at the end) explains."""
    deadline = time.monotonic() + timeout
    while not (value := predicate()):
        assert time.monotonic() < deadline, what() if callable(what) else what
        time.sleep(0.03)
    return value


class LinkStand:
    """Two data roots on this computer: ``root`` opens the link, ``host_root`` issued its invitation; ``client`` is the
    opener's owner API and ``alias`` the SSH name it connects to."""

    alias = ALIAS

    def __init__(self, base: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.base, self.root, self.host_root, self.monkeypatch = base, base / "mac", base / "win", monkeypatch
        for root in (self.root, self.host_root):
            root.mkdir(mode=0o700)
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(self.root))
        self._share_identity()
        for root in (self.root, self.host_root):
            init_control_state(root, enabled=False)
        self.client: Any = None

    def _share_identity(self) -> None:
        own, base = install_identity._ownership, self.base.resolve()

        def either_root(target: Any, *, initialize: bool = True) -> Any:
            root = install_identity.layout_root(target)
            if base in root.parents and (root / install_identity.IDENTITY_PATH).is_file():
                with acting_as(root):
                    return own(target, initialize=False)
            return own(target, initialize=initialize)

        self.monkeypatch.setattr(install_identity, "_ownership", either_root)

    def connect(self, **extra: Any) -> Any:
        return self.client.post("/api/peer-links/connect-ssh",
                                json={"ssh_alias": self.alias, "may_start": True, "label": "Velm", **extra})

    def linked(self) -> str:
        """A confirmed v3 link whose channel is up; returns its id."""
        answer = self.connect()
        assert answer.status_code == 200, answer.text
        link_id = answer.json()["link"]["link_id"]
        done = self.client.post(f"/api/peer-links/{link_id}/confirm", json={"confirm_remote": True})
        assert done.status_code == 200, done.text
        self.wait_up(link_id)
        return link_id

    def channel(self, link_id: str) -> dict:
        return peer_ssh_manager.channel_status_for_link(self.root, link_id) or {}

    def wait_up(self, link_id: str, timeout: float = 20.0) -> dict:
        wait_until(lambda: self.channel(link_id).get("subreason") == "return_check_verified",
                   lambda: f"the channel did not come up: {self.channel(link_id)}", timeout)
        return self.channel(link_id)

    def restart_manager(self) -> None:
        """The opener's Ouroboros stopped and started again: every holder of the new run is a new one."""
        self.stop_manager()
        peer_ssh_manager.get_manager(self.root).sync_all()

    def stop_manager(self) -> None:
        peer_ssh_manager.stop_all_for_shutdown(timeout_sec=5.0)
        with peer_ssh_manager._MANAGERS_LOCK:
            peer_ssh_manager._MANAGERS.clear()

    def row(self, link_id: str) -> dict:
        return dict(peer_link_store.read_registry(self.root)["links"][link_id])

    def host_row(self, link_id: str) -> dict:
        return dict(peer_link_store.read_registry(self.host_root)["links"][link_id])

    def links(self) -> dict:
        return peer_link_store.read_registry(self.root)["links"]

    def letter(self, root: pathlib.Path, place_id: str, letter_id: str) -> str:
        """Send one letter from ``root``'s place; returns its delivery state."""
        with acting_as(root):
            return peer_replies.send_peer_message(root, place_id, letter_id=letter_id, text=f"hello {letter_id}",
                                                  origin={"kind": "tool", "task_id": letter_id})["state"]

    @contextlib.contextmanager
    def owner_api(self):
        app = Starlette(routes=peer_owner_routes())
        app.state.drive_root = self.root
        with TestClient(app) as self.client:
            yield self


class WindowsHost(LinkStand):
    """The emulated Windows host: its door, its shell and the fake ``ssh`` that leads there."""

    def __init__(self, base: pathlib.Path, files: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__(base, monkeypatch)
        self._state, self._log, self._door_file = files / "state.json", files / "log.jsonl", files / "door.json"
        self.identity = _identity(self.host_root)
        cli, ssh = files / "host_cli.py", files / "fake_ssh"
        cli.write_text(FAKE_HOST_CLI, encoding="utf-8")
        ssh.write_text(f"#!{sys.executable}\n{_fake_ssh_text()}", encoding="utf-8")
        ssh.chmod(0o755)
        self._state.write_text(json.dumps({"remote_shell": "cmd", "remote_cli": str(cli)}), encoding="utf-8")
        self._log.write_text("", encoding="utf-8")
        for name, value in {"FAKE_MGR_SSH_STATE": self._state, "FAKE_MGR_SSH_LOG": self._log,
                            "FAKE_REPO_ROOT": pathlib.Path(__file__).resolve().parents[1],
                            "FAKE_HOST_ROOT": self.host_root, "FAKE_HOST_DOOR": self._door_file}.items():
            monkeypatch.setenv(name, str(value))
        monkeypatch.setattr(peer_ssh_manager, "_SSH_EXECUTABLE", str(ssh))
        # The kernel tables of a Windows host show sshd's 127.0.0.1 listener alone on the opener's return port.
        monkeypatch.setattr(platform_tcp_owner, "port_is_loopback_only", lambda _port: True)
        self._door: _Door | None = None
        self.requests: list[dict] = []

    def open_door(self, identity: Any = None, *, hook: Callable[[dict], None] | None = None) -> int:
        """Serve the host's letters door on a fresh port with ``identity`` (its own by default): its new start."""
        self.close_door()
        listener, identity = _loopback_listener(), identity or self.identity
        self._door = _Door(self.host_root, identity, listener, door="win_tls", hook=hook)
        self._door.requests = self.requests
        self._door.__enter__()
        return self.publish_door(listener.getsockname()[1], identity.cert_sha256)

    def publish_door(self, port: int, cert: str) -> int:
        """What ``link invite`` and ``link door`` on the host report."""
        self.door_port = port
        self._door_file.write_text(json.dumps({"door_port": port, "door_cert_sha256": cert}), encoding="utf-8")
        return port

    def close_door(self) -> None:
        if self._door is not None:
            self._door.__exit__(None, None, None)
            self._door = None

    def other_identity(self) -> Any:
        return _third_identity(self.base)

    def set_state(self, **updates: Any) -> None:
        state = {**json.loads(self._state.read_text(encoding="utf-8")), **updates}
        whole = self._state.with_suffix(".new")
        whole.write_text(json.dumps(state), encoding="utf-8")
        os.replace(whole, self._state)

    def ssh_rows(self) -> list[dict]:
        return [json.loads(line) for line in self._log.read_text(encoding="utf-8").splitlines()]

    def forget_ssh_rows(self) -> None:
        self._log.write_text("", encoding="utf-8")

    def commands(self) -> list[str]:
        """``"probe"`` or the ``link`` subcommand of every remote command, in order."""
        found = []
        for row in self.ssh_rows():
            command = row.get("cmd")
            if command is not None:
                found.append("probe" if command == PROBE else command.split(" link ", 1)[1].split(" ", 1)[0])
        return found

    def forwards(self) -> list[tuple[str, str]]:
        """``(direction, specification)`` of every forward asked of a ControlMaster, in order."""
        out = []
        for row in self.ssh_rows():
            if row["kind"] == "mux_forward":
                argv = row["argv"]
                out += [(flag, argv[argv.index(flag) + 1]) for flag in ("-L", "-R") if flag in argv]
        return out

    def door_calls(self) -> list[tuple[str, str]]:
        return [(entry["method"], entry["path"]) for entry in self.requests]

    def bodies(self, path: str) -> list[dict]:
        return [json.loads(entry["body"]) for entry in self.requests if entry["path"] == path]


@contextlib.contextmanager
def windows_host(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    base = pathlib.Path(tempfile.mkdtemp(prefix="wp5-", dir="/tmp"))  # short: socket paths must fit sun_path
    stand = WindowsHost(base, tmp_path, monkeypatch)
    _boot, stop_doors = _boot_doors(stand.root)
    stand.open_door()
    try:
        with stand.owner_api():
            yield stand
    finally:
        stand.stop_manager()
        stand.close_door()
        stop_doors()
        for root in (stand.root, stand.host_root):
            door_dir = peer_channel.resolve_door_dir(root)
            if str(door_dir).startswith("/tmp/ouroboros-peer-"):
                shutil.rmtree(door_dir, ignore_errors=True)
        shutil.rmtree(base, ignore_errors=True)
