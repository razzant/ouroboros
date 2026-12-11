"""Real OpenSSH (ephemeral unprivileged sshd) test for ``ouroboros.peer_ssh`` & letters over UDS."""
from __future__ import annotations

import contextlib
import getpass
import itertools
import os
import pathlib
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace
from typing import Any, Callable

import pytest

import ouroboros.peer_channel as peer_channel
import ouroboros.peer_links as peer_links
import ouroboros.peer_replies as peer_replies
import ouroboros.peer_ssh as peer_ssh
from ouroboros import install_identity, peer_door, peer_opener_tls, peer_ssh_tls, peer_tls, peer_win_ssh
from ouroboros.install_identity import acting_as
from ouroboros.peer_opener_tls import HostDoor
from ouroboros.peer_ssh_argv import build_windows_tls_tunnel_argv
from ouroboros.peer_ssh_exec import REASON_FORWARDING_REFUSED, STATE_UP
from ouroboros.process_containment import ProcessContainer
from ouroboros.test_environment import default_temp_parent
from tests._peer_letters_shared import init_control_state
from tests._peer_windows_host import LinkStand
from tests.test_peer_channel_tls import _Door, _identity, _loopback_listener
from tests.test_peer_door import _serve_door_in_thread
from tests.test_peer_tls_door import _boot_doors


def test_required_sshd_missing_tools_are_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OUROBOROS_REQUIRE_REAL_SSHD", "1")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(pytest.fail.Exception, match="ssh / sshd / ssh-keygen"):
        _run_required_sshd_test(monkeypatch)


@pytest.mark.skipif(os.name == "nt", reason="The disposable sshd stub uses a POSIX executable")
def test_required_sshd_startup_error_is_a_failure(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    if not shutil.which("ssh-keygen") or not shutil.which("ssh"):
        pytest.skip("startup-path fixture needs ssh and ssh-keygen")
    sshd = tmp_path / "sshd"
    sshd.write_text("#!/bin/sh\necho fixture-sshd-not-listening >&2\nexit 77\n", encoding="utf-8")
    sshd.chmod(0o700)
    real_which = shutil.which
    monkeypatch.setenv("OUROBOROS_REQUIRE_REAL_SSHD", "1")
    monkeypatch.setattr(shutil, "which", lambda name: str(sshd) if name == "sshd" else real_which(name))
    with pytest.raises(pytest.fail.Exception, match="fixture-sshd-not-listening"):
        _run_required_sshd_test(monkeypatch)


def _run_required_sshd_test(monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        test_real_openssh_forwarding_isolation_reconnect_and_signed_letters(monkeypatch, "spaced")
    except pytest.skip.Exception as exc:
        raise AssertionError(f"required sshd lane silently skipped: {exc}") from exc


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_until(predicate: Callable[[], bool], timeout: float = 6.0, step: float = 0.05) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def _require_or_skip(reason: str) -> None:
    if os.environ.get("OUROBOROS_REQUIRE_REAL_SSHD") == "1":
        pytest.fail(reason, pytrace=False)
    pytest.skip(reason)


@pytest.mark.skipif(os.name == "nt", reason="OpenSSH Unix-socket forwarding test is POSIX-only")
@pytest.mark.parametrize("door_layout", ("spaced", "fallback"))
def test_real_openssh_forwarding_isolation_reconnect_and_signed_letters(
    monkeypatch: pytest.MonkeyPatch, door_layout: str,
) -> None:
    ssh_bin = shutil.which("ssh")
    sshd_bin = shutil.which("sshd") or ("/usr/sbin/sshd" if pathlib.Path("/usr/sbin/sshd").exists() else None)
    keygen_bin = shutil.which("ssh-keygen")
    if not (ssh_bin and sshd_bin and keygen_bin):
        _require_or_skip("ssh / sshd / ssh-keygen not all available")

    # The inherited safe_test root can be several components deep. The spaced
    # witness requires the socket path itself (not just the data path) to hold a space.
    short_base = tempfile.TemporaryDirectory(prefix="s-", dir=default_temp_parent())
    sshd_owner: ProcessContainer | None = None
    sshd_proc: subprocess.Popen | None = None
    holder: peer_ssh.PeerSshHolder | None = None
    stop_mac_door = stop_srv_door = None
    mac_root = pathlib.Path(short_base.name) / "m"
    srv_root = pathlib.Path(short_base.name) / ("s 'x" if door_layout == "spaced" else "s " + "x" * 100)
    ssh_dir = pathlib.Path(short_base.name) / "k"
    try:
        normal_dir = srv_root.resolve() / "state" / "peer"
        actual_dir = peer_channel.resolve_door_dir(srv_root)
        if door_layout == "spaced":
            if actual_dir != normal_dir:
                need = len(os.fsencode(normal_dir / f"r-{'0' * 16}-{'0' * 12}.sock"))
                limit = min(peer_channel.MAX_SOCKET_PATH_BYTES, peer_channel.SUN_PATH_LIMIT)
                pytest.skip(f"spaced peer socket path needs {need} bytes; the limit is {limit}")
            assert " " in str(actual_dir) and "'" in str(actual_dir)
        else:
            assert actual_dir != normal_dir and " " not in str(actual_dir)
        for d in (mac_root, srv_root, ssh_dir):
            d.mkdir(mode=0o700)
        os.chmod(short_base.name, 0o700)
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(mac_root))
        orig_ownership = install_identity._ownership
        base_resolved = pathlib.Path(short_base.name).resolve()

        def _multi_root_ownership(target, *, initialize=True):
            root = install_identity.layout_root(target)
            if base_resolved in root.parents and (root / install_identity.IDENTITY_PATH).is_file():
                with acting_as(root):
                    return orig_ownership(target, initialize=False)
            return orig_ownership(target, initialize=initialize)

        monkeypatch.setattr(install_identity, "_ownership", _multi_root_ownership)
        init_control_state(mac_root, enabled=False)
        init_control_state(srv_root, enabled=False)

        host_key = ssh_dir / "host_ed25519"
        user_key = ssh_dir / "user_ed25519"
        subprocess.run([keygen_bin, "-q", "-t", "ed25519", "-N", "", "-f", str(host_key)], check=True)
        subprocess.run([keygen_bin, "-q", "-t", "ed25519", "-N", "", "-f", str(user_key)], check=True)
        auth_keys = ssh_dir / "authorized_keys"
        auth_keys.write_text(user_key.with_suffix(".pub").read_text(encoding="utf-8"), encoding="utf-8")
        os.chmod(auth_keys, 0o600)

        port = _free_tcp_port()
        trap_local_port = _free_tcp_port()
        trap_remote_port = _free_tcp_port()
        known_hosts = ssh_dir / "known_hosts"
        host_pub = host_key.with_suffix(".pub").read_text(encoding="utf-8").strip().split()[:2]
        known_hosts.write_text(f"[127.0.0.1]:{port} {host_pub[0]} {host_pub[1]}\n", encoding="utf-8")
        os.chmod(known_hosts, 0o600)

        sshd_cfg = ssh_dir / "sshd_config"
        sshd_cfg.write_text(
            f"Port {port}\n"
            "ListenAddress 127.0.0.1\n"
            f"HostKey {host_key}\n"
            f"AuthorizedKeysFile {auth_keys}\n"
            "PidFile none\n"
            "StrictModes no\n"
            "UsePAM no\n"
            "PubkeyAuthentication yes\n"
            "PasswordAuthentication no\n"
            "KbdInteractiveAuthentication no\n"
            "AllowStreamLocalForwarding yes\n"
            "AllowTcpForwarding yes\n"
            "StreamLocalBindUnlink yes\n"
            "Subsystem sftp internal-sftp\n",
            encoding="utf-8",
        )

        def _spawn_sshd() -> subprocess.Popen:
            nonlocal sshd_owner, sshd_proc
            sshd_owner = ProcessContainer(lifeline=True, overload=True)
            sshd_proc = sshd_owner.spawn(
                [sshd_bin, "-D", "-e", "-f", str(sshd_cfg)],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            return sshd_proc

        def _stop_sshd() -> None:
            nonlocal sshd_owner, sshd_proc
            owner, sshd_owner = sshd_owner, None
            proc, sshd_proc = sshd_proc, None
            if owner is None:
                return
            try:
                error = owner.reap()
                assert not error, error
                if proc is not None:
                    proc.wait(timeout=5.0)
            finally:
                owner.close()
                if proc is not None:
                    for stream in (proc.stdout, proc.stderr):
                        if stream is not None:
                            stream.close()

        sshd_proc = _spawn_sshd()
        ready = False
        for _ in range(40):
            if sshd_proc.poll() is not None:
                break
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.1):
                    ready = True
                    break
            except OSError:
                time.sleep(0.05)
        if not ready:
            err = ""
            if sshd_proc.poll() is not None and sshd_proc.stderr:
                err = sshd_proc.stderr.read()
            _require_or_skip(f"unprivileged sshd could not listen on this host: {err.strip()[:240]}")

        # Trap ssh_config with ForwardAgent yes + LocalForward + RemoteForward.
        ssh_cfg = ssh_dir / "ssh_config"
        ssh_cfg.write_text(
            "Host real-box\n"
            "  HostName 127.0.0.1\n"
            f"  Port {port}\n"
            f"  User {getpass.getuser()}\n"
            f"  IdentityFile {user_key}\n"
            "  IdentitiesOnly yes\n"
            f"  UserKnownHostsFile {known_hosts}\n"
            "  ForwardAgent yes\n"
            f"  LocalForward 127.0.0.1:{trap_local_port} 127.0.0.1:9\n"
            f"  RemoteForward 127.0.0.1:{trap_remote_port} 127.0.0.1:9\n",
            encoding="utf-8",
        )
        os.chmod(ssh_cfg, 0o600)

        wrapper = ssh_dir / "ssh_wrap"
        wrapper.write_text(
            f"#!/bin/sh\n"
            f"for a in \"$@\"; do if [ \"$a\" = \"-F\" ]; then exec {ssh_bin} \"$@\"; fi; done\n"
            f"exec {ssh_bin} -F {ssh_cfg} \"$@\"\n",
            encoding="utf-8",
        )
        wrapper.chmod(0o755)

        _, stop_mac_door = _serve_door_in_thread(mac_root)
        _, stop_srv_door = _serve_door_in_thread(srv_root)
        assert peer_channel.door_status(mac_root)["listening"]
        assert peer_channel.door_status(srv_root)["listening"]

        with acting_as(srv_root):
            inv = peer_links.create_invite(srv_root, may_start=True, remote=True, label="Mac")
        payload = peer_links.parse_invite(inv["invite"])
        lid = payload["link_id"]

        seq = [0]
        def _next_sess() -> str:
            seq[0] += 1
            return f"{seq[0]:012x}"

        ups = []
        srv_door_dir = str(peer_channel.ensure_door_dir(srv_root, create=False))
        assert srv_door_dir == str(actual_dir), "the fixture did not use the intended socket directory"
        holder = peer_ssh.PeerSshHolder(
            link_id=lid, alias="real-box", local_dir=peer_channel.ensure_door_dir(mac_root, create=False),
            remote_door_dir=srv_door_dir, next_session=_next_sess,
            drive_root=mac_root, on_up=lambda s, f: ups.append((s, f)),
            ssh_executable=str(wrapper), allow_identity_agent=False, initial_backoff_sec=0.1,
        )
        assert holder.start() is True, holder.status()
        assert _wait_until(lambda: holder.status().state == STATE_UP), holder.status()
        sess1 = holder.status().session

        # Trap forwards MUST be cleared and SSH_AUTH_SOCK MUST be unset on remote.
        for trap_port in (trap_local_port, trap_remote_port):
            with pytest.raises(OSError):
                socket.create_connection(("127.0.0.1", trap_port), timeout=0.2).close()
        env_check = holder.run_command("printf '%s' \"${SSH_AUTH_SOCK:-UNSET}\"", timeout_sec=5.0)
        assert env_check.ok and env_check.stdout.strip() == "UNSET"

        # Pair, confirm both sides, and exchange signed letters both ways.
        with acting_as(mac_root):
            mac_link = peer_links.accept_invite(mac_root, inv["invite"], session=sess1, may_start=True, label="Server")
            peer_links.confirm(mac_root, lid)
        with acting_as(srv_root):
            srv_link = peer_links.confirm(srv_root, lid)

        with acting_as(mac_root):
            m2s = peer_replies.send_peer_message(
                mac_root, mac_link["place_id"], letter_id="real-m2s-1",
                text="hi over real ssh", origin={"kind": "tool", "task_id": "t-r1"},
            )
            assert m2s["state"] == "delivered", m2s
        with acting_as(srv_root):
            s2m = peer_replies.send_peer_message(
                srv_root, srv_link["place_id"], letter_id="real-s2m-1",
                text="reply over real ssh", origin={"kind": "tool", "task_id": "t-r2"},
            )
            assert s2m["state"] == "delivered", s2m

        # Withdraw the fixture server. The already-running holder must reconnect after it returns.
        _stop_sshd()
        _spawn_sshd()
        assert _wait_until(lambda: len(ups) >= 2 and holder.status().state == STATE_UP, timeout=10.0)
        assert int(holder.status().session, 16) > int(sess1, 16)
    finally:
        if holder is not None:
            holder.stop(timeout_sec=2.0)
        if stop_mac_door is not None:
            stop_mac_door()
        if stop_srv_door is not None:
            stop_srv_door()
        if sshd_owner is not None:
            _stop_sshd()
        short_base.cleanup()


def _serve_once_http(listener: socket.socket, seen: list[bytes]) -> threading.Thread:
    """Answer each connection's request with one tiny HTTP 200 (the peer door's role in the Option A probe)."""

    def run() -> None:
        listener.settimeout(8.0)
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn:
                conn.settimeout(3.0)
                try:
                    data = conn.recv(4096)
                    seen.append(data)
                    conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
                except OSError:
                    pass

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def _http_over(connect: Callable[[], socket.socket]) -> bytes:
    with connect() as sock:
        sock.settimeout(5.0)
        sock.sendall(b"HEAD / HTTP/1.1\r\nHost: peer\r\nConnection: close\r\n\r\n")
        return sock.recv(64)


@pytest.mark.skipif(os.name == "nt", reason="the disposable sshd and the peer's Unix door are POSIX")
def test_real_openssh_windows_option_a_argv_mixed_forwards(tmp_path_factory: pytest.TempPathFactory) -> None:
    """The Windows opener's exact argv (``build_windows_tunnel_argv``) against real OpenSSH: ``-L`` TCP to the peer's
    Unix door and ``-R`` peer Unix socket to a local TCP door, the ``-v`` lines the holder audits, and the stale
    remote socket that forces a fresh session after ``ssh`` dies (sshd's default ``StreamLocalBindUnlink no``)."""
    from ouroboros.peer_ssh_argv import build_windows_tunnel_argv
    from ouroboros.peer_win_ssh import ForwardAudit, _classify_line, windows_forward_lines

    def judged(stderr: str, expected: dict[str, str], local_port: int) -> tuple:
        """The holder's stream audit over ``stderr`` as its drain reads it, and every forward line OpenSSH printed."""
        audit = ForwardAudit(expected, local_port)
        audit.feed(stderr.encode("utf-8", "surrogateescape"))
        kinds = (_classify_line(line.rstrip("\r")) for line in stderr.split("\n"))
        return audit.state(), {message for kind, message in kinds if kind}

    ssh_bin = shutil.which("ssh")
    sshd_bin = shutil.which("sshd") or ("/usr/sbin/sshd" if pathlib.Path("/usr/sbin/sshd").exists() else None)
    keygen_bin = shutil.which("ssh-keygen")
    if not (ssh_bin and sshd_bin and keygen_bin):
        _require_or_skip("ssh / sshd / ssh-keygen not all available")
    base = pathlib.Path(tempfile.mkdtemp(prefix="oa-", dir=default_temp_parent()))
    os.chmod(base, 0o700)
    remote = base / "peer door"  # the remote path keeps a space, as Gate 0 G0-a does
    remote.mkdir(mode=0o700)
    keys = base / "k"
    keys.mkdir(mode=0o700)
    host_key, user_key = keys / "host", keys / "user"
    for key in (host_key, user_key):
        subprocess.run([keygen_bin, "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    (keys / "authorized_keys").write_text(user_key.with_suffix(".pub").read_text(encoding="utf-8"), encoding="utf-8")
    port = _free_tcp_port()
    host_pub = host_key.with_suffix(".pub").read_text(encoding="utf-8").split()[:2]
    (keys / "known_hosts").write_text(f"[127.0.0.1]:{port} {host_pub[0]} {host_pub[1]}\n", encoding="utf-8")
    (keys / "sshd_config").write_text(
        f"Port {port}\nListenAddress 127.0.0.1\nHostKey {host_key}\nAuthorizedKeysFile {keys / 'authorized_keys'}\n"
        "PidFile none\nStrictModes no\nUsePAM no\nPubkeyAuthentication yes\nPasswordAuthentication no\n"
        "KbdInteractiveAuthentication no\nAllowStreamLocalForwarding yes\nAllowTcpForwarding yes\n", encoding="utf-8")
    (keys / "config").write_text(
        f"Host peerhost\n  HostName 127.0.0.1\n  Port {port}\n  User {getpass.getuser()}\n  IdentityFile {user_key}\n"
        f"  IdentitiesOnly yes\n  UserKnownHostsFile {keys / 'known_hosts'}\n", encoding="utf-8")
    owner = ProcessContainer(lifeline=True)
    tunnels: list[subprocess.Popen] = []
    servers: list = []
    door_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    local_door = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sshd = owner.spawn([sshd_bin, "-D", "-e", "-f", str(keys / "sshd_config")], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if not _wait_until(lambda: sshd.poll() is None and socket.socket().connect_ex(("127.0.0.1", port)) == 0, 4.0):
            _require_or_skip("the disposable sshd did not listen")
        door_sock.bind(str(remote / "door.sock"))
        door_sock.listen(4)
        local_door.bind(("127.0.0.1", 0))
        local_door.listen(4)
        door_seen: list[bytes] = []
        local_seen: list[bytes] = []
        servers += [_serve_once_http(door_sock, door_seen), _serve_once_http(local_door, local_seen)]
        door_port = local_door.getsockname()[1]

        def tunnel(session: str) -> tuple[subprocess.Popen, int, str]:
            local_port = _free_tcp_port()
            r_sock = f"{remote}/r-0123456789abcdef-{session}.sock"
            argv = build_windows_tunnel_argv(ssh_bin, alias="peerhost", local_port=local_port,
                                             remote_door_sock=str(remote / "door.sock"), remote_return_sock=r_sock,
                                             local_door_port=door_port)
            argv[1:1] = ["-F", str(keys / "config")]  # the test's own config; every product option stays
            proc = owner.spawn(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            tunnels.append(proc)
            return proc, local_port, r_sock

        first, p1, r1 = tunnel("0000000000a1")
        assert _wait_until(lambda: socket.socket().connect_ex(("127.0.0.1", p1)) == 0 or first.poll() is not None)
        assert _wait_until(lambda: pathlib.Path(r1).exists(), 6.0), "the reverse forward socket never appeared"
        assert _http_over(lambda: socket.create_connection(("127.0.0.1", p1))).startswith(b"HTTP/1.1 200")

        def via_reverse() -> socket.socket:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(r1)
            return sock

        assert _http_over(via_reverse).startswith(b"HTTP/1.1 200")
        assert door_seen and local_seen
        first.kill()
        first.wait(timeout=5)
        stderr = first.stderr.read().decode("utf-8", "surrogateescape")
        ours = windows_forward_lines(local_port=p1, remote_door_sock=str(remote / "door.sock"),
                                     remote_return_sock=r1, door_port=door_port)
        # Every line the holder expects, in real OpenSSH's exact wording, and nothing else that names a forward.
        state, seen = judged(stderr, ours, p1)
        assert {ours["local"], ours["remote"], ours["listening"], ours["success"]} <= seen
        assert (state.stray, state.lost, state.unrequested, state.requested, state.confirmed) == (None, "", False,
                                                                                                   True, True)
        assert _wait_until(lambda: pathlib.Path(r1).exists(), 1.0), "sshd removed the dead session's socket"
        again, p2, r2 = tunnel("0000000000a1")  # the same remote path as the dead session
        _wait_until(lambda: again.poll() is not None, 3.0)  # ExitOnForwardFailure=no: it stays up and reports
        again.kill()
        again.wait(timeout=5)
        refused = again.stderr.read().decode("utf-8", "surrogateescape")
        theirs = windows_forward_lines(local_port=p2, remote_door_sock=str(remote / "door.sock"),
                                       remote_return_sock=r2, door_port=door_port)
        state, seen = judged(refused, theirs, p2)
        assert {theirs["failure"], theirs["refused"]} & seen
        assert state.stray is None and state.refusal in (theirs["failure"], theirs["refused"])
    finally:
        for proc in tunnels:
            if proc.poll() is None:
                proc.kill()
            if proc.stderr is not None and not proc.stderr.closed:
                proc.stderr.close()
        for listener in (door_sock, local_door):
            try:
                listener.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            listener.close()
        for server in servers:
            server.join(timeout=10)
        error = owner.reap()
        owner.close()
        shutil.rmtree(base, ignore_errors=True)
        assert not error, error


def _listens(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


@pytest.mark.skipif(os.name == "nt", reason="the disposable sshd and the peer's Unix door are POSIX")
def test_real_openssh_a_key_sign_in_then_the_peer_s_absent_door_is_retried() -> None:
    """Round 14 P1 on real OpenSSH: sshd offers ``keyboard-interactive``, the key signs in and the peer's door is
    absent (its server restarts). The Windows opener's ``-v`` log keeps the methods offered before the sign-in; the
    probe's failure is read from the failing phase, the door's absence, which the holder retries."""
    from ouroboros.peer_ssh_argv import build_windows_tunnel_argv
    from ouroboros.peer_ssh_exec import REASON_REMOTE_DOOR_UNREACHABLE
    from ouroboros.peer_win_ssh import classify_windows_ssh_failure

    ssh_bin = shutil.which("ssh")
    sshd_bin = shutil.which("sshd") or ("/usr/sbin/sshd" if pathlib.Path("/usr/sbin/sshd").exists() else None)
    keygen_bin = shutil.which("ssh-keygen")
    if not (ssh_bin and sshd_bin and keygen_bin):
        _require_or_skip("ssh / sshd / ssh-keygen not all available")
    base = pathlib.Path(tempfile.mkdtemp(prefix="p1-", dir=default_temp_parent()))
    os.chmod(base, 0o700)
    remote, keys = base / "peer", base / "k"
    remote.mkdir(mode=0o700)
    keys.mkdir(mode=0o700)
    host_key, user_key = keys / "host", keys / "user"
    for key in (host_key, user_key):
        subprocess.run([keygen_bin, "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    (keys / "authorized_keys").write_text(user_key.with_suffix(".pub").read_text(encoding="utf-8"), encoding="utf-8")
    port = _free_tcp_port()
    host_pub = host_key.with_suffix(".pub").read_text(encoding="utf-8").split()[:2]
    (keys / "known_hosts").write_text(f"[127.0.0.1]:{port} {host_pub[0]} {host_pub[1]}\n", encoding="utf-8")
    (keys / "sshd_config").write_text(
        f"Port {port}\nListenAddress 127.0.0.1\nHostKey {host_key}\nAuthorizedKeysFile {keys / 'authorized_keys'}\n"
        "PidFile none\nStrictModes no\nUsePAM no\nPubkeyAuthentication yes\nPasswordAuthentication no\n"
        "KbdInteractiveAuthentication yes\nAllowStreamLocalForwarding yes\nAllowTcpForwarding yes\n", encoding="utf-8")
    (keys / "config").write_text(
        f"Host peerhost\n  HostName 127.0.0.1\n  Port {port}\n  User {getpass.getuser()}\n  IdentityFile {user_key}\n"
        f"  IdentitiesOnly yes\n  UserKnownHostsFile {keys / 'known_hosts'}\n", encoding="utf-8")
    owner = ProcessContainer(lifeline=True)
    local_door = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tunnel: subprocess.Popen | None = None
    try:
        sshd = owner.spawn([sshd_bin, "-D", "-e", "-f", str(keys / "sshd_config")], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not _wait_until(lambda: sshd.poll() is None and _listens(port), 4.0):
            _require_or_skip("the disposable sshd did not listen")
        local_door.bind(("127.0.0.1", 0))
        local_door.listen(1)
        local_port = _free_tcp_port()
        argv = build_windows_tunnel_argv(
            ssh_bin, alias="peerhost", local_port=local_port, remote_door_sock=f"{remote}/door.sock",
            remote_return_sock=f"{remote}/r-0123456789abcdef-0000000000b1.sock",
            local_door_port=local_door.getsockname()[1], allow_identity_agent=False)
        argv[1:1] = ["-F", str(keys / "config")]  # the test's own config; every product option stays
        tunnel = owner.spawn(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        assert _wait_until(lambda: _listens(local_port) or tunnel.poll() is not None), "the -L end never listened"
        try:  # the holder's probe: HEAD over -L; the absent door ends the channel without an answer
            answer = _http_over(lambda: socket.create_connection(("127.0.0.1", local_port)))
        except OSError:
            answer = b""
        assert answer == b"" and tunnel.poll() is None
        tunnel.kill()
        tunnel.wait(timeout=5)
        stderr = tunnel.stderr.read().decode("utf-8", "surrogateescape")
        lines = stderr.lower().splitlines()
        assert any(ln.startswith("debug1: authentications that can continue:") and "keyboard-interactive" in ln
                   for ln in lines), stderr[-2000:]  # the premise: real OpenSSH printed the offered methods
        assert any(ln.startswith(("authenticated to ", "debug1: authentication succeeded (")) for ln in lines)
        assert any("open failed" in ln for ln in lines), stderr[-2000:]
        failure = classify_windows_ssh_failure(  # exactly as WindowsPeerSshHolder._rise_once reads a failed probe
            f"remote peer door closed connection without HTTP response\n{stderr}", returncode=255, stage="probe")
        assert (failure.reason, failure.subreason) == (REASON_REMOTE_DOOR_UNREACHABLE, "open_failed"), failure
    finally:
        if tunnel is not None:
            if tunnel.poll() is None:
                tunnel.kill()
            if tunnel.stderr is not None:
                tunnel.stderr.close()
        local_door.close()
        error = owner.reap()
        owner.close()
        shutil.rmtree(base, ignore_errors=True)
        assert not error, error


@pytest.mark.skipif(os.name == "nt", reason="the disposable sshd is POSIX")
def test_real_openssh_too_many_authentication_failures_waits_for_the_owner() -> None:
    """Round 15 P1 on real OpenSSH: ``MaxAuthTries 1`` ends the sign-in after the first refused key. Both openers' own
    argv (the Windows tunnel's ``-v``, the POSIX master's VERBOSE) print "Too many authentication failures", and both
    classifiers name it the owner's auth failure, which the holder never retries."""
    from ouroboros.peer_ssh_argv import build_master_argv, build_windows_tunnel_argv
    from ouroboros.peer_ssh_exec import REASON_AUTH_REQUIRED, classify_ssh_failure
    from ouroboros.peer_win_ssh import classify_windows_ssh_failure

    ssh_bin = shutil.which("ssh")
    sshd_bin = shutil.which("sshd") or ("/usr/sbin/sshd" if pathlib.Path("/usr/sbin/sshd").exists() else None)
    keygen_bin = shutil.which("ssh-keygen")
    if not (ssh_bin and sshd_bin and keygen_bin):
        _require_or_skip("ssh / sshd / ssh-keygen not all available")
    base = pathlib.Path(tempfile.mkdtemp(prefix="p1t-", dir=default_temp_parent()))
    os.chmod(base, 0o700)
    keys = base / "k"
    keys.mkdir(mode=0o700)
    host_key, wrong_key, user_key = keys / "host", keys / "wrong", keys / "user"
    for key in (host_key, wrong_key, user_key):
        subprocess.run([keygen_bin, "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    (keys / "authorized_keys").write_text(user_key.with_suffix(".pub").read_text(encoding="utf-8"), encoding="utf-8")
    port = _free_tcp_port()
    host_pub = host_key.with_suffix(".pub").read_text(encoding="utf-8").split()[:2]
    (keys / "known_hosts").write_text(f"[127.0.0.1]:{port} {host_pub[0]} {host_pub[1]}\n", encoding="utf-8")
    (keys / "sshd_config").write_text(
        f"Port {port}\nListenAddress 127.0.0.1\nHostKey {host_key}\nAuthorizedKeysFile {keys / 'authorized_keys'}\n"
        "PidFile none\nStrictModes no\nUsePAM no\nPubkeyAuthentication yes\nPasswordAuthentication no\n"
        "KbdInteractiveAuthentication no\nMaxAuthTries 1\n", encoding="utf-8")
    (keys / "config").write_text(  # a refused key is offered first, as an agent's or a default key may be
        f"Host peerhost\n  HostName 127.0.0.1\n  Port {port}\n  User {getpass.getuser()}\n  IdentityFile {wrong_key}\n"
        f"  IdentityFile {user_key}\n  IdentitiesOnly yes\n  UserKnownHostsFile {keys / 'known_hosts'}\n",
        encoding="utf-8")
    owner = ProcessContainer(lifeline=True)
    door = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sshd = owner.spawn([sshd_bin, "-D", "-e", "-f", str(keys / "sshd_config")], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not _wait_until(lambda: sshd.poll() is None and _listens(port), 4.0):
            _require_or_skip("the disposable sshd did not listen")
        door.bind(("127.0.0.1", 0))
        door.listen(1)
        openers = {
            "windows": (build_windows_tunnel_argv(
                ssh_bin, alias="peerhost", local_port=_free_tcp_port(), remote_door_sock=f"{base}/door.sock",
                remote_return_sock=f"{base}/r-0123456789abcdef-0000000000c1.sock",
                local_door_port=door.getsockname()[1], allow_identity_agent=False), classify_windows_ssh_failure),
            "posix": (build_master_argv(ssh_bin, control_socket=base / "m.sock", alias="peerhost",
                                        allow_identity_agent=False), classify_ssh_failure),
        }
        for name, (argv, classify) in openers.items():
            argv[1:1] = ["-F", str(keys / "config")]  # the test's own config; every product option stays
            proc = owner.spawn(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                _out, err = proc.communicate(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                _out, err = proc.communicate()
            stderr = err.decode("utf-8", "surrogateescape")
            assert proc.returncode == 255 and "too many authentication failures" in stderr.lower(), (name, stderr)
            failure = classify(stderr, returncode=proc.returncode)
            assert failure.reason == REASON_AUTH_REQUIRED, (name, failure, stderr[-2000:])
    finally:
        door.close()
        error = owner.reap()
        owner.close()
        shutil.rmtree(base, ignore_errors=True)
        assert not error, error


@contextlib.contextmanager
def _v3_box(monkeypatch: pytest.MonkeyPatch, allow_tcp: str):
    """A disposable sshd with ``AllowTcpForwarding <allow_tcp>``, the TLS letters door of a v3 host on a loopback port
    behind it, and the data root of its opener (``stand.root``). ``ssh`` is OpenSSH with the test's own config."""
    ssh_bin = shutil.which("ssh")
    sshd_bin = shutil.which("sshd") or ("/usr/sbin/sshd" if pathlib.Path("/usr/sbin/sshd").exists() else None)
    keygen_bin = shutil.which("ssh-keygen")
    if not (ssh_bin and sshd_bin and keygen_bin):
        _require_or_skip("ssh / sshd / ssh-keygen not all available")
    base = pathlib.Path(tempfile.mkdtemp(prefix="v3-", dir=default_temp_parent()))
    keys = base / "k"
    keys.mkdir(mode=0o700)
    host_key, user_key = keys / "host", keys / "user"
    for key in (host_key, user_key):
        subprocess.run([keygen_bin, "-q", "-t", "ed25519", "-N", "", "-f", str(key)], check=True)
    (keys / "authorized_keys").write_text(user_key.with_suffix(".pub").read_text(encoding="utf-8"), encoding="utf-8")
    port = _free_tcp_port()
    host_pub = host_key.with_suffix(".pub").read_text(encoding="utf-8").split()[:2]
    (keys / "known_hosts").write_text(f"[127.0.0.1]:{port} {host_pub[0]} {host_pub[1]}\n", encoding="utf-8")
    (keys / "sshd_config").write_text(
        f"Port {port}\nListenAddress 127.0.0.1\nHostKey {host_key}\nAuthorizedKeysFile {keys / 'authorized_keys'}\n"
        "PidFile none\nStrictModes no\nUsePAM no\nPubkeyAuthentication yes\nPasswordAuthentication no\n"
        f"KbdInteractiveAuthentication no\nAllowTcpForwarding {allow_tcp}\n", encoding="utf-8")
    (keys / "config").write_text(
        f"Host peerhost\n  HostName 127.0.0.1\n  Port {port}\n  User {getpass.getuser()}\n  IdentityFile {user_key}\n"
        f"  IdentitiesOnly yes\n  UserKnownHostsFile {keys / 'known_hosts'}\n", encoding="utf-8")
    wrapper = keys / "ssh"
    wrapper.write_text(f'#!/bin/sh\nfor a in "$@"; do if [ "$a" = "-F" ]; then exec {ssh_bin} "$@"; fi; done\n'
                       f'exec {ssh_bin} -F {keys / "config"} "$@"\n', encoding="utf-8")
    wrapper.chmod(0o700)
    owner = ProcessContainer(lifeline=True)
    try:
        sshd = owner.spawn([sshd_bin, "-D", "-e", "-f", str(keys / "sshd_config")], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if not _wait_until(lambda: sshd.poll() is None and _listens(port), 4.0):
            _require_or_skip("the disposable sshd did not listen")
        stand, listener = LinkStand(base, monkeypatch), _loopback_listener()
        identity = _identity(stand.host_root)
        with _Door(stand.host_root, identity, listener, door="win_tls") as door:
            yield SimpleNamespace(stand=stand, root=stand.root, owner=owner, ssh=str(wrapper), door=door,
                                  host=HostDoor(identity.cert_sha256, listener.getsockname()[1]))
    finally:
        error = owner.reap()
        owner.close()
        door_dir = peer_channel.resolve_door_dir(base / "mac")
        if str(door_dir).startswith("/tmp/ouroboros-peer-"):
            shutil.rmtree(door_dir, ignore_errors=True)
        shutil.rmtree(base, ignore_errors=True)
        assert not error, error


def _answer(door: HostDoor) -> int:
    """The HTTP status of a pinned TLS ``HEAD /`` to ``door``'s port on this computer."""
    return peer_tls.probe(peer_tls.DoorEndpoint(port=door.port), door.cert_sha256, timeout_sec=5.0)


@contextlib.contextmanager
def _posix_v3_holder(box: Any):
    issued = itertools.count(1)
    holder = peer_ssh_tls.PosixTlsHolder(
        link_id="0123456789abcdef0123456789abcdef", alias="peerhost", remote_door_dir=box.host, drive_root=box.root,
        local_dir=peer_channel.ensure_door_dir(box.root, create=True), next_session=lambda: f"{next(issued):012x}",
        ssh_executable=box.ssh, allow_identity_agent=False, initial_backoff_sec=0.1)
    _boot, stop_doors = _boot_doors(box.root)
    try:
        with acting_as(box.root):
            assert holder.start() is True, holder.status()
            yield holder
    finally:
        holder.stop(timeout_sec=2.0)
        stop_doors()


@contextlib.contextmanager
def _windows_v3_tunnel(box: Any):
    """The Windows opener's exact ``ssh`` command line and its audit, over this system's OpenSSH; its own TLS door is on
    a loopback port, as on Windows."""
    listener, identity, local_port = _loopback_listener(), _identity(box.root), _free_tcp_port()
    own = HostDoor(identity.cert_sha256, listener.getsockname()[1])
    argv = build_windows_tls_tunnel_argv(box.ssh, alias="peerhost", local_port=local_port, local_door_port=own.port,
                                         remote_door_port=box.host.port, allow_identity_agent=False)
    ours = peer_ssh_tls.windows_tls_forward_lines(local_port=local_port, remote_door_port=box.host.port,
                                                  door_port=own.port)
    audit = peer_win_ssh.ForwardAudit(ours, local_port, allocated_to=f"127.0.0.1:{own.port}")
    with _Door(box.root, identity, listener, door="win_tls"):
        proc = box.owner.spawn(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        said, reader = peer_win_ssh.start_audited_stderr_drain(proc, lambda: None, audit)
        try:
            assert _wait_until(lambda: _listens(local_port) or proc.poll() is not None), said()
            yield SimpleNamespace(own=own, local_port=local_port, audit=audit, said=said, ours=ours)
        finally:
            proc.kill()
            proc.wait(timeout=5)
            reader.join(timeout=5)


@pytest.mark.skipif(os.name == "nt", reason="the disposable sshd is POSIX")
def test_real_openssh_a_v3_session_joins_the_two_tls_doors(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both openers' own commands on real OpenSSH: ``-L`` ends at the host's TLS door, and the port sshd chose for
    ``-R 127.0.0.1:0`` ends at the opener's. macOS and Linux read it from the ControlMaster client's output, Windows from
    the audited ``-v`` lines, every one of them in the exact form the audit expects."""
    with _v3_box(monkeypatch, "yes") as box:
        with _posix_v3_holder(box) as holder:
            assert _wait_until(lambda: holder.status().state == STATE_UP, 15.0), holder.status()
            session, own = holder._current_session, peer_door.ensure_tls_door_running(box.root)
            assert session.remote_door == f"127.0.0.1:{box.host.port}" and session.local_door == own["socket_path"]
            back = HostDoor(own["door_cert_sha256"], peer_opener_tls.return_port(session.remote_end))
            assert _answer(back) == _answer(box.host)
            with pytest.raises(peer_tls.PeerCertMismatch):
                _answer(HostDoor(box.host.cert_sha256, back.port))
            assert box.door.requests[0]["method"] == "HEAD"  # the holder's own probe, before it asked for -R
        with _windows_v3_tunnel(box) as tunnel:
            assert _wait_until(lambda: tunnel.audit.state().confirmed), tunnel.said()
            state = tunnel.audit.state()
            assert (state.stray, state.lost, state.unrequested, state.refusal) == (None, "", False, ""), tunnel.said()
            assert (_answer(HostDoor(box.host.cert_sha256, tunnel.local_port))
                    == _answer(HostDoor(tunnel.own.cert_sha256, state.allocated)))


@pytest.mark.skipif(os.name == "nt", reason="the disposable sshd is POSIX")
def test_real_openssh_a_server_that_allows_no_return_forward_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    """``AllowTcpForwarding local``: the host's door answers and sshd refuses ``-R``. The Windows opener's ``-v`` shows
    sshd's reason (waits for the owner); the ControlMaster client only says that the port was refused (retried)."""
    with _v3_box(monkeypatch, "local") as box:
        with _posix_v3_holder(box) as holder:
            assert _wait_until(lambda: holder.status().reason == REASON_FORWARDING_REFUSED, 15.0), holder.status()
            assert holder.status().subreason == "return_port_refused", holder.status()
        with _windows_v3_tunnel(box) as tunnel:
            assert _wait_until(lambda: tunnel.audit.state().refusal), tunnel.said()
            state = tunnel.audit.state()
            assert state.stray is None and not state.confirmed and state.allocated == 0
            assert _answer(HostDoor(box.host.cert_sha256, tunnel.local_port))
            failure = peer_win_ssh.classify_windows_ssh_failure(f"{state.refusal}\n{tunnel.said()}", stage="forward")
            assert (failure.reason, failure.subreason) == (REASON_FORWARDING_REFUSED, "disabled"), tunnel.said()
