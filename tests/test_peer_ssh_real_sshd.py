"""Real OpenSSH (ephemeral unprivileged sshd) test for ``ouroboros.peer_ssh`` & letters over UDS."""
from __future__ import annotations

import getpass
import os
import pathlib
import shutil
import socket
import subprocess
import tempfile
import time
from typing import Callable

import pytest

import ouroboros.peer_channel as peer_channel
import ouroboros.peer_links as peer_links
import ouroboros.peer_replies as peer_replies
import ouroboros.peer_ssh as peer_ssh
from ouroboros import install_identity
from ouroboros.install_identity import acting_as
from ouroboros.peer_ssh_exec import STATE_UP
from ouroboros.process_containment import ProcessContainer
from ouroboros.test_environment import default_temp_parent
from tests._peer_letters_shared import init_control_state
from tests.test_peer_door import _serve_door_in_thread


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
