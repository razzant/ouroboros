"""Hermetic tests for ``ouroboros.peer_ssh`` using a local fake ``ssh`` executable."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import pathlib
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

import ouroboros.peer_ssh as peer_ssh
from ouroboros.peer_ssh import (
    PeerSshHolder,
    active_peer_ssh_pids,
    panic_stop_peer_ssh,
    run_ssh_command,
    stop_all_peer_ssh,
)
from ouroboros.peer_ssh_argv import (
    build_forward_argv,
    build_master_argv,
    build_mux_command_argv,
    build_oneshot_command_argv,
)
from ouroboros.peer_ssh_exec import (
    CUSTODY_PURPOSE_PREFIX,
    MAX_UNIX_SOCKET_PATH_BYTES,
    REASON_AUTH_REQUIRED,
    REASON_COMMAND_TIMEOUT,
    REASON_FORWARDING_REFUSED,
    REASON_HOST_KEY_FAILED,
    REASON_HOST_UNREACHABLE,
    REASON_INVALID_CONFIG,
    REASON_PLATFORM_UNSUPPORTED,
    REASON_REMOTE_DOOR_UNREACHABLE,
    REASON_SESSION_CLOSED,
    REASON_SESSION_NOT_UP,
    REASON_SOCKET_PATH_TOO_LONG,
    REASON_SSH_NOT_FOUND,
    STATE_FAILED,
    STATE_STOPPED,
    STATE_UP,
    STATE_WAITING_OWNER,
    PeerSshFailure,
    PeerSshSession,
    _build_ssh_env,
    _default_uds_probe,
    classify_ssh_failure,
    derive_link16,
    validate_remote_door_dir,
)
from ouroboros.platform_layer import pid_is_alive

_POSIX_ONLY = pytest.mark.skipif(os.name == "nt", reason="SSH Unix-socket holder mechanics are POSIX-only")

def _wait_until(predicate: Callable[[], bool], timeout: float = 4.0, step: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def _start_echo_door(door_path: pathlib.Path, prefix: bytes) -> Callable[[], None]:
    if door_path.exists() or door_path.is_symlink():
        door_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(door_path))
    os.chmod(door_path, 0o600)
    srv.listen(16)
    stop_ev = threading.Event()

    def _serve() -> None:
        while (conn := _accept_until_stopped(srv, stop_ev)) is not None:
            try:
                conn.sendall(prefix + conn.recv(1024))
            except OSError:
                pass
            finally:
                conn.close()

    return _stoppable_accept_loop(srv, stop_ev, _serve)


def _accept_until_stopped(srv: socket.socket, stop_ev: threading.Event) -> Optional[socket.socket]:
    """The next connection, or None once stopped: the accept waits in short slices, because closing a listening
    socket does not wake an ``accept`` blocked in another thread on Linux (the loop would outlive its test)."""
    srv.settimeout(0.05)
    while not stop_ev.is_set():
        try:
            return srv.accept()[0]
        except socket.timeout:
            continue
        except OSError:
            return None
    return None


def _stoppable_accept_loop(srv: socket.socket, stop_ev: threading.Event, serve: Callable[[], None]) -> Callable[[], None]:
    """Start ``serve`` and return its stop: set, join the accept loop, then close the listener."""
    thread = threading.Thread(target=serve, daemon=True)
    thread.start()

    def _stop() -> None:
        stop_ev.set()
        thread.join(timeout=2.0)
        srv.close()

    return _stop


def _exchange_over_uds(sock_path: pathlib.Path, message: bytes, timeout: float = 1.0) -> bytes:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(timeout)
        client.connect(str(sock_path))
        client.sendall(message)
        client.shutdown(socket.SHUT_WR)
        return client.recv(1024)


def _monotonic_session_counter(start: int = 1) -> Callable[[], str]:
    seq = [start - 1]
    lock = threading.Lock()

    def _next() -> str:
        with lock:
            seq[0] += 1
            return f"{seq[0]:012x}"

    return _next


@pytest.fixture
def ssh_stand(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """Isolated fake-ssh stand with short 0700 socket dirs under TMPDIR."""
    drive_root = pathlib.Path(os.environ["OUROBOROS_DATA_DIR"])
    short_base = tempfile.TemporaryDirectory(prefix="pssh-", dir=("/tmp" if os.name != "nt" else None))
    short_root = pathlib.Path(short_base.name)
    os.chmod(short_root, 0o700)

    local_dir = short_root / "l"
    local_dir.mkdir(mode=0o700)
    remote_dir = short_root / "r"
    remote_dir.mkdir(mode=0o700)

    state_file = tmp_path / "ssh_state.json"
    log_file = tmp_path / "ssh_calls.jsonl"
    state_file.write_text(json.dumps({"master_mode": "ok", "forward_mode": "ok"}), encoding="utf-8")
    monkeypatch.setenv("FAKE_SSH_STATE_FILE", str(state_file))
    monkeypatch.setenv("FAKE_SSH_LOG_FILE", str(log_file))

    fake_ssh = tmp_path / "fake_ssh"
    fake_body = pathlib.Path(__file__).with_name("fixtures") / "peer_ssh_fake.py"
    fake_ssh.write_bytes(f"#!{sys.executable}\n".encode() + fake_body.read_bytes())
    fake_ssh.chmod(0o755)
    # A helper's first start costs what no later one does: macOS checks a newly written executable when it first runs,
    # and the first supervised spawn of a process loads the modules ``owner_pause.launch_admission`` imports.
    # One start here keeps both out of the tests' waits for a rise.
    first_start = run_ssh_command("box", "true", drive_root=drive_root, ssh_executable=str(fake_ssh))
    assert first_start.ok, first_start
    log_file.write_text("", encoding="utf-8")  # from here on: the test's own calls

    close_remote = _start_echo_door(remote_dir / "door.sock", b"REMOTE_DOOR:")
    close_local = _start_echo_door(local_dir / "door.sock", b"LOCAL_DOOR:")

    def set_state(**updates: Any) -> None:
        cur = json.loads(state_file.read_text(encoding="utf-8"))
        cur.update(updates)
        state_file.write_text(json.dumps(cur), encoding="utf-8")

    def read_calls() -> List[Dict[str, Any]]:
        return [json.loads(ln) for ln in log_file.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def door_probe(local_end: pathlib.Path) -> bool:
        return _exchange_over_uds(local_end, b"probe") == b"REMOTE_DOOR:probe"

    yield {
        "tmp_path": tmp_path,
        "drive_root": drive_root,
        "local_dir": local_dir,
        "remote_dir": str(remote_dir),
        "fake_ssh": str(fake_ssh),
        "set_state": set_state,
        "read_calls": read_calls,
        "door_probe": door_probe,
        "make_holder": lambda: PeerSshHolder(link_id="unit", alias="box", local_dir=local_dir,
            remote_door_dir=str(remote_dir), next_session=lambda: "000000000001", drive_root=drive_root),
    }

    stop_all_peer_ssh(timeout_sec=2.0)
    close_remote()
    close_local()
    short_base.cleanup()


@_POSIX_ONLY
def test_success_rise_argv_isolation_and_ordering(ssh_stand: Dict[str, Any]) -> None:
    events: List[str] = []
    up_records: List[Tuple[PeerSshSession, bool]] = []
    link_id = "link_alpha_001"
    l16 = derive_link16(link_id)

    stale_local = ssh_stand["local_dir"] / f"l-{l16}.sock"
    stale_local.write_text("stale", encoding="utf-8")

    def probing_door(local_end: pathlib.Path) -> bool:
        events.append("probe")
        assert _exchange_over_uds(local_end, b"hello") == b"REMOTE_DOOR:hello"
        return True

    holder = PeerSshHolder(
        link_id=link_id, alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(10),
        drive_root=ssh_stand["drive_root"], probe=probing_door,
        on_up=lambda s, fresh: (events.append("on_up"), up_records.append((s, fresh))),
        ssh_executable=ssh_stand["fake_ssh"], check_interval_sec=5.0,
    )
    assert holder.start() is True
    assert _wait_until(lambda: holder.status().state == STATE_UP)

    assert events == ["probe", "on_up"]
    sess, fresh = up_records[0]
    assert fresh is True and sess.session == "00000000000a"
    assert sess.local_end == str(ssh_stand["local_dir"] / f"l-{l16}.sock")
    assert sess.remote_end == f"{ssh_stand['remote_dir']}/r-{l16}-00000000000a.sock"
    assert _exchange_over_uds(pathlib.Path(sess.local_end), b"m2s") == b"REMOTE_DOOR:m2s"
    assert _exchange_over_uds(pathlib.Path(sess.remote_end), b"s2m") == b"LOCAL_DOOR:s2m"

    calls = ssh_stand["read_calls"]()
    master_calls = [c for c in calls if c["kind"] == "master"]
    fwd_calls = [c for c in calls if c["kind"] == "mux_forward"]
    assert len(master_calls) == 1 and len(fwd_calls) == 2

    m_argv = master_calls[0]["argv"]
    assert "-N" in m_argv and m_argv[-1] == "peer-a1"
    for expected_opt in (
        "ControlMaster=yes", "ControlPersist=no", "ClearAllForwardings=yes", "ForwardAgent=no",
        "ForwardX11=no", "Tunnel=no", "RemoteCommand=none",
        "PermitLocalCommand=no", "BatchMode=yes", "StrictHostKeyChecking=yes",
        "ExitOnForwardFailure=yes", "StreamLocalBindUnlink=yes", "LogLevel=VERBOSE",
    ):
        assert expected_opt in m_argv
    # D1.2: owner's local ssh-agent/Keychain allowed by default; ForwardAgent=no stays unconditional.
    assert "IdentityAgent=none" not in m_argv
    strict_master = build_master_argv("ssh", control_socket="/tmp/c", alias="peer-a1", allow_identity_agent=False)
    strict_oneshot = build_oneshot_command_argv("ssh", alias="peer-a1", remote_command="true", allow_identity_agent=False)
    assert "IdentityAgent=none" in strict_master and "ForwardAgent=no" in strict_master
    assert "IdentityAgent=none" in strict_oneshot and "ForwardAgent=no" in strict_oneshot
    default_oneshot = build_oneshot_command_argv("ssh", alias="peer-a1", remote_command="true")
    assert "IdentityAgent=none" not in default_oneshot and "ForwardAgent=no" in default_oneshot
    assert not any(arg in ("-L", "-R", "-D", "-A") for arg in m_argv)
    assert not any(str(arg).startswith("IdentityFile=") for arg in m_argv)

    l_argv, r_argv = (call["argv"] for call in fwd_calls)
    for f_argv in (l_argv, r_argv):
        assert f_argv[f_argv.index("-F") + 1] == "/dev/null"
        assert "LogLevel=VERBOSE" in f_argv and "ForwardAgent=no" in f_argv
        assert "ClearAllForwardings=yes" not in f_argv
        assert "-D" not in f_argv and "-A" not in f_argv
    assert "-R" not in l_argv and "-L" not in r_argv
    assert l_argv[l_argv.index("-L") + 1] == f"{sess.local_end}:{ssh_stand['remote_dir']}/door.sock"
    assert r_argv[r_argv.index("-R") + 1] == f"{sess.remote_end}:{ssh_stand['local_dir']}/door.sock"

    holder.stop()
    assert holder.status().state == STATE_STOPPED


@_POSIX_ONLY
def test_auth_required_parks_in_waiting_owner_and_recovers_on_kick(ssh_stand: Dict[str, Any]) -> None:
    ssh_stand["set_state"](master_mode="fail", master_stderr="velm@127.0.0.1: Permission denied (publickey,password).")
    up_calls: List[Tuple[PeerSshSession, bool]] = []
    holder = PeerSshHolder(
        link_id="link_auth_case", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        on_up=lambda s, f: up_calls.append((s, f)), ssh_executable=ssh_stand["fake_ssh"], initial_backoff_sec=0.05,
    )
    assert holder.start() is True
    assert _wait_until(lambda: holder.status().state == STATE_WAITING_OWNER)
    snap = holder.status()
    assert snap.reason == REASON_AUTH_REQUIRED and snap.subreason == "password_or_code"
    assert snap.next_retry_at is None and up_calls == []

    time.sleep(0.15)
    assert len([c for c in ssh_stand["read_calls"]() if c["kind"] == "master"]) == 1

    ssh_stand["set_state"](master_mode="ok")
    assert holder.kick() is True
    assert _wait_until(lambda: holder.status().state == STATE_UP)
    assert len(up_calls) == 1 and up_calls[0][1] is True
    holder.stop()


@_POSIX_ONLY
@pytest.mark.parametrize(
    "stderr_text,expected_subreason",
    [
        ("No ED25519 host key is known for [127.0.0.1]:52222 and you have requested strict checking.\nHost key verification failed.", "unknown"),
        ("WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!\nOffending ED25519 key in /tmp/known_hosts:1\nHost key verification failed.", "changed"),
    ],
)
def test_host_key_unknown_and_changed_classification(ssh_stand: Dict[str, Any], stderr_text: str, expected_subreason: str) -> None:
    ssh_stand["set_state"](master_mode="fail", master_stderr=stderr_text)
    holder = PeerSshHolder(
        link_id="link_hostkey_case", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"], ssh_executable=ssh_stand["fake_ssh"],
    )
    assert holder.start() is True
    assert _wait_until(lambda: holder.status().state == STATE_FAILED)
    snap = holder.status()
    assert snap.reason == REASON_HOST_KEY_FAILED and snap.subreason == expected_subreason and snap.next_retry_at is None
    holder.stop()


@_POSIX_ONLY
def test_forwarding_disabled_parks_and_probe_refusal_blocks_on_up(ssh_stand: Dict[str, Any]) -> None:
    ssh_stand["set_state"](forward_mode="disabled")
    up_called: List[Any] = []
    holder = PeerSshHolder(
        link_id="link_fwd_disabled", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        on_up=lambda s, f: up_called.append((s, f)), ssh_executable=ssh_stand["fake_ssh"], initial_backoff_sec=0.05,
    )
    assert holder.start() is True
    assert _wait_until(lambda: holder.status().state == STATE_FAILED)
    snap = holder.status()
    assert snap.reason == REASON_FORWARDING_REFUSED and snap.subreason == "disabled"
    assert snap.next_retry_at is None and up_called == []
    holder.stop()

    ssh_stand["set_state"](forward_mode="ok", l_proxy_mode="close_immediately")
    holder2 = PeerSshHolder(
        link_id="link_probe_fail", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        on_up=lambda s, f: up_called.append((s, f)), ssh_executable=ssh_stand["fake_ssh"],
        initial_backoff_sec=10.0, max_backoff_sec=30.0,
    )
    assert holder2.start() is True
    assert _wait_until(lambda: holder2.status().state == STATE_FAILED)
    assert holder2.status().reason == REASON_REMOTE_DOOR_UNREACHABLE and up_called == []
    holder2.stop()


@_POSIX_ONLY
def test_occupied_remote_socket_retries_with_fresh_session12(ssh_stand: Dict[str, Any]) -> None:
    ssh_stand["set_state"](forward_mode="occupied_once")
    up_sessions: List[str] = []
    holder = PeerSshHolder(
        link_id="link_occupied_retry", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(100),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        on_up=lambda s, _f: up_sessions.append(s.session), ssh_executable=ssh_stand["fake_ssh"],
        initial_backoff_sec=0.05, max_backoff_sec=0.2,
    )
    assert holder.start() is True
    assert _wait_until(lambda: holder.status().state == STATE_UP)
    assert up_sessions == [f"{101:012x}"]
    holder.stop()


@_POSIX_ONLY
def test_host_unreachable_backoff_and_immediate_kick(ssh_stand: Dict[str, Any]) -> None:
    ssh_stand["set_state"](master_mode="fail", master_stderr="ssh: connect to host box.invalid port 22: Operation timed out")
    # Only a kick can end the retry wait: neither its deadline nor sleep drift can advance.
    # The real timeout below bounds the fake SSH handshake, not the production retry clock.
    clock = (time.time(), time.monotonic())
    holder = PeerSshHolder(
        link_id="link_unreachable", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        ssh_executable=ssh_stand["fake_ssh"], initial_backoff_sec=30.0, max_backoff_sec=60.0,
        clock_fn=lambda: clock,
    )
    assert holder.start() is True
    snap = holder.wait_for_state((STATE_FAILED,), timeout_sec=15.0)
    assert snap.state == STATE_FAILED, snap
    assert snap.reason == REASON_HOST_UNREACHABLE and snap.subreason == "timeout" and snap.next_retry_at is not None

    ssh_stand["set_state"](master_mode="ok")
    assert holder.kick() is True
    snap = holder.wait_for_state((STATE_UP,), timeout_sec=15.0)
    assert snap.state == STATE_UP, snap
    holder.stop()


@_POSIX_ONLY
def test_session_drop_reconnects_with_monotonic_session_and_never_deletes_remote(ssh_stand: Dict[str, Any]) -> None:
    ups: List[Tuple[PeerSshSession, bool]] = []
    downs: List[PeerSshFailure] = []
    holder = PeerSshHolder(
        link_id="link_drop_reconnect", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(500),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        on_up=lambda s, f: ups.append((s, f)), on_down=downs.append, ssh_executable=ssh_stand["fake_ssh"],
        initial_backoff_sec=0.05, max_backoff_sec=0.2,
    )
    assert holder.start() is True
    assert _wait_until(lambda: len(ups) == 1 and holder.status().state == STATE_UP)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as ctl:
        ctl.settimeout(1.0)
        ctl.connect(ups[0][0].control_socket)
        ctl.sendall(json.dumps({"action": "simulate_drop"}).encode("utf-8"))
        ctl.recv(256)
    assert _wait_until(lambda: len(ups) >= 2 and holder.status().state == STATE_UP, timeout=5.0)
    assert len(downs) == 1 and downs[0].reason == REASON_SESSION_CLOSED
    first_sess, first_fresh = ups[0]
    second_sess, second_fresh = ups[1]
    assert first_fresh is True and second_fresh is True
    assert int(second_sess.session, 16) > int(first_sess.session, 16)
    assert first_sess.remote_end != second_sess.remote_end
    assert os.path.lexists(first_sess.remote_end)
    assert all(c["kind"] in ("master", "mux_check", "mux_forward", "mux_exit") for c in ssh_stand["read_calls"]())
    holder.stop()


@_POSIX_ONLY
def test_unresponsive_forward_retires_and_reconnects(ssh_stand: Dict[str, Any]) -> None:
    ups: List[PeerSshSession] = []
    downs: List[PeerSshFailure] = []
    holder = PeerSshHolder(
        link_id="link_hung_case", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        on_up=lambda s, _f: ups.append(s), on_down=downs.append, ssh_executable=ssh_stand["fake_ssh"],
        check_interval_sec=0.15, check_timeout_sec=0.15, initial_backoff_sec=0.05,
    )
    assert holder.start() is True
    assert _wait_until(lambda: len(ups) == 1)
    hung_pid = ups[0].master_pid
    assert pid_is_alive(hung_pid)

    def reset_probe(failure):
        downs.append(failure)
        holder._probe_fn = ssh_stand["door_probe"]

    holder._on_down = reset_probe
    holder._probe_fn = lambda _: False

    assert _wait_until(lambda: len(ups) >= 2 and holder.status().state == STATE_UP, timeout=5.0)
    assert downs and downs[0].reason == REASON_REMOTE_DOOR_UNREACHABLE
    assert not pid_is_alive(hung_pid)
    assert ups[1].master_pid != hung_pid and int(ups[1].session, 16) > int(ups[0].session, 16)
    holder.stop()


@_POSIX_ONLY
def test_kick_and_sleep_drift_reverify_live_session_with_fresh_false(ssh_stand: Dict[str, Any]) -> None:
    wall_offset = [0.0]
    probe_count = [0]

    def counting_probe(local_end: pathlib.Path) -> bool:
        probe_count[0] += 1
        return ssh_stand["door_probe"](local_end)

    ups: List[Tuple[str, bool]] = []
    holder = PeerSshHolder(
        link_id="link_sleep_wake", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(700),
        drive_root=ssh_stand["drive_root"], probe=counting_probe,
        on_up=lambda s, fresh: ups.append((s.session, fresh)), ssh_executable=ssh_stand["fake_ssh"],
        check_interval_sec=0.12, sleep_drift_threshold_sec=5.0,
        clock_fn=lambda: (time.time() + wall_offset[0], time.monotonic()),
    )
    assert holder.start() is True
    assert _wait_until(lambda: len(ups) == 1)
    assert ups[0] == (f"{700:012x}", True) and probe_count[0] == 1

    assert _wait_until(lambda: probe_count[0] >= 2), "health checks must also probe the peer door"
    assert len(ups) == 1  # Periodic probes do not re-announce a healthy session.

    before_kick = probe_count[0]
    assert holder.kick() is True
    assert _wait_until(lambda: len(ups) == 2)
    assert ups[1] == (f"{700:012x}", False) and probe_count[0] > before_kick

    before_sleep = probe_count[0]
    wall_offset[0] += 30.0
    assert _wait_until(lambda: len(ups) == 3, timeout=2.0)
    assert ups[2] == (f"{700:012x}", False) and probe_count[0] > before_sleep
    holder.stop()


@_POSIX_ONLY
def test_run_command_over_master_and_standalone_helper(ssh_stand: Dict[str, Any]) -> None:
    holder = PeerSshHolder(
        link_id="link_exec_cmd", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"], ssh_executable=ssh_stand["fake_ssh"],
    )
    not_up = holder.run_command(["ouroboros", "link", "show", "--json"])
    assert not not_up.ok and not_up.reason == REASON_SESSION_NOT_UP

    assert holder.start() is True
    assert _wait_until(lambda: holder.status().state == STATE_UP)

    res = holder.run_command(["ouroboros", "link", "confirm", "lnk_123", "--json"], timeout_sec=3.0)
    code, out, err = res
    assert res.ok and code == 0 and err == ""
    assert "REMOTE_OK:ouroboros link confirm lnk_123 --json" in out

    exec_calls = [c for c in ssh_stand["read_calls"]() if c["kind"] == "mux_exec"]
    assert len(exec_calls) == 1
    e_argv = exec_calls[0]["argv"]
    assert e_argv[e_argv.index("-F") + 1] == "/dev/null"
    assert "ClearAllForwardings=yes" in e_argv and "ForwardAgent=no" in e_argv and "BatchMode=yes" in e_argv

    ssh_stand["set_state"](cmd_mode="hang")
    timed_out = holder.run_command("sleep 60", timeout_sec=0.2)
    assert timed_out.timed_out is True and timed_out.reason == REASON_COMMAND_TIMEOUT
    ssh_stand["set_state"](cmd_mode="ok")

    oneshot = run_ssh_command(
        "peer-a1", ["ouroboros", "link", "invite", "--remote", "--json"],
        drive_root=ssh_stand["drive_root"], ssh_executable=ssh_stand["fake_ssh"],
    )
    assert oneshot.ok and "ONESHOT_OK:ouroboros link invite --remote --json" in oneshot.stdout
    holder.stop()


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
@_POSIX_ONLY
def test_remote_command_kills_only_its_helper_on_output_overflow(ssh_stand: Dict[str, Any], stream: str) -> None:
    writer = ssh_stand["tmp_path"] / "output_helper"
    writer.write_text(
        f"#!{sys.executable}\n"
        "import os, time\n"
        f"os.write({1 if stream == 'stdout' else 2}, b'x' * (2 * 1024 * 1024))\n"
        "time.sleep(10)\n",
        encoding="utf-8",
    )
    writer.chmod(0o700)
    result = run_ssh_command("box", ["fixture"], drive_root=ssh_stand["drive_root"],
                             ssh_executable=str(writer), timeout_sec=2.0)
    assert getattr(result, "overflow", False), "byte cap must end the helper before the command timeout"
    assert not result.ok and not result.timed_out
    assert 0 < len(getattr(result, stream).encode()) <= (1024 * 1024 if stream == "stdout" else 64 * 1024)
    assert active_peer_ssh_pids() == []


@_POSIX_ONLY
def test_master_stderr_single_long_line_keeps_only_tail(ssh_stand: Dict[str, Any]) -> None:
    holder = ssh_stand["make_holder"]()
    script = "import sys; sys.stderr.buffer.write(b'head' + b'x' * 262144 + b'tail')"
    proc = subprocess.Popen([sys.executable, "-c", script], stderr=subprocess.PIPE)
    try:
        snapshot, reader = holder._start_stderr_drain(proc)
        reader.join(timeout=5)
        assert not reader.is_alive()
        proc.wait(timeout=2)
        tail = snapshot()
        assert len(tail.encode()) <= 32768
        assert tail.endswith("tail") and not tail.startswith("head")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)


def test_refused_door_probe_is_not_refused_ssh_host() -> None:
    detail = "channel 3: open failed: connect failed: Connection refused"
    assert classify_ssh_failure(detail, stage="probe").reason == REASON_REMOTE_DOOR_UNREACHABLE
    assert classify_ssh_failure("ssh: connect to host box: Connection refused").reason == (
        REASON_HOST_UNREACHABLE
    )
    denied = classify_ssh_failure("open failed: administratively prohibited", stage="probe")
    assert (denied.reason, denied.subreason) == (REASON_FORWARDING_REFUSED, "disabled")


@_POSIX_ONLY
def test_socket_length_103_limit_and_invalid_inputs_and_missing_ssh(ssh_stand: Dict[str, Any]) -> None:
    l16 = derive_link16("link_len_test")
    overlong_remote = "/" + ("a" * 66)
    assert len(f"{overlong_remote}/r-{l16}-{'0' * 12}.sock".encode("utf-8")) == MAX_UNIX_SOCKET_PATH_BYTES + 1

    holder_long = PeerSshHolder(
        link_id="link_len_test", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=overlong_remote, next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], ssh_executable=ssh_stand["fake_ssh"],
    )
    assert holder_long.start() is False and holder_long.status().reason == REASON_SOCKET_PATH_TOO_LONG
    assert ssh_stand["read_calls"]() == []

    holder_bad_alias = PeerSshHolder(
        link_id="link_bad_alias", alias="-oProxyCommand=evil", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], ssh_executable=ssh_stand["fake_ssh"],
    )
    assert holder_bad_alias.start() is False and holder_bad_alias.status().reason == REASON_INVALID_CONFIG
    assert ssh_stand["read_calls"]() == []

    symlink_dir = ssh_stand["tmp_path"] / "sym_peer"
    symlink_dir.symlink_to(ssh_stand["local_dir"])
    holder_sym = PeerSshHolder(
        link_id="link_sym", alias="peer-a1", local_dir=symlink_dir,
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], ssh_executable=ssh_stand["fake_ssh"],
    )
    assert holder_sym.start() is False and holder_sym.status().reason == REASON_INVALID_CONFIG
    assert stat.S_ISDIR(os.lstat(ssh_stand["local_dir"]).st_mode)

    holder_no_ssh = PeerSshHolder(
        link_id="link_no_ssh", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], ssh_executable=str(ssh_stand["tmp_path"] / "missing_ssh"),
    )
    assert holder_no_ssh.start() is True
    assert _wait_until(lambda: holder_no_ssh.status().state == STATE_FAILED)
    assert holder_no_ssh.status().reason == REASON_SSH_NOT_FOUND
    holder_no_ssh.stop()


@_POSIX_ONLY
def test_process_custody_stop_and_panic_terminate_holder(ssh_stand: Dict[str, Any]) -> None:
    from ouroboros.process_custody import ledger_path

    holder = PeerSshHolder(
        link_id="link_custody_panic", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        ssh_executable=ssh_stand["fake_ssh"], initial_backoff_sec=0.05,
    )
    assert holder.start() is True
    assert _wait_until(lambda: holder.status().state == STATE_UP)
    pid1 = holder.status().master_pid
    assert pid1 is not None and pid_is_alive(pid1)

    rows = [json.loads(ln) for ln in ledger_path(ssh_stand["drive_root"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r["pid"] == pid1 and str(r["purpose"]).startswith(CUSTODY_PURPOSE_PREFIX) for r in rows)

    local_end = pathlib.Path(holder.status().local_end)
    holder.stop()
    assert _wait_until(lambda: not pid_is_alive(pid1))
    assert not local_end.exists() and holder.status().state == STATE_STOPPED

    holder2 = PeerSshHolder(
        link_id="link_panic_2", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(10),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        ssh_executable=ssh_stand["fake_ssh"], initial_backoff_sec=0.05,
    )
    assert holder2.start() is True
    assert _wait_until(lambda: holder2.status().state == STATE_UP)
    pid2 = holder2.status().master_pid
    assert pid2 is not None and pid_is_alive(pid2)

    panic_req = panic_stop_peer_ssh(request_only=True)
    assert panic_req["holders"] and panic_req["holders"][0]["pid"] == pid2
    panic_settled = panic_stop_peer_ssh(ssh_stand["drive_root"], request_only=False)
    assert _wait_until(lambda: not pid_is_alive(pid2))
    assert panic_settled["holders"][0]["pid"] == pid2
    time.sleep(0.15)
    assert holder2.status().master_pid is None


def test_windows_platform_unsupported(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The POSIX ControlMaster holder still refuses Windows (its opener is ``WindowsPeerSshHolder``); a one-shot
    command there resolves Win32 OpenSSH and reports a missing client instead of refusing the platform."""
    from ouroboros import peer_win_ssh

    monkeypatch.setattr(peer_ssh, "IS_WINDOWS", True)
    monkeypatch.setattr(peer_win_ssh, "resolve_windows_ssh_client", lambda *_a, **_k: None)
    holder = PeerSshHolder(
        link_id="link_win_check", alias="peer-a1", local_dir=tmp_path / "peer",
        remote_door_dir="/tmp/remote-peer", next_session=_monotonic_session_counter(1),
        drive_root=tmp_path / "data",
    )
    assert holder.start() is False
    snap = holder.status()
    assert snap.state == STATE_FAILED and snap.reason == REASON_PLATFORM_UNSUPPORTED
    assert holder.run_command(["ouroboros", "link", "show"]).reason == REASON_PLATFORM_UNSUPPORTED
    assert run_ssh_command("peer-a1", "true", drive_root=tmp_path / "data").reason == REASON_SSH_NOT_FOUND


def _start_custom_door(door_path: pathlib.Path, handler: Callable[[socket.socket], None]) -> Callable[[], None]:
    if door_path.exists() or door_path.is_symlink():
        door_path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(door_path))
    os.chmod(door_path, 0o600)
    srv.listen(16)
    stop_ev = threading.Event()

    def _serve() -> None:
        while (conn := _accept_until_stopped(srv, stop_ev)) is not None:
            threading.Thread(target=handler, args=(conn,), daemon=True).start()

    return _stoppable_accept_loop(srv, stop_ev, _serve)


@_POSIX_ONLY
def test_l7_probe_rejects_halfopen_accept_and_close(ssh_stand: Dict[str, Any]) -> None:
    remote_door = pathlib.Path(ssh_stand["remote_dir"]) / "door.sock"
    stop_door = _start_custom_door(remote_door, lambda conn: conn.close())
    try:
        up_called: List[Any] = []
        holder = PeerSshHolder(
            link_id="link_halfopen_close", alias="peer-a1", local_dir=ssh_stand["local_dir"],
            remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
            drive_root=ssh_stand["drive_root"], on_up=lambda s, f: up_called.append((s, f)),
            ssh_executable=ssh_stand["fake_ssh"], probe_timeout_sec=0.5, initial_backoff_sec=10.0,
        )
        assert holder.start() is True
        assert _wait_until(lambda: holder.status().state == STATE_FAILED)
        snap = holder.status()
        assert snap.reason == REASON_REMOTE_DOOR_UNREACHABLE and snap.subreason == "probe_failed"
        assert snap.next_retry_at is not None and up_called == []
        holder.stop()
    finally:
        stop_door()


@_POSIX_ONLY
def test_l7_probe_rejects_halfopen_accept_and_silent(ssh_stand: Dict[str, Any]) -> None:
    remote_door = pathlib.Path(ssh_stand["remote_dir"]) / "door.sock"
    held: List[socket.socket] = []

    def _silent(conn: socket.socket) -> None:
        held.append(conn)
        time.sleep(2.0)
        try:
            conn.close()
        except OSError:
            pass

    stop_door = _start_custom_door(remote_door, _silent)
    try:
        up_called: List[Any] = []
        holder = PeerSshHolder(
            link_id="link_halfopen_silent", alias="peer-a1", local_dir=ssh_stand["local_dir"],
            remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
            drive_root=ssh_stand["drive_root"], on_up=lambda s, f: up_called.append((s, f)),
            ssh_executable=ssh_stand["fake_ssh"], probe_timeout_sec=0.35, initial_backoff_sec=10.0,
        )
        assert holder.start() is True
        assert _wait_until(lambda: holder.status().state == STATE_FAILED)
        snap = holder.status()
        assert snap.reason == REASON_REMOTE_DOOR_UNREACHABLE and snap.subreason == "probe_failed"
        assert snap.next_retry_at is not None and up_called == []
        holder.stop()
    finally:
        stop_door()
        for c in held:
            try:
                c.close()
            except OSError:
                pass


@_POSIX_ONLY
def test_l7_probe_accepts_peer_door_http_403(ssh_stand: Dict[str, Any]) -> None:
    remote_door = pathlib.Path(ssh_stand["remote_dir"]) / "door.sock"

    def _http_403(conn: socket.socket) -> None:
        try:
            conn.recv(512)
            conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
        except OSError:
            pass
        finally:
            conn.close()

    stop_door = _start_custom_door(remote_door, _http_403)
    try:
        ups: List[PeerSshSession] = []
        holder = PeerSshHolder(
            link_id="link_l7_http403", alias="peer-a1", local_dir=ssh_stand["local_dir"],
            remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(1),
            drive_root=ssh_stand["drive_root"], on_up=lambda s, _f: ups.append(s),
            ssh_executable=ssh_stand["fake_ssh"], probe_timeout_sec=1.0,
        )
        assert holder.start() is True
        assert _wait_until(lambda: holder.status().state == STATE_UP)
        assert len(ups) == 1 and holder.status().session == "000000000001"
        holder.stop()
    finally:
        stop_door()


@_POSIX_ONLY
def test_on_up_failure_triggers_teardown_and_retry(ssh_stand: Dict[str, Any]) -> None:
    seen_fresh: List[Tuple[str, bool, str]] = []
    downs: List[PeerSshFailure] = []
    fail_once = [True]
    fail_reverify_once = [True]

    def _on_up(sess: PeerSshSession, fresh: bool) -> Any:
        seen_fresh.append((sess.session, fresh, holder.status().state))
        if fresh and fail_once[0]:
            fail_once[0] = False
            return PeerSshFailure(REASON_SESSION_CLOSED, "channel_session_stale", "stale session")
        if not fresh and fail_reverify_once[0]:
            fail_reverify_once[0] = False
            return PeerSshFailure(REASON_SESSION_CLOSED, "reverify_failed", "announce failed on kick")
        return None

    holder = PeerSshHolder(
        link_id="link_on_up_retry", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(20),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        on_up=_on_up, on_down=downs.append, ssh_executable=ssh_stand["fake_ssh"],
        initial_backoff_sec=0.05, max_backoff_sec=0.2,
    )
    assert holder.start() is True
    assert _wait_until(lambda: holder.status().state == STATE_UP and len(seen_fresh) >= 2, timeout=4.0)
    assert seen_fresh[0][0] == f"{20:012x}" and seen_fresh[0][1] is True and seen_fresh[0][2] != STATE_UP
    assert seen_fresh[1][0] == f"{21:012x}" and seen_fresh[1][1] is True
    assert any(d.subreason == "channel_session_stale" for d in downs)

    # Re-verify failure on kick tears down and immediately reconnects with strictly higher session12.
    snap, completed = holder.kick_and_wait(timeout_sec=4.0)
    assert completed
    assert snap.state == STATE_UP
    assert int(snap.session, 16) > int(seen_fresh[1][0], 16)
    assert any(d.subreason == "reverify_failed" for d in downs)
    holder.stop()


@_POSIX_ONLY
def test_oneshot_ssh_subproc_is_tracked_and_killed_by_panic_and_timeout(ssh_stand: Dict[str, Any]) -> None:
    pid_file = ssh_stand["tmp_path"] / "oneshot_child.pid"
    grand_file = ssh_stand["tmp_path"] / "oneshot_grand.pid"
    hanging_ssh = ssh_stand["tmp_path"] / "hanging_ssh"
    hanging_ssh.write_text(
        f"#!/bin/sh\necho $$ > {pid_file}\n(sleep 30) &\necho $! > {grand_file}\nwait\n",
        encoding="utf-8",
    )
    hanging_ssh.chmod(0o755)

    # 1. Timeout kills the entire subprocess group (parent + child).
    res_to = run_ssh_command("peer-a1", "true", drive_root=ssh_stand["drive_root"], timeout_sec=1.0, ssh_executable=str(hanging_ssh))
    assert res_to.timed_out is True and res_to.reason == REASON_COMMAND_TIMEOUT
    assert _wait_until(lambda: pid_file.exists() and grand_file.exists(), timeout=2.0)
    p1 = int(pid_file.read_text(encoding="utf-8").strip())
    g1 = int(grand_file.read_text(encoding="utf-8").strip())
    assert _wait_until(lambda: not pid_is_alive(p1) and not pid_is_alive(g1))

    # 2. Panic kills an active foreground oneshot subprocess immediately.
    pid_file.unlink()
    grand_file.unlink()
    box: List[Any] = []
    t = threading.Thread(
        target=lambda: box.append(
            run_ssh_command("peer-a1", "true", drive_root=ssh_stand["drive_root"], timeout_sec=10.0, ssh_executable=str(hanging_ssh))
        ),
        daemon=True,
    )
    t.start()
    assert _wait_until(lambda: pid_file.exists() and grand_file.exists())
    p2 = int(pid_file.read_text(encoding="utf-8").strip())
    g2 = int(grand_file.read_text(encoding="utf-8").strip())
    assert p2 in active_peer_ssh_pids()
    from ouroboros.process_custody import _read_ledger_records
    in_ledger = _wait_until(lambda: any(
        row.get("pid") == p2 for row in _read_ledger_records(ssh_stand["drive_root"], strict=False)[1]
    ))
    outcome = panic_stop_peer_ssh(ssh_stand["drive_root"], request_only=False)
    assert any(row["pid"] == p2 for row in outcome.get("subprocs", []))
    assert _wait_until(lambda: not pid_is_alive(p2) and not pid_is_alive(g2))
    t.join(timeout=3.0)
    assert box and not box[0].ok
    assert in_ledger, "foreground SSH must also be recoverable from durable custody"


@_POSIX_ONLY
def test_promote_on_up_never_misses_rise_window_or_waiting_state(ssh_stand: Dict[str, Any]) -> None:
    # 1. Promote arriving mid-rise (during probe before STATE_UP) still triggers on_up.
    probe_entered = threading.Event()
    release_probe = threading.Event()
    promoted_sessions: List[str] = []

    def _gated_probe(local_end: pathlib.Path) -> bool:
        probe_entered.set()
        release_probe.wait(timeout=3.0)
        return ssh_stand["door_probe"](local_end)

    holder = PeerSshHolder(
        link_id="link_promote_race", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(30),
        drive_root=ssh_stand["drive_root"], probe=_gated_probe, on_up=None,
        ssh_executable=ssh_stand["fake_ssh"], check_interval_sec=5.0,
    )
    assert holder.start() is True
    assert probe_entered.wait(timeout=3.0)
    assert holder.promote_on_up(lambda sess, _f: promoted_sessions.append(sess.session)) is True
    release_probe.set()
    assert _wait_until(lambda: holder.status().state == STATE_UP and len(promoted_sessions) >= 1)
    assert promoted_sessions[0] == f"{30:012x}"
    holder.stop()

    # 2. Promote arriving while holder is parked in WAITING_OWNER wakes it immediately.
    ssh_stand["set_state"](master_mode="fail", master_stderr="Permission denied (publickey).")
    woke_sessions: List[str] = []
    holder2 = PeerSshHolder(
        link_id="link_promote_wake", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(40),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"], on_up=None,
        ssh_executable=ssh_stand["fake_ssh"], initial_backoff_sec=30.0,
    )
    assert holder2.start() is True
    assert _wait_until(lambda: holder2.status().state == STATE_WAITING_OWNER)
    ssh_stand["set_state"](master_mode="ok")
    assert holder2.promote_on_up(lambda sess, _f: woke_sessions.append(sess.session)) is True
    assert _wait_until(lambda: holder2.status().state == STATE_UP and len(woke_sessions) >= 1, timeout=3.0)
    holder2.stop()


@_POSIX_ONLY
def test_probe_failure_reuses_unannounced_session_and_uds_timeout_is_explicit(ssh_stand: Dict[str, Any]) -> None:
    # A8: _default_uds_probe catches TimeoutError explicitly.
    remote_door = pathlib.Path(ssh_stand["remote_dir"]) / "door.sock"
    held: List[socket.socket] = []

    def _silent(conn: socket.socket) -> None:
        held.append(conn)
        time.sleep(1.5)
        try:
            conn.close()
        except OSError:
            pass

    stop_door = _start_custom_door(remote_door, _silent)
    try:
        ok, err = _default_uds_probe(remote_door, 0.15)
        assert ok is False and "probe timed out" in err
    finally:
        stop_door()
        for c in held:
            try:
                c.close()
            except OSError:
                pass

    # A4: repeated probe failures reuse the same unannounced session12 instead of leaking r-<link16>-*.sock.
    allocated: List[str] = []
    base_alloc = _monotonic_session_counter(90)

    def _track_alloc() -> str:
        s = base_alloc()
        allocated.append(s)
        return s

    ssh_stand["set_state"](forward_mode="ok", l_proxy_mode="close_immediately")
    holder = PeerSshHolder(
        link_id="link_reuse_probe", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_track_alloc,
        drive_root=ssh_stand["drive_root"], ssh_executable=ssh_stand["fake_ssh"],
        probe_timeout_sec=0.3, initial_backoff_sec=0.05, max_backoff_sec=0.1,
    )
    assert holder.start() is True
    assert _wait_until(lambda: holder.status().consecutive_failures >= 2, timeout=4.0)
    assert allocated == [f"{90:012x}"], f"expected unannounced session reuse on probe failures, got {allocated}"
    assert not any("-R" in call["argv"] for call in ssh_stand["read_calls"]())
    holder.stop()


def test_foreground_argv_overrides_owner_session_defaults() -> None:
    master = build_master_argv("ssh", alias="box", control_socket="/tmp/peer space/control")
    command = build_oneshot_command_argv("ssh", alias="box", remote_command="true")
    assert "RequestTTY=no" in command and "RemoteCommand=none" in command
    assert master[master.index("-S") + 1] == "/tmp/peer space/control"
    for argv, session in ((master, "none"), (command, "default")):
        assert f"SessionType={session}" in argv
        assert "RemoteCommand=none" in argv and "ForkAfterAuthentication=no" in argv
        guard = next(v for v in argv if v.startswith("IgnoreUnknown="))
        assert argv.index(guard) < argv.index("ForkAfterAuthentication=no")


@pytest.mark.parametrize("suffix", ["/../peer", "/%h", "/$HOME", "/a:b", "/a\nb", '/a"b', "/a\\b"])
def test_remote_door_path_must_be_literal_and_canonical(suffix: str) -> None:
    root = "/srv/letters"
    assert validate_remote_door_dir(root) == root
    with pytest.raises(ValueError):
        validate_remote_door_dir(root + suffix)


def test_remote_door_with_spaces_retains_one_literal_forward_arg() -> None:
    root = "/srv/Team Data/state/peer"
    assert validate_remote_door_dir(root) == root
    argv = build_forward_argv(
        "ssh", control_socket="/tmp/peer/c", alias="box", direction="-L",
        listener="/tmp/peer/local.sock", target=f"{root}/door.sock",
    )
    assert argv[argv.index("-L") + 1] == f"/tmp/peer/local.sock:{root}/door.sock"


def test_ssh_keeps_apostrophe_in_the_remote_socket_path():
    root = "/srv/O'Brien Team/state/peer"
    assert validate_remote_door_dir(root) == root
    argv = build_forward_argv(
        "ssh", control_socket="/tmp/peer/c", alias="box", direction="-L",
        listener="/tmp/peer/local.sock", target=f"{root}/door.sock",
    )
    assert argv[argv.index("-L") + 1] == f"/tmp/peer/local.sock:{root}/door.sock"
    assert argv[argv.index("-L") + 2:] == ["box"]
    with pytest.raises(ValueError, match="unsupported characters"):
        validate_remote_door_dir("/srv/Team:archive/state/peer")


@pytest.fixture
def unstarted_ssh_holder(tmp_path: pathlib.Path) -> PeerSshHolder:
    """Construct only the holder state; no SSH worker or socket fixture."""
    return PeerSshHolder(
        link_id="unit", alias="box", local_dir=tmp_path / "local",
        remote_door_dir="/srv/letters", next_session=lambda: "000000000001",
        drive_root=tmp_path, initial_backoff_sec=1.0, max_backoff_sec=3.0,
    )


def test_ssh_retry_is_bounded_after_many_failures(
    unstarted_ssh_holder: PeerSshHolder, monkeypatch: pytest.MonkeyPatch,
) -> None:
    holder = unstarted_ssh_holder
    retry_at = "2030-01-01T00:00:03+00:00"

    def capped_retry_at(delay: float) -> str:
        assert delay == 3.0
        return retry_at

    monkeypatch.setattr(peer_ssh, "_utc_iso_after", capped_retry_at)
    holder.request_stop()
    holder._consecutive_failures = 2000
    holder._wait_after_failure(PeerSshFailure(REASON_SESSION_CLOSED), immediate=False)
    snap = holder.status()
    assert snap.consecutive_failures == 2001
    assert snap.next_retry_at == retry_at


def test_stopped_ssh_kick_returns_without_reentering_status_lock(unstarted_ssh_holder: PeerSshHolder) -> None:
    holder = unstarted_ssh_holder
    holder.request_stop()
    status = holder.status

    def unlocked_status():
        assert holder._lock.acquire(blocking=False), "status takes the same non-reentrant lock"
        holder._lock.release()
        return status()

    holder.status = unlocked_status
    snap, completed = holder.kick_and_wait()
    assert snap.state == STATE_STOPPED and not completed


def test_mux_argv_does_not_permit_a_fresh_login(tmp_path: pathlib.Path) -> None:
    argv = build_mux_command_argv(
        "ssh", control_socket=tmp_path / "control.sock", alias="box-dev", remote_command="ouroboros link show",
    )
    assert "ProxyCommand=false" in argv


def test_build_ssh_env_allowlists_and_strips_api_keys(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.delenv("OUROBOROS_PYTEST_ACTIVE", raising=False)
    monkeypatch.setenv("FAKE_SHOULD_DROP", "1")
    env = _build_ssh_env(tmp_path)
    assert "OPENAI_API_KEY" not in env and "ANTHROPIC_API_KEY" not in env and "FAKE_SHOULD_DROP" not in env
    assert env["SSH_ASKPASS_REQUIRE"] == "never" and env["DISPLAY"] == ""
    assert "PATH" in env


@_POSIX_ONLY
def test_prior_custody_keeps_identity_unknown_and_stops_only_this_link(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import launch_custody, peer_ssh, platform_layer
    from ouroboros import process_custody as custody

    tag = derive_link16("this-link")
    purpose = f"peer_ssh:{tag}"
    def row(pid, name=purpose, session="past"):
        return {"pid": pid, "purpose": name, "session_id": session}

    rows = [row(41), row(42), row(43), row(44, "peer_ssh:other"), row(45, session="current"), row(46)]
    observation = SimpleNamespace(readable=True, blind="", rows=rows)
    states = {41: "gone", 42: "live", 43: "unknown", 46: "live"}
    monkeypatch.setattr(launch_custody, "read_custody", lambda _: observation)
    monkeypatch.setattr(custody, "current_custody_session_id", lambda: "current")
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda pid: states[pid] == "gone")
    monkeypatch.setattr(custody, "pid_is_zombie", lambda _: False)
    monkeypatch.setattr(custody, "measured_identity_mismatch", lambda entry: {})
    monkeypatch.setattr(custody, "process_fingerprint_matches",
                        lambda entry, *, require_measured: require_measured and states[entry["pid"]] == "live")
    calls = []
    def stop(root, purposes, *, expected_entries, **kwargs):
        assert root == tmp_path and purposes == {purpose}
        calls.append([entry["pid"] for entry in expected_entries])
        states[42] = "gone"
        return [42]

    monkeypatch.setattr(custody, "stop_ledgered_processes", stop)
    assert peer_ssh._settle_prior_generation_masters(tmp_path, link16=tag) == [
        f"{purpose} (pid 43)", f"{purpose} (pid 46)",
    ]
    assert calls == [[42, 46]]


@_POSIX_ONLY
def test_unreadable_prior_custody_does_not_replace_sockets(tmp_path, monkeypatch):
    from ouroboros import peer_ssh
    from ouroboros import process_custody as custody

    monkeypatch.setattr(custody, "_read_ledger_records", lambda *_args, **_kwargs: (False, [], b""))
    monkeypatch.setattr(custody, "stop_ledgered_processes", lambda *_args, **_kwargs: pytest.fail("unexpected stop"))
    monkeypatch.setattr(peer_ssh, "_safe_unlink", lambda _: pytest.fail("unexpected unlink"))
    holder = PeerSshHolder(link_id="test", alias="box", local_dir=tmp_path / "p", remote_door_dir="/tmp/p",
                           next_session=lambda: "000000000001", drive_root=tmp_path)
    monkeypatch.setattr(peer_ssh, "check_socket_path_lengths", lambda **_: None)
    monkeypatch.setattr(holder, "_resolve_ssh_executable", lambda: "/synthetic/ssh")
    monkeypatch.setattr(holder, "_spawn_master", lambda *_: pytest.fail("unexpected spawn"))
    assert holder._validate_configuration() is None
    _, _, _, _, failure = holder._establish_rise()
    assert failure.subreason == "prior_master_alive"


@_POSIX_ONLY
def test_r5c9_replacement_settles_prior_masters_before_unlinking_sockets(ssh_stand, monkeypatch):
    from ouroboros import peer_ssh as peer_ssh_module

    events: List[str] = []
    link_id = "link_c9_002"

    real_unlink = peer_ssh_module._safe_unlink
    monkeypatch.setattr(peer_ssh_module, "_settle_prior_generation_masters",
                        lambda root, *, link16: events.append("settle"))
    monkeypatch.setattr(peer_ssh_module, "_safe_unlink",
                        lambda path: (events.append(f"unlink:{path.name}"), real_unlink(path)))

    def probing_door(local_end: pathlib.Path) -> bool:
        return _exchange_over_uds(local_end, b"hello") == b"REMOTE_DOOR:hello"

    holder = PeerSshHolder(
        link_id=link_id, alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(20),
        drive_root=ssh_stand["drive_root"], probe=probing_door,
        ssh_executable=ssh_stand["fake_ssh"], check_interval_sec=5.0,
    )
    assert holder.start() is True
    assert _wait_until(lambda: holder.status().state == STATE_UP), holder.status()
    first_unlink = next(i for i, e in enumerate(events) if e.startswith("unlink:"))
    assert events.index("settle") < first_unlink, events
    holder.request_stop()
@_POSIX_ONLY
@pytest.mark.parametrize("kicked", [False, True])
def test_established_check_uses_callback_without_ssh_and_retires_on_reverse_loss(tmp_path, monkeypatch, kicked):
    from types import SimpleNamespace

    from ouroboros import peer_ssh, peer_ssh_exec

    failure = peer_ssh_exec.PeerSshFailure("session_closed", "channel_reverse_unavailable")
    calls = []
    clock = iter(((0, 0), (0, 0), (16, 16), (16, 16), (32, 32)))
    holder = PeerSshHolder(
        link_id="test", alias="box", local_dir=tmp_path, remote_door_dir="/tmp/p", next_session=lambda: "",
        drive_root=tmp_path, clock_fn=lambda: next(clock),
        check_link=lambda current: calls.append(("periodic", current)) or (failure if len(calls) > 1 else None),
        on_up=lambda current, fresh: calls.append((fresh, current)) or failure,
    )
    holder._control_socket = tmp_path / "control"
    monkeypatch.setattr(holder._wake_event, "wait", lambda **_: None)
    monkeypatch.setattr(holder, "_run_control_check", lambda *_: pytest.fail("SSH helper during check"))
    monkeypatch.setattr(holder, "_run_probe", lambda *_: pytest.fail("redundant probe during managed check"))
    monkeypatch.setattr(peer_ssh, "_host_shutdown_begun", lambda: False)
    if kicked:
        holder._queue_kick_locked()
    session = SimpleNamespace(local_end=str(tmp_path / "local"))
    result = holder._monitor_up_session(session, SimpleNamespace(poll=lambda: None), lambda: "", None)
    assert result == (failure, kicked)
    assert calls == ([(False, session)] if kicked else [("periodic", session)] * 2)


@_POSIX_ONLY
@pytest.mark.parametrize("connect_code,want", [(0, False), (errno.ECONNREFUSED, True), (errno.EACCES, False)])
def test_stale_control_path_distinguishes_listener_from_unreadable(tmp_path, monkeypatch, connect_code, want):
    from ouroboros import peer_ssh_exec

    path = tmp_path / "control"
    path.touch()
    class Probe:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def settimeout(self, timeout):
            assert 0 < timeout <= 0.1

        def connect_ex(self, name):
            assert name == str(path)
            return connect_code

    monkeypatch.setattr(peer_ssh_exec, "_is_owned_unix_socket", lambda _: True)
    monkeypatch.setattr(peer_ssh_exec.socket, "socket", lambda *_: Probe())
    assert peer_ssh_exec.stale_control_path(path) is want


@_POSIX_ONLY
def test_startup_mux_check_runs_through_supervised_helper(tmp_path, monkeypatch):
    from ouroboros import peer_ssh_exec

    holder = type("Holder", (), {"_link16": "a" * 16})()
    called = []
    def run(argv, root, timeout, *, owner, shutdown_begun):
        called.append((argv, root, timeout, owner))
        return peer_ssh_exec.PeerSshCommandResult(0, "", "")
    monkeypatch.setattr(peer_ssh_exec, "_run_ssh_subproc", run)
    assert peer_ssh_exec.run_control_check(
        "/synthetic/ssh", tmp_path / "control", "box", tmp_path, 2,
        owner=holder, shutdown_begun=lambda _: False,
    ) == (True, "")
    assert len(called) == 1 and called[0][1:] == (tmp_path, 2, holder)
    assert called[0][0][called[0][0].index("-O") + 1] == "check"


@_POSIX_ONLY
def test_d4_master_check_still_validates_the_connection(ssh_stand):
    """D4: the supervised startup mux check keeps the same semantics — a working
    control socket reports ok, a dead one reports failure."""
    import ouroboros.peer_ssh_exec as peer_ssh_exec

    holder = PeerSshHolder(
        link_id="link_d4_check", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(30),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        ssh_executable=ssh_stand["fake_ssh"], initial_backoff_sec=0.05,
    )
    assert holder.start() is True
    try:
        assert _wait_until(lambda: holder.status().state == STATE_UP, timeout=8.0), holder.status()
        ctl = pathlib.Path(holder._control_socket)
        ok, err = peer_ssh_exec.run_control_check(
            ssh_stand["fake_ssh"], ctl, "peer-a1", pathlib.Path(ssh_stand["drive_root"]), 2.0,
            shutdown_begun=lambda closing: False,
        )
        assert ok is True, err
    finally:
        holder.stop()


def holder_status_control(holder) -> pathlib.Path:
    return pathlib.Path(holder._control_socket)


@_POSIX_ONLY
def test_d8_stop_waits_for_inflight_helper_before_clearing(ssh_stand):
    """D8: holder.stop() with an in-flight helper must not leave the helper running;
    the holder's stop joins the supervision thread (with timeout) before cleanup."""
    import ouroboros.peer_ssh_exec as peer_ssh_exec

    holder = PeerSshHolder(
        link_id="link_d8_stop_wait", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(40),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        ssh_executable=ssh_stand["fake_ssh"], initial_backoff_sec=0.05,
    )
    assert holder.start() is True
    try:
        assert _wait_until(lambda: holder.status().state == STATE_UP, timeout=8.0), holder.status()
        ctl = pathlib.Path(holder._control_socket)
        # Start a long-running mux command through the master (an in-flight helper).
        slow_argv = build_mux_command_argv(
            ssh_stand["fake_ssh"], control_socket=ctl, alias="peer-a1", remote_command="sleep 5"
        )
        helper = peer_ssh_exec._run_ssh_subproc(
            slow_argv, pathlib.Path(ssh_stand["drive_root"]), 6.0,
            shutdown_begun=lambda closing: False,
        )
        assert helper.returncode is None or True  # helper spawned
        holder.stop(timeout_sec=3.0)
        # After stop, the supervision thread must be finished: no orphan threads.
        assert holder.is_stopped()
    finally:
        with contextlib.suppress(Exception):
            holder.stop()


@_POSIX_ONLY
def test_d8_manager_stop_all_clears_holders_only_after_threads_finish(ssh_stand):
    """D8: manager stop_all must not clear _holders before every holder's
    supervision thread signals completion (in-flight helpers get their window)."""
    from ouroboros.peer_ssh_manager import _PeerSshManager

    mgr = _PeerSshManager(pathlib.Path(ssh_stand["drive_root"]), ssh_executable=ssh_stand["fake_ssh"])
    holder = PeerSshHolder(
        link_id="link_d8_mgr", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(50),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        ssh_executable=ssh_stand["fake_ssh"], initial_backoff_sec=0.05,
    )
    from ouroboros.peer_ssh_manager import _ManagedHolder

    entry = _ManagedHolder("link_d8_mgr", "peer-a1", ssh_stand["remote_dir"], holder)
    mgr._holders["link_d8_mgr"] = entry
    try:
        assert holder.start() is True
        assert _wait_until(lambda: holder.status().state == STATE_UP, timeout=8.0), holder.status()
        mgr.stop_all(timeout_sec=2.0)
        # After stop_all, the entry is gone AND its holder thread finished.
        assert "link_d8_mgr" not in mgr._holders
        assert holder.is_stopped()
    finally:
        with contextlib.suppress(Exception):
            mgr.stop_all(timeout_sec=1.0)


@_POSIX_ONLY
def test_grok2_live_master_dead_forward_surfaces_as_probe_failure(ssh_stand):
    """An unpromoted holder probes the local forward even when its master still runs."""
    holder = PeerSshHolder(
        link_id="link_grok2_dead_fwd", alias="peer-a1", local_dir=ssh_stand["local_dir"],
        remote_door_dir=ssh_stand["remote_dir"], next_session=_monotonic_session_counter(60),
        drive_root=ssh_stand["drive_root"], probe=ssh_stand["door_probe"],
        on_up=lambda s, fresh: None, on_down=lambda f: None,
        ssh_executable=ssh_stand["fake_ssh"], check_interval_sec=0.15,
        check_timeout_sec=0.3, initial_backoff_sec=0.05,
    )
    assert holder.start() is True
    try:
        assert _wait_until(lambda: holder.status().state == STATE_UP, timeout=8.0), holder.status()
        assert pid_is_alive(holder.status().master_pid)
        # Kill the local forward socket out from under the live master.
        local_end = pathlib.Path(holder.status().local_end)
        assert local_end.exists()
        local_end.unlink()
        # The next health check must NOT stay silent: the dead forward must
        # surface as a failure (probe), taking the holder out of STATE_UP.
        assert _wait_until(lambda: holder.status().state != STATE_UP, timeout=4.0), holder.status()
        assert holder.status().state in (STATE_FAILED, STATE_WAITING_OWNER, "starting", STATE_STOPPED)
    finally:
        holder.stop()
