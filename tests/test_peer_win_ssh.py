"""Windows opener SSH (``peer_win_ssh``): argv, environment, Job containment, stop, audits and rise rules.

Win32 calls are replaced by a recording layer so these rules run everywhere; the real ssh.exe against a
Linux peer is the qualification harness's job (research/90-windows-peer/qual).
"""

from __future__ import annotations

import os
import pathlib
import shutil
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from ouroboros import peer_ssh, peer_ssh_exec, peer_win_ssh
from ouroboros.peer_ssh_argv import build_master_argv, build_ssh_config_dump_argv, build_windows_tunnel_argv
from ouroboros.peer_ssh_exec import (
    REASON_AUTH_REQUIRED,
    REASON_COMMAND_TIMEOUT,
    REASON_FORWARDING_REFUSED,
    REASON_REMOTE_DOOR_UNREACHABLE,
    REASON_REMOTE_IS_WINDOWS,
    REASON_SESSION_CLOSED,
    REASON_SESSION_HUNG,
    REASON_SESSION_NOT_UP,
    REASON_SSH_CONFIG_FORWARDS,
    REASON_SSH_CONTAINMENT_FAILED,
    STATE_FAILED,
    PeerSshCommandResult,
    PeerSshFailure,
)

DOOR = "/home/u/.local/share/Ouroboros/state/peer"
BANNER = "OpenSSH_for_Windows_9.5p2, LibreSSL 3.8.2\n"
_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="live Win32 OpenSSH, Job and TCP table")


def _argv(**kw: Any) -> list[str]:
    args = {"alias": "train31", "local_port": 50111, "remote_door_sock": f"{DOOR}/door.sock",
            "remote_return_sock": f"{DOOR}/r-0123456789abcdef-0000000000a1.sock", "local_door_port": 50222, **kw}
    return build_windows_tunnel_argv(r"C:\Windows\System32\OpenSSH\ssh.exe", **args)


def _opts(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, tok in enumerate(argv) if tok == "-o"]


def test_tunnel_argv_carries_exactly_the_two_forwards() -> None:
    argv = _argv()
    assert argv[:4] == [r"C:\Windows\System32\OpenSSH\ssh.exe", "-N", "-T", "-v"] and argv[-1] == "train31"
    opts = _opts(argv)
    for required in ("ClearAllForwardings=no", "ExitOnForwardFailure=no", "ControlMaster=no", "ControlPath=none",
                     "ForwardAgent=no", "ForwardX11=no", "Tunnel=no", "PermitLocalCommand=no", "BatchMode=yes",
                     "StrictHostKeyChecking=yes", "SessionType=none", "RemoteCommand=none",
                     "ServerAliveInterval=15", "ServerAliveCountMax=3"):  # ServerAlive also ends a slept link
        assert required in opts
    assert not any(o.startswith(("StreamLocalBindUnlink", "LogLevel")) for o in opts)
    assert argv[argv.index("-L") + 1] == f"127.0.0.1:50111:{DOOR}/door.sock"
    assert argv[argv.index("-R") + 1] == f"{DOOR}/r-0123456789abcdef-0000000000a1.sock:127.0.0.1:50222"
    assert argv.count("-L") == argv.count("-R") == 1


def test_tunnel_argv_allows_spaces_and_refuses_colons_and_shared_ports() -> None:
    assert "127.0.0.1:50111:/tmp/ob gate/door.sock" in _argv(remote_door_sock="/tmp/ob gate/door.sock")
    with pytest.raises(ValueError):
        _argv(remote_door_sock="/tmp/a:b/door.sock")
    with pytest.raises(ValueError):
        _argv(remote_return_sock="relative/r.sock")
    with pytest.raises(ValueError):
        _argv(local_door_port=50111)
    with pytest.raises(ValueError):
        _argv(alias="-oProxyCommand=calc")


def test_config_dump_uses_the_tunnel_options() -> None:
    """C3: ``ssh -G`` must see the forwards the tunnel would open, so it runs with the tunnel's own options."""
    for agent in (True, False):
        dump = build_ssh_config_dump_argv("ssh.exe", alias="train31", allow_identity_agent=agent)
        assert dump[:2] == ["ssh.exe", "-G"] and dump[-1] == "train31" and not {"-L", "-R", "-v"} & set(dump)
        assert _opts(dump) == _opts(_argv(allow_identity_agent=agent)) and "ClearAllForwardings=no" in _opts(dump)


def test_real_config_dump_lists_a_forward_the_owner_cleared(tmp_path: pathlib.Path) -> None:
    """C3 against real OpenSSH: a configured ``ClearAllForwardings yes`` hid a ``LocalForward`` from the old
    ``-G`` argv, while the tunnel's ``ClearAllForwardings=no`` would still open it."""
    ssh = shutil.which("ssh")
    if ssh is None:
        pytest.skip("no OpenSSH client")
    cfg = tmp_path / "config"
    cfg.write_text("Host peerhost\n  HostName 127.0.0.1\n  ClearAllForwardings yes\n"
                   "  LocalForward 127.0.0.1:18765 127.0.0.1:8765\n", encoding="utf-8")

    def forwards(argv: list[str]) -> list[str]:
        argv[1:1] = ["-F", str(cfg)]  # only this config: neither the owner's nor the system-wide one
        done = subprocess.run(argv, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
        assert done.returncode == 0, done.stderr
        return peer_win_ssh.parse_config_forwards(done.stdout)

    assert forwards([ssh, "-G", "-o", "BatchMode=yes", "peerhost"]) == []  # the old dump: nothing to refuse
    found = forwards(build_ssh_config_dump_argv(ssh, alias="peerhost"))
    assert len(found) == 1 and found[0].startswith("localforward") and "18765" in found[0]


def test_f2_the_tunnel_and_its_config_dump_switch_off_an_owner_log_verbose() -> None:
    """F2: a command-line ``LogVerbose=none`` wins over the owner's file (readconf.c: the first value obtained;
    ssh.c adds no pattern for ``none``). A client older than 8.5 does not know the option: it is in the
    ``IgnoreUnknown`` guard, which must come first. POSIX commands keep their own options."""
    for argv in (_argv(), build_ssh_config_dump_argv("ssh.exe", alias="train31")):
        opts = _opts(argv)
        guard = next(o for o in opts if o.startswith("IgnoreUnknown="))
        assert "LogVerbose" in guard.removeprefix("IgnoreUnknown=").split(",")
        assert opts.index(guard) < opts.index("LogVerbose=none")
    posix = build_master_argv("ssh", alias="box", control_socket="/tmp/peer/control")
    assert not any("LogVerbose" in token for token in posix)


def test_real_config_dump_shows_an_owner_log_verbose_switched_off(tmp_path: pathlib.Path) -> None:
    """F2 against real OpenSSH: the owner's ``LogVerbose *`` would tag every line; the tunnel's options win."""
    ssh = shutil.which("ssh")
    if ssh is None:
        pytest.skip("no OpenSSH client")
    cfg = tmp_path / "config"
    cfg.write_text("Host peerhost\n  HostName 127.0.0.1\n  LogVerbose *\n", encoding="utf-8")

    def log_verbose(argv: list[str]) -> list[str]:
        argv[1:1] = ["-F", str(cfg)]  # only this config: neither the owner's nor the system-wide one
        done = subprocess.run(argv, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
        assert done.returncode == 0, done.stderr
        return [line for line in done.stdout.splitlines() if line.startswith("logverbose ")]

    if not log_verbose([ssh, "-G", "-o", "BatchMode=yes", "peerhost"]):
        pytest.skip("this OpenSSH predates LogVerbose (8.5)")
    assert log_verbose([ssh, "-G", "-o", "BatchMode=yes", "peerhost"]) == ["logverbose *"]
    assert log_verbose(build_ssh_config_dump_argv(ssh, alias="peerhost")) == ["logverbose none"]


def test_config_forward_dump_is_parsed() -> None:
    dump = "hostname 10.0.0.5\nlocalforward [127.0.0.1]:8080 [localhost]:80\nDynamicForward 1080\nuser u\n"
    assert peer_win_ssh.parse_config_forwards(dump) == ["localforward [127.0.0.1]:8080 [localhost]:80",
                                                         "DynamicForward 1080"]
    assert peer_win_ssh.parse_config_forwards("hostname h\nclearallforwardings no\n") == []


_RETURN = "/d/r-1-2.sock"
# Byte-exact ssh -v output of our two forwards: the same format strings in OpenSSH V_9_5_P1, Win32-OpenSSH
# v9.5.0.0 (the 9.5p2 that Windows ships) and V_10_2_P1, each line ended by CRLF (log.c).
_SETUP = ("debug1: Local connections to 127.0.0.1:50111 forwarded to remote address /d/door.sock:-2\r\n"
          "debug1: Remote connections from /d/r-1-2.sock:-2 forwarded to local address 127.0.0.1:50222\r\n"
          "debug1: Local forwarding listening on 127.0.0.1 port 50111.\r\n")
_SUCCESS = "debug1: remote forward success for: listen /d/r-1-2.sock:-2, connect 127.0.0.1:50222\r\n"


def _ours() -> dict[str, str]:
    return peer_win_ssh.windows_forward_lines(local_port=50111, remote_door_sock="/d/door.sock",
                                              remote_return_sock=_RETURN, door_port=50222)


@pytest.mark.parametrize("stray", [
    "debug1: Local connections to LOCALHOST:1080 forwarded to remote address socks:0",  # DynamicForward
    "debug1: Local connections to 127.0.0.1:50111 forwarded to remote address 10.0.0.9:22",
    "debug1: Local forwarding listening on path /tmp/x.sock.",
    "debug1: Local forwarding listening on 127.0.0.1 port 18765.",
    "debug1: Remote connections from LOCALHOST:8022 forwarded to local address 127.0.0.1:22",
    "Allocated port 40123 for remote forward to 127.0.0.1:22",
    "debug1: remote forward success for: listen 8022, connect 127.0.0.1:8765",
    "debug1: remote forward success for: listen /d/r-1-2.sock:-2, connect 127.0.0.1:9999",
    "Warning: remote port forwarding failed for listen port 8022",
])
def test_verbose_audit_refuses_every_forward_but_ours(stray: str) -> None:
    ours = _ours()
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(_SETUP + _SUCCESS, expected=ours) == ""
    found = peer_win_ssh.audit_windows_ssh_stderr_forwards(_SETUP + stray + "\r\n" + _SUCCESS, expected=ours)
    assert found == stray


def test_verbose_audit_reads_only_complete_lines() -> None:
    growing = _SETUP + "debug1: Local connections to LOCALHOST:10"
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(growing, expected=_ours()) == ""
    done = growing + "80 forwarded to remote address socks:0\n"
    assert "LOCALHOST:1080" in peer_win_ssh.audit_windows_ssh_stderr_forwards(done, expected=_ours())


def _render(text: str, raw: Any) -> str:
    """``text`` as ssh.exe's stderr log prints it (``strnvis`` VIS_SAFE|VIS_OCTAL): a non-ASCII byte stays raw
    when the Windows code page calls it printable (``raw(byte)``), else it becomes ``\\ooo``. Read back as the
    holder's drain reads it (``surrogateescape``)."""
    out = bytearray()
    for byte in text.encode("utf-8"):
        out += bytes([byte]) if byte < 128 or raw(byte) else f"\\{byte:03o}".encode()
    return out.decode("utf-8", "surrogateescape")


@pytest.mark.parametrize("raw", [lambda b: False, lambda b: True, lambda b: b >= 0xC0], ids=["octal", "raw", "mixed"])
def test_a_non_ascii_peer_folder_matches_byte_for_byte(tmp_path: pathlib.Path, raw: Any) -> None:
    """The peer's letters folder may be non-ASCII (``<data>/state/peer``). How ssh.exe prints its bytes depends
    on the Windows code page; every rendering of our own path is ours, and a path one letter apart is not."""
    door = "/home/ан/Проекты/data/state/peer"
    ours = peer_win_ssh.windows_forward_lines(local_port=50111, remote_door_sock=f"{door}/door.sock",
                                              remote_return_sock=f"{door}/r-1-2.sock", door_port=50222)
    stderr = _render("".join(f"{ours[k]}\r\n" for k in ("local", "remote", "listening", "success")), raw)
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(stderr, expected=ours) == ""
    assert holder._await_reverse(_Proc(), lambda: stderr, ours) is None
    other = _render(ours["success"].replace("Проекты", "Проекти") + "\r\n", raw)
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(stderr + other, expected=ours)


def test_the_holder_reads_ssh_stderr_byte_for_byte(tmp_path: pathlib.Path) -> None:
    """The drain behind the audit keeps a raw non-ASCII byte that cannot decode alone (no U+FFFD)."""
    payload = b"debug1: x /home/\xd1\\201/peer\r\n"  # "с": its lead byte raw, its trail byte as \\201
    proc = _python(f"import sys; sys.stderr.buffer.write({payload!r}); sys.stderr.flush()")
    raw, reader = _holder(tmp_path, [])._start_stderr_drain(proc)
    proc.wait(timeout=10)
    reader.join(timeout=10)
    proc.stdout.close()
    assert raw().encode("utf-8", "surrogateescape") == payload
    assert peer_win_ssh._unvis(raw().removesuffix("\r\n")) == "debug1: x /home/с/peer"
    assert "�" in peer_win_ssh._readable(raw())


def test_windows_stderr_classification() -> None:
    assert peer_win_ssh.classify_windows_ssh_failure(
        "'/bin/sh' is not recognized as an internal or external command").reason == REASON_REMOTE_IS_WINDOWS
    agent = peer_win_ssh.classify_windows_ssh_failure("Error connecting to agent: No such file or directory\n"
                                                      "Permission denied (publickey).", returncode=255)
    assert (agent.reason, agent.subreason) == (REASON_AUTH_REQUIRED, "agent_unavailable")
    refused = peer_win_ssh.classify_windows_ssh_failure(
        "Warning: remote port forwarding failed for listen path /d/r.sock", stage="forward")
    assert (refused.reason, refused.subreason) == (REASON_FORWARDING_REFUSED, "path_occupied")
    disabled = peer_win_ssh.classify_windows_ssh_failure(
        "channel 2: open failed: administratively prohibited: open failed", stage="probe")
    assert (disabled.reason, disabled.subreason) == (REASON_FORWARDING_REFUSED, "disabled")


def test_environment_allowlist_is_case_insensitive_and_drops_secrets(monkeypatch: pytest.MonkeyPatch,
                                                                     tmp_path: pathlib.Path) -> None:
    for key in list(__import__("os").environ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("Path", r"C:\Windows\System32")
    monkeypatch.setenv("SystemRoot", r"C:\Windows")
    monkeypatch.setenv("UserProfile", r"C:\Users\u")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    env = peer_win_ssh.build_windows_ssh_env(tmp_path)
    assert env["Path"] == r"C:\Windows\System32" and env["SystemRoot"] == r"C:\Windows" and "UserProfile" in env
    assert "OPENAI_API_KEY" not in env and env["SSH_ASKPASS_REQUIRE"] == "never"
    monkeypatch.setenv("ProgramData", r"C:\ProgramData")  # Gate 0: without it Winsock providers fail to load
    monkeypatch.setenv("OUROBOROS_WINDOWS_SSH_ENV", "inherit")  # no environment switch widens the allowlist
    env = peer_win_ssh.build_windows_ssh_env(tmp_path)
    assert env["ProgramData"] == r"C:\ProgramData" and "OPENAI_API_KEY" not in env


class _Layer:
    """Records the Job calls ``contain_suspended_ssh``/``request_windows_ssh_stop`` make."""

    def __init__(self, *, job: Any = "job-1", assign: bool = True, resume: bool = True, terminate: str = "") -> None:
        self.calls: list[tuple] = []
        self._job, self._assign, self._resume, self._terminate = job, assign, resume, terminate

    def create_kill_on_close_job(self, *, allow_breakaway: bool = False) -> Any:
        self.calls.append(("create", allow_breakaway))
        return self._job

    def assign_pid_to_job(self, job: Any, pid: int) -> bool:
        self.calls.append(("assign", job, pid))
        return self._assign

    def resume_process(self, pid: int) -> bool:
        self.calls.append(("resume", pid))
        return self._resume

    def close_job(self, job: Any) -> str:
        self.calls.append(("close", job))
        return ""

    def terminate_job(self, job: Any) -> str:
        self.calls.append(("terminate", job))
        return self._terminate

    def request_process_tree_kill(self, proc: Any) -> dict:
        self.calls.append(("kill_handle", proc.pid))
        return {"requested": True}

    def subprocess_new_group_kwargs(self, *, suspended: bool = False) -> dict:
        return {"suspended": suspended}

    def merge_hidden_kwargs(self, kwargs: dict) -> dict:
        return kwargs

    def process_start_time(self, pid: int) -> str:
        return f"win-filetime:{pid}"


class _Proc:
    def __init__(self, pid: int = 4242, returncode: Any = None) -> None:
        self.pid, self.returncode = pid, returncode

    def poll(self) -> Any:
        return self.returncode


def test_containment_resumes_only_after_the_job_holds_the_child(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = _Layer()
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: layer)
    proc = _Proc()
    peer_win_ssh.contain_suspended_ssh(proc, lambda: False)
    assert [c[0] for c in layer.calls] == ["create", "assign", "resume"] and layer.calls[0] == ("create", False)
    assert proc._ouroboros_job == "job-1" and proc._ouroboros_containment_attempted is True


@pytest.mark.parametrize("layer,stopping", [(_Layer(job=None), False), (_Layer(assign=False), False),
                                            (_Layer(), True), (_Layer(resume=False), False)])
def test_containment_failure_never_runs_an_uncontained_child(monkeypatch: pytest.MonkeyPatch, layer: _Layer,
                                                             stopping: bool) -> None:
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: layer)
    proc = _Proc()
    refusal = peer_win_ssh.WindowsSshSpawnStopped if stopping else peer_win_ssh.WindowsSshContainmentError
    with pytest.raises(refusal):  # C4: a stop while suspended is not a containment failure
        peer_win_ssh.contain_suspended_ssh(proc, lambda: stopping)
    if layer._job is None or not layer._assign or stopping:
        assert ("resume", 4242) not in layer.calls
    if not layer._assign:
        assert ("close", "job-1") in layer.calls and not hasattr(proc, "_ouroboros_job")


def test_stop_terminates_the_job_without_waitpid(monkeypatch: pytest.MonkeyPatch) -> None:
    layer = _Layer()
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: layer)
    monkeypatch.setattr(peer_ssh_exec, "IS_WINDOWS", True)

    def forbidden(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("POSIX waitpid/process-group path used on Windows")

    monkeypatch.setattr(peer_ssh_exec, "observe_child_exit", forbidden)
    monkeypatch.setattr(peer_ssh_exec, "process_group_id", forbidden)
    running = _Proc()
    running._ouroboros_job = "job-1"
    assert peer_ssh_exec.request_owned_ssh_stop(running) == {"pid": 4242, "requested": True}
    assert ("terminate", "job-1") in layer.calls
    exited = _Proc(returncode=0)
    exited._ouroboros_job = "job-2"
    assert peer_ssh_exec.request_owned_ssh_stop(exited)["exited"] is True
    assert ("close", "job-2") in layer.calls and "_ouroboros_job" not in vars(exited)
    failing = _Layer(terminate="TerminateJobObject returned false")
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: failing)
    stuck = _Proc()
    stuck._ouroboros_job = "job-3"
    assert "unconfirmed" in peer_ssh_exec.request_owned_ssh_stop(stuck)["error"]


def _python(code: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)


def _exited(code: int = 255) -> subprocess.Popen:
    """A real child that has already exited (an ``ssh.exe`` that ServerAlive or a drop ended)."""
    proc = _python(f"import sys; sys.exit({code})")
    proc.wait()
    proc.stdout.close()
    proc.stderr.close()
    return proc


@pytest.mark.parametrize("code,expect", [
    ("import sys; sys.stdout.write('o'*10); sys.stderr.write('e'*5)", "ok"),
    ("import sys; sys.stdout.write('x'*5000)", "overflow"),
    ("import time; time.sleep(5)", "timeout"),
])
def test_threaded_bounded_reader(code: str, expect: str) -> None:
    proc = _python(code)
    try:
        result = peer_win_ssh.read_bounded_windows_output(proc, ["py"], 2.0 if expect != "timeout" else 0.3,
                                                          stopping=lambda: False, stdout_max=1000, stderr_max=1000)
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()
    if expect == "ok":
        assert (result.returncode, result.stdout, result.stderr) == (0, "o" * 10, "e" * 5) and result.ok
    elif expect == "overflow":
        assert result.overflow and len(result.stdout) == 1000
    else:
        assert result.timed_out and result.reason == REASON_COMMAND_TIMEOUT


def test_door_client_check_is_always_on(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[dict] = []
    tcp = SimpleNamespace(verify_windows_inbound_tcp_client=lambda **kw: (seen.append(kw), (True, ""))[1])
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(windows_tcp_owner=tcp))
    verify = peer_win_ssh.door_client_verifier(50222)
    assert verify(61001) == (True, "")
    assert seen[0]["client_port"] == 61001 and seen[0]["door_port"] == 50222


def _holder(tmp_path: pathlib.Path, sessions: list[str]) -> peer_win_ssh.WindowsPeerSshHolder:
    issued = iter(sessions)
    return peer_win_ssh.WindowsPeerSshHolder(
        link_id="link_win_rise", alias="train31", local_dir=tmp_path / "peer", remote_door_dir=DOOR,
        next_session=lambda: next(issued), drive_root=tmp_path / "data", door_port=lambda: 50222,
        main_port=lambda: 8765, ssh_executable=sys.executable,
    )


def test_every_windows_rise_uses_a_fresh_session(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _holder(tmp_path, ["0000000000a1", "0000000000a2", "0000000000a3", "0000000000a4"])
    _quiet_rise(monkeypatch, holder)
    tried: list[str] = []
    outcomes = iter([
        PeerSshFailure("session_closed", "local_port_taken", "port taken"),
        PeerSshFailure(REASON_REMOTE_DOOR_UNREACHABLE, "probe_failed", "door closed"),
        PeerSshFailure("session_closed", "local_port_taken", "port taken"),
        None,
    ])

    def rise_once(_bin: str, session: str, door_port: int, main_port: Any) -> tuple:
        tried.append(session)
        assert (door_port, main_port) == (50222, 8765)
        return None, None, None, None, next(outcomes)

    monkeypatch.setattr(holder, "_rise_once", rise_once)
    first = holder._establish_rise()[4]
    assert first.reason == REASON_REMOTE_DOOR_UNREACHABLE and tried == ["0000000000a1", "0000000000a2"]
    assert holder._reusable_session == ""  # a dead ssh.exe leaves its -R socket bound: never reuse the path
    assert holder._establish_rise()[4] is None
    assert tried[2:] == ["0000000000a3", "0000000000a4"] and len(set(tried)) == len(tried)


def test_rise_refuses_when_the_door_would_share_the_main_port(tmp_path: pathlib.Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _holder(tmp_path, ["0000000000a1"])
    holder._door_port_fn = lambda: 8765
    _quiet_rise(monkeypatch, holder)
    assert holder._establish_rise()[4].subreason == "door_not_ready"


def test_config_forwards_refuse_before_spawn(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _holder(tmp_path, [])
    holder._raw_alias = "train31"
    monkeypatch.setattr(peer_win_ssh, "_run_helper", lambda *_a, **_k: peer_ssh_exec.PeerSshCommandResult(
        0, "hostname h\nremoteforward /x.sock /y.sock\n", ""))
    failure = holder._config_forwards_failure("ssh.exe")
    assert failure is not None and failure.reason == REASON_SSH_CONFIG_FORWARDS and "/x.sock" in failure.detail


def test_windows_holder_never_multiplexes_commands(tmp_path: pathlib.Path) -> None:
    assert _holder(tmp_path, []).run_command(["ouroboros", "link", "show"]).reason == REASON_SESSION_NOT_UP


def test_reverse_forward_needs_the_exact_reply_for_our_socket(tmp_path: pathlib.Path) -> None:
    """C3: only ``remote forward success for: listen <our return socket>:-2, connect 127.0.0.1:<door>`` counts,
    and the audit reads once more after that reply, before anything is published."""
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    ours = _ours()
    assert holder._await_reverse(_Proc(), lambda: _SETUP + _SUCCESS, ours) is None
    loose = holder._await_reverse(
        _Proc(), lambda: _SETUP + "debug1: remote forward success for: listen 8022, connect 127.0.0.1:8765\n", ours)
    assert (loose.reason, loose.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    refused = holder._await_reverse(
        _Proc(), lambda: _SETUP + f"Warning: remote port forwarding failed for listen path {_RETURN}\n", ours)
    assert refused.reason == REASON_FORWARDING_REFUSED
    assert holder._await_reverse(_Proc(), lambda: _SETUP, ours).subreason == "forward_timeout"
    reads = iter([_SETUP + _SUCCESS, _SETUP + _SUCCESS + "Allocated port 40123 for remote forward to x:22\r\n"])
    late = holder._await_reverse(_Proc(), lambda: next(reads), ours)
    assert late.reason == REASON_SSH_CONFIG_FORWARDS and "Allocated port 40123" in late.detail


def test_reverse_reply_must_name_our_socket_in_its_exact_case(tmp_path: pathlib.Path) -> None:
    """A4: sshd's reply for a socket path that differs from ours only in case is another socket."""
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    other = "debug1: remote forward success for: listen /d/R-1-2.sock:-2, connect 127.0.0.1:50222"
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(_SETUP + other + "\r\n", expected=_ours()) == other
    failure = holder._await_reverse(_Proc(), lambda: _SETUP + other + "\r\n", _ours())
    assert failure is not None and failure.reason == REASON_SSH_CONFIG_FORWARDS


def test_reverse_reply_counts_only_after_ssh_requested_our_socket(tmp_path: pathlib.Path) -> None:
    """A4: sshd's success for our socket counts only together with ssh's own line requesting that forward."""
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    unrequested = _SETUP.replace(_ours()["remote"] + "\r\n", "") + _SUCCESS
    failure = holder._await_reverse(_Proc(), lambda: unrequested, _ours())
    assert failure is not None
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "forwards_unconfirmed")
    assert failure.detail.startswith("could not confirm the forward list")


@pytest.mark.parametrize("banner", [
    "Use the allocated port for this service.",
    "Allocated port numbers are listed on the wiki.",
    "Warning: remote port forwarding failed for some users last night; it is fixed now.",
    "Note: you cannot listen to port 22 here.",
    "Could not request local forwarding? Ask the admins.",
    "Policy: no debug1: remote forward success for: anyone without a ticket.",
    "Admins (ops): Local connections to this host are recorded.",
])
def test_a_server_banner_that_mentions_forwards_is_not_a_forward(tmp_path: pathlib.Path,
                                                                 monkeypatch: pytest.MonkeyPatch, banner: str) -> None:
    """N-banner: sshd's banner reaches ssh.exe's stderr verbatim; only whole OpenSSH lines are forwards or port
    errors, so a correct connection behind such a banner still rises."""
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(f"{banner}\r\n{_SETUP}{_SUCCESS}", expected=_ours()) == ""
    holder = _holder(tmp_path, [])
    holder._connect_timeout_sec, holder._forward_timeout_sec = 0.3, 0.3
    proc = _Proc()
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(
        windows_tcp_owner=SimpleNamespace(loopback_listener_owners=lambda port: {proc.pid})))
    reader = SimpleNamespace(join=lambda timeout=None: None)
    assert holder._await_tunnel(proc, lambda: f"{banner}\r\n{_SETUP}", reader, local_port=50111,
                                expected=_ours()) is None
    assert holder._await_reverse(proc, lambda: f"{banner}\r\n{_SETUP}{_SUCCESS}", _ours()) is None


def test_an_unreadable_forward_line_fails_closed_without_blaming_the_config(tmp_path: pathlib.Path) -> None:
    """Audit wording: a debug1 forward line in a form this audit does not know refuses the channel as
    unconfirmed; only a well-formed foreign forward reads as the SSH config's own."""
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    odd = "debug1: Local forwarding listening on 127.0.0.1 port 50111 (IPv4)\r\n"
    failure = holder._await_reverse(_Proc(), lambda: _SETUP + odd + _SUCCESS, _ours())
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "forwards_unconfirmed")
    assert failure.detail.startswith("could not confirm the forward list: debug1: Local forwarding listening on")
    foreign = "debug1: Local forwarding listening on 127.0.0.1 port 18765.\r\n"
    assert holder._await_reverse(_Proc(), lambda: _SETUP + foreign + _SUCCESS, _ours()).subreason == "verbose_audit"


# The tag an owner LogVerbose pattern puts before a message (log.c sshlogv), as stderr shows it (strnvis doubles a
# backslash): 9.5 "file:func():line (pid=N): ", 10.x "(bin=argv0, pid=N)". The file part follows the last "/" of
# __FILE__, so an MSVC build without one shows a whole Windows path, cut to 48 bytes.
_TAGS = {
    "9.5": "ssh.c:ssh_init_forwarding():1993 (pid=4242): ",
    "9.5-msvc": r"D:\\a\\_work\\1\\s\\channels.c:channel_setup_fwd_listener_tcpip():4120 (pid=4242): ",
    "10.x": r"ssh.c:ssh_confirm_remote_forward():1880 (bin=C:\\Program Files (x86)\\OpenSSH\\ssh.exe, pid=4242): ",
}


def _tagged(line: str, tag: str) -> str:
    """``line`` as ssh.exe prints it when a LogVerbose pattern matches its source line."""
    return f"debug1: {tag}{line.removeprefix('debug1: ')}" if line.startswith("debug1: ") else f"{tag}{line}"


@pytest.mark.parametrize("tag", list(_TAGS.values()), ids=list(_TAGS))
@pytest.mark.parametrize("which", [("local", "remote", "listening", "success"), ("remote",), ("success",)],
                         ids=["all", "request", "reply"])
def test_f2_our_own_tagged_lines_still_rise(tmp_path: pathlib.Path, tag: str, which: tuple) -> None:
    """F2 (a): with an owner LogVerbose pattern our own forward lines carry a tag; they are still ours."""
    ours = _ours()
    text = "".join(f"{_tagged(ours[k], tag) if k in which else ours[k]}\r\n"
                   for k in ("local", "remote", "listening", "success"))
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(text, expected=ours) == ""
    assert holder._await_reverse(_Proc(), lambda: text, ours) is None


@pytest.mark.parametrize("foreign", [
    "debug1: Local connections to LOCALHOST:1080 forwarded to remote address socks:0",  # DynamicForward
    "debug1: Local connections to 127.0.0.1:18765 forwarded to remote address 10.0.0.9:22",  # LocalForward
    "Allocated port 40123 for remote forward to 127.0.0.1:22",
])
@pytest.mark.parametrize("tag", [_TAGS["9.5"], _TAGS["10.x"]], ids=["9.5", "10.x"])
@pytest.mark.parametrize("ours_tagged", [True, False], ids=["all-tagged", "only-foreign-tagged"])
def test_f2_a_tagged_foreign_forward_is_refused(tmp_path: pathlib.Path, foreign: str, tag: str,
                                                ours_tagged: bool) -> None:
    """F2 (b, c): a foreign forward stays refused with a tag, also when a narrow pattern tags only that line (a
    ProxyJump hop keeping its own forwards) while our lines confirm untagged."""
    ours = _ours()
    lines = [_tagged(ours[k], tag) if ours_tagged else ours[k] for k in ("local", "remote", "listening", "success")]
    lines.insert(2, _tagged(foreign, tag))
    text = "".join(f"{line}\r\n" for line in lines)
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(text, expected=ours) == foreign
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    failure = holder._await_reverse(_Proc(), lambda: text, ours)
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")


@pytest.mark.parametrize("odd", [
    "debug1: ssh.c:ssh_init_forwarding():1993 (bin=ssh, pid=4242, tid=7): Local connections to LOCALHOST:1080 "
    "forwarded to remote address socks:0",
    "debug1: " + "x" * 60 + ":ssh_init_forwarding():1993 (pid=4242): Local connections to LOCALHOST:1080 "
    "forwarded to remote address socks:0",
    "ssh.c:ssh_confirm_remote_forward():1880 (pid=4242) Allocated port 40123 for remote forward to 127.0.0.1:22",
])
def test_f2_a_forward_behind_a_tag_in_an_unknown_form_fails_closed(tmp_path: pathlib.Path, odd: str) -> None:
    """F2: a tag-shaped line with a forward message that is not one exact tag form is never ignored."""
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(_SETUP + odd + "\r\n" + _SUCCESS, expected=_ours()) == odd
    failure = holder._await_reverse(_Proc(), lambda: _SETUP + odd + "\r\n" + _SUCCESS, _ours())
    assert failure is not None
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "forwards_unconfirmed")


def test_f2_a_tagged_port_error_still_reads_as_a_taken_port() -> None:
    """F2: forced, an ``error_f`` line carries its function inside the tag instead of before the message."""
    taken = "channels.c:channel_setup_fwd_listener_tcpip():4120 (pid=4242): cannot listen to port: 50111\r\n"
    assert peer_win_ssh._local_port_taken(taken, 50111) and not peer_win_ssh._local_port_taken(taken, 50112)
    assert peer_win_ssh._local_port_taken("channel_setup_fwd_listener_tcpip: cannot listen to port: 50111\r\n", 50111)


def test_f3_our_request_seen_earlier_in_the_attempt_counts_past_the_kept_tail(tmp_path: pathlib.Path) -> None:
    """F3: the drain keeps only the last 32 KiB of stderr. ssh's own ``-R`` request, read once in this attempt,
    still counts when more ordinary diagnostics than that arrive before sshd's exact reply."""
    ours = _ours()
    keep = peer_ssh_exec._STDERR_BUFFER_MAX_BYTES
    noise = "".join(f"debug1: channel 0: ordinary diagnostics {i:06d}\r\n" for i in range(1000))
    tail = (_SETUP + noise + _SUCCESS)[-keep:]
    assert len(noise) > keep and ours["remote"] not in tail and ours["success"] in tail
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.5
    reads = iter([_SETUP])
    assert holder._await_reverse(_Proc(), lambda: next(reads, tail), ours) is None
    unrequested = holder._await_reverse(_Proc(), lambda: tail, ours)  # a new wait has not seen the request
    assert unrequested is not None and unrequested.subreason == "forwards_unconfirmed"


def test_f3_the_request_read_while_the_tunnel_was_awaited_counts_only_in_its_own_attempt(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F3 across one attempt: ssh's request was read while the ``-L`` listener was awaited, and more than the kept
    tail passed before sshd's reply. The rise completes; a later attempt that never read a request does not."""
    holder = _holder(tmp_path, [])
    _quiet_rise(monkeypatch, holder)
    holder._forward_timeout_sec = 0.5
    proc = _Proc()
    ours = peer_win_ssh.windows_forward_lines(local_port=50111, remote_door_sock=f"{DOOR}/door.sock",
                                              remote_return_sock=f"{DOOR}/r-0123456789abcdef-0000000000a1.sock",
                                              door_port=50222)
    setup = "".join(f"{ours[k]}\r\n" for k in ("local", "remote", "listening"))
    noise = "".join(f"debug1: channel 0: ordinary diagnostics {i:06d}\r\n" for i in range(1000))
    tail = (setup + noise + ours["success"] + "\r\n")[-peer_ssh_exec._STDERR_BUFFER_MAX_BYTES:]
    assert ours["remote"] not in tail
    published: list[Any] = []
    streams = iter([iter([setup]), iter([])])  # the first attempt reads the request once, the second never

    def drain(_proc: Any) -> tuple:
        reads = next(streams)
        return (lambda: next(reads, tail)), SimpleNamespace(join=lambda timeout=None: None)

    monkeypatch.setattr(peer_win_ssh, "_free_loopback_port", lambda _exclude: 50111)
    monkeypatch.setattr(peer_win_ssh, "probe_windows_channel", lambda *_a: (True, ""))
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(
        windows_tcp_owner=SimpleNamespace(loopback_listener_owners=lambda port: {proc.pid}),
        process_start_time=lambda pid: "win-filetime:1"))
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "write_descriptor", lambda _root, ep: published.append(ep))
    monkeypatch.setattr(holder, "_spawn_master", lambda _argv, _env: proc)
    monkeypatch.setattr(holder, "_start_stderr_drain", drain)
    monkeypatch.setattr(holder, "_teardown_master", lambda p, graceful: True)
    assert holder._rise_once(sys.executable, "0000000000a1", 50222, 8765)[4] is None and len(published) == 1
    second = holder._rise_once(sys.executable, "0000000000a1", 50222, 8765)[4]
    assert second is not None and second.subreason == "forwards_unconfirmed" and len(published) == 1


def test_f4_an_extra_carriage_return_before_the_line_feed_frames_the_same_lines(tmp_path: pathlib.Path) -> None:
    """F4: a framing difference on the Windows pipe (``\\r\\r\\n``) classifies exactly as ``\\r\\n``."""
    text = (_SETUP + _SUCCESS).replace("\r\n", "\r\r\n")
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    assert peer_win_ssh._complete_lines(text) == peer_win_ssh._complete_lines(_SETUP + _SUCCESS)
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(text, expected=_ours()) == ""
    assert holder._await_reverse(_Proc(), lambda: text, _ours()) is None


def test_tunnel_wait_requires_the_listener_to_be_this_ssh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _holder(tmp_path, [])
    holder._connect_timeout_sec, holder._forward_timeout_sec = 0.2, 0.1
    owners: dict[str, set] = {"now": {777}}
    tcp = SimpleNamespace(loopback_listener_owners=lambda port: owners["now"])
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(windows_tcp_owner=tcp))
    reader = SimpleNamespace(join=lambda timeout=None: None)
    squatted = holder._await_tunnel(_Proc(), lambda: "", reader, local_port=50111, expected=_ours())
    assert squatted.subreason == "local_port_taken"
    owners["now"] = {4242}
    assert holder._await_tunnel(_Proc(), lambda: _SETUP, reader, local_port=50111, expected=_ours()) is None
    for taken in ("bind [127.0.0.1]:50111: Address already in use", "Could not request local forwarding.",
                  "channel_setup_fwd_listener_tcpip: cannot listen to port: 50111"):  # channels.c, ssh.c
        assert holder._await_tunnel(_Proc(), lambda line=taken: f"{_SETUP}{line}\r\n", reader, local_port=50111,
                                    expected=_ours()).subreason == "local_port_taken"
    stray = "debug1: Local connections to LOCALHOST:1080 forwarded to remote address socks:0\n"
    assert holder._await_tunnel(_Proc(), lambda: stray, reader, local_port=50111,
                                expected=_ours()).reason == REASON_SSH_CONFIG_FORWARDS


def _quiet_rise(monkeypatch: pytest.MonkeyPatch, holder: peer_win_ssh.WindowsPeerSshHolder) -> None:
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    monkeypatch.setattr(peer_win_ssh, "_is_win32_openssh", lambda *_a: True)
    monkeypatch.setattr(peer_win_ssh, "_settle_prior_generation_masters", lambda *_a, **_k: [])
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "sweep_dead_descriptors", lambda *_a, **_k: [])
    monkeypatch.setattr(holder, "_config_forwards_failure", lambda _bin: None)


def test_rise_keeps_auditing_forwards_until_the_descriptor_is_published(tmp_path: pathlib.Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """C3 ordering: the ``-L`` listener is ours and the door answers, then a forward line appears while the
    ``-R`` reply is awaited: refused, killed, never published."""
    holder = _holder(tmp_path, [])
    _quiet_rise(monkeypatch, holder)
    holder._forward_timeout_sec = 1.0
    proc = _Proc()
    remote_end = f"{DOOR}/r-0123456789abcdef-0000000000a1.sock"
    setup = (f"debug1: Local connections to 127.0.0.1:50111 forwarded to remote address {DOOR}/door.sock:-2\n"
             f"debug1: Remote connections from {remote_end}:-2 forwarded to local address 127.0.0.1:50222\n"
             "debug1: Local forwarding listening on 127.0.0.1 port 50111.\n")
    later = ("Allocated port 40123 for remote forward to 127.0.0.1:22\n"
             f"debug1: remote forward success for: listen {remote_end}:-2, connect 127.0.0.1:50222\n")
    reads: list[int] = []

    def snapshot() -> str:
        reads.append(1)
        return setup + (later if len(reads) > 2 else "")

    published: list[Any] = []
    torn: list[Any] = []
    monkeypatch.setattr(peer_win_ssh, "_free_loopback_port", lambda _exclude: 50111)
    monkeypatch.setattr(peer_win_ssh, "probe_windows_channel", lambda *_a: (True, ""))
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(
        windows_tcp_owner=SimpleNamespace(loopback_listener_owners=lambda port: {proc.pid}),
        process_start_time=lambda pid: "win-filetime:1"))
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "write_descriptor", lambda _root, ep: published.append(ep))
    monkeypatch.setattr(holder, "_spawn_master", lambda _argv, _env: proc)
    monkeypatch.setattr(holder, "_start_stderr_drain", lambda _p: (snapshot, SimpleNamespace(join=lambda timeout=None: None)))
    monkeypatch.setattr(holder, "_teardown_master", lambda p, graceful: torn.append(p) or True)
    failure = holder._rise_once(sys.executable, "0000000000a1", 50222, 8765)[4]
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    assert "Allocated port 40123" in failure.detail and published == [] and torn == [proc]


def test_unconfirmed_stop_keeps_the_live_ssh_and_tries_no_new_port(tmp_path: pathlib.Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    """R1: a port-taken rise whose ``ssh.exe`` exit is unconfirmed keeps it as the current process."""
    holder = _holder(tmp_path, ["0000000000a1", "0000000000a2", "0000000000a3"])
    _quiet_rise(monkeypatch, holder)
    spawned: list[_Proc] = []

    def spawn(_argv: list[str], _env: dict) -> _Proc:
        spawned.append(proc := _Proc(pid=5000 + len(spawned)))
        holder._current_proc = proc
        return proc

    monkeypatch.setattr(holder, "_spawn_master", spawn)
    monkeypatch.setattr(holder, "_start_stderr_drain", lambda _p: (lambda: "", SimpleNamespace(join=lambda timeout=None: None)))
    monkeypatch.setattr(holder, "_await_tunnel", lambda *_a, **_k: PeerSshFailure(REASON_SESSION_CLOSED,
                                                                                    "local_port_taken", "taken"))
    monkeypatch.setattr(holder, "_teardown_master", lambda _proc, graceful: False)
    failure = holder._establish_rise()[4]
    assert failure.subreason == "prior_master_alive" and len(spawned) == 1 and holder._current_proc is spawned[0]


def _raising(cause: BaseException) -> Any:
    def spawn(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("could not start ssh.exe") from cause
    return spawn


def test_spawn_refusals_keep_their_reason_in_the_holder(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C4: containment failure, a stop while suspended and any other spawn failure stay distinct."""
    holder = _holder(tmp_path, [])
    _quiet_rise(monkeypatch, holder)
    monkeypatch.setattr(peer_win_ssh, "_free_loopback_port", lambda _exclude: 50111)
    for cause, expected in ((peer_win_ssh.WindowsSshContainmentError("no Job"), (REASON_SSH_CONTAINMENT_FAILED, "job")),
                            (peer_win_ssh.WindowsSshSpawnStopped("stopped"), (REASON_SESSION_CLOSED, "stopped")),
                            (OSError("ledger"), (REASON_SESSION_CLOSED, "spawn_failed"))):
        monkeypatch.setattr(holder, "_spawn_master", _raising(cause))
        failure = holder._rise_once(sys.executable, "0000000000a1", 50222, 8765)[4]
        assert (failure.reason, failure.subreason) == expected
    for cause, expected in ((peer_win_ssh.WindowsSshContainmentError("no Job"), (REASON_SSH_CONTAINMENT_FAILED, "job")),
                            (peer_win_ssh.WindowsSshSpawnStopped("stopped"), (REASON_SESSION_CLOSED, "stopped"))):
        def resolve(cause: BaseException = cause) -> Any:
            raise cause
        monkeypatch.setattr(holder, "_resolve_ssh_executable", resolve)
        failure = holder._establish_rise()[4]
        assert (failure.reason, failure.subreason) == expected


def test_containment_failure_waits_for_the_owner(tmp_path: pathlib.Path) -> None:
    holder = _holder(tmp_path, [])
    holder.request_stop()  # the wait returns at once; the recorded state is what this checks
    holder._wait_after_failure(PeerSshFailure(REASON_SSH_CONTAINMENT_FAILED, "job", "no Job"), immediate=False)
    status = holder.status()
    assert (status.state, status.reason, status.next_retry_at) == (STATE_FAILED, REASON_SSH_CONTAINMENT_FAILED, None)


def _custody(monkeypatch: pytest.MonkeyPatch, layer: _Layer, *, record_fails: bool = False,
             child: str = f"import sys; sys.stderr.write({BANNER!r})") -> None:
    """``spawn_supervised`` with its real failure shape: on_spawn runs; on any error the child is killed and
    ``RuntimeError`` is raised from that error, its pipes left as the real one leaves them (open). By default
    the child prints the Win32-OpenSSH banner."""
    from ouroboros import process_custody

    def spawn_supervised(argv: list[str], *, on_spawn: Any, **_kw: Any) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-c", child],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            on_spawn(proc)
            if record_fails:
                raise OSError("owned-process ledger unwritable")
        except Exception as exc:
            proc.kill()
            proc.wait()
            raise RuntimeError(f"could not start {argv[0]}") from exc
        return proc

    monkeypatch.setattr(process_custody, "spawn_supervised", spawn_supervised)
    monkeypatch.setattr(peer_ssh_exec, "IS_WINDOWS", True)
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: layer)


def test_containment_refusal_is_typed_on_every_one_shot_path(tmp_path: pathlib.Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    _custody(monkeypatch, _Layer(assign=False))
    bounded = peer_ssh_exec.run_bounded_command(["ssh.exe", "-V"], drive_root=tmp_path, timeout_sec=5.0,
                                                was_up=False, shutdown_begun=lambda _closing: False)
    helper = peer_win_ssh._run_helper(["ssh.exe", "-V"], tmp_path, 5.0, shutdown_begun=lambda _closing: False)
    assert bounded.reason == helper.reason == REASON_SSH_CONTAINMENT_FAILED


def test_a_custody_failure_after_containment_closes_the_job(tmp_path: pathlib.Path,
                                                            monkeypatch: pytest.MonkeyPatch) -> None:
    """R6: a child custody could not record leaves no Job handle behind."""
    layer = _Layer()
    _custody(monkeypatch, layer, record_fails=True)
    done = peer_win_ssh._run_helper(["ssh.exe", "-V"], tmp_path, 5.0, shutdown_begun=lambda _closing: False)
    assert (done.reason, ("close", "job-1") in layer.calls) == (REASON_SESSION_CLOSED, True)


def test_version_probe_caches_only_a_completed_answer(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C4: a refused or stopped ``-V`` raises and is never cached as "not OpenSSH" (a lasting ssh_not_found)."""
    ssh = tmp_path / "ssh.exe"
    ssh.write_text("", encoding="utf-8")
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    _custody(monkeypatch, _Layer(assign=False))
    with pytest.raises(peer_win_ssh.WindowsSshContainmentError):
        peer_win_ssh._is_win32_openssh(str(ssh), tmp_path, lambda _closing: False)
    layer = _Layer()
    _custody(monkeypatch, layer)
    answers = iter([False] + [True] * 8)  # the stop arrives while ssh.exe is still suspended
    with pytest.raises(peer_win_ssh.WindowsSshSpawnStopped):
        peer_win_ssh._is_win32_openssh(str(ssh), tmp_path, lambda _closing: next(answers))
    assert peer_win_ssh._VERSION_CACHE == {} and not [c for c in layer.calls if c[0] == "resume"]
    assert ("close", "job-1") in layer.calls
    assert peer_win_ssh._is_win32_openssh(str(ssh), tmp_path, lambda _closing: False) is True
    assert list(peer_win_ssh._VERSION_CACHE.values()) == [True]


def test_version_probe_asks_again_after_a_failed_answer(tmp_path: pathlib.Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """N1: an ``ssh.exe -V`` that exited non-zero with no typed reason may have failed in passing; it is not cached
    as "not OpenSSH", and the next resolve gets the real answer."""
    ssh = tmp_path / "ssh.exe"
    ssh.write_text("", encoding="utf-8")
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    _custody(monkeypatch, _Layer(), child="import sys; sys.exit(1)")
    assert peer_win_ssh._is_win32_openssh(str(ssh), tmp_path, lambda _closing: False) is False
    assert peer_win_ssh._VERSION_CACHE == {}
    _custody(monkeypatch, _Layer())
    assert peer_win_ssh._is_win32_openssh(str(ssh), tmp_path, lambda _closing: False) is True


def test_a_refused_contained_spawn_closes_its_pipes_and_is_not_current(tmp_path: pathlib.Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """N2: custody refuses the new ssh.exe after Popen (the ledger write fails). Its pipes are closed and, its end
    confirmed, the failed rise leaves no current process behind."""
    holder = _holder(tmp_path, [])
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    _custody(monkeypatch, _Layer(), record_fails=True)
    monkeypatch.setattr(peer_win_ssh, "_free_loopback_port", lambda _exclude: 50111)
    spawned: list[Any] = []
    spawn = holder._spawn_master

    def recorded_spawn(argv: list[str], env: dict[str, str]) -> Any:
        try:
            return spawn(argv, env)
        finally:
            spawned.append(holder._current_proc)

    monkeypatch.setattr(holder, "_spawn_master", recorded_spawn)
    failure = holder._rise_once(sys.executable, "0000000000a1", 50222, 8765)[4]
    assert (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "spawn_failed")
    failed = spawned[0]
    assert failed is not None and failed.poll() is not None
    assert failed.stdout.closed and failed.stderr.closed and holder._current_proc is None


def _settled_ledger(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(peer_win_ssh, "_settle_prior_generation_masters", lambda *_a, **_k: [])
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "sweep_dead_descriptors", lambda *_a, **_k: [])


@pytest.mark.parametrize("warm", [False, True])
def test_a_rise_after_a_teardown_still_runs_its_own_helpers(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
                                                            warm: bool) -> None:
    """P1: ``_teardown_master`` leaves ``_master_retiring`` set. The next rise's own ``ssh.exe -V`` and ``ssh -G``
    (the real ``_run_helper`` over the custody fake) must still run, or every later rise fails as session_closed."""
    _custody(monkeypatch, _Layer())
    _settled_ledger(monkeypatch)
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    if warm:  # the first rise cached the version: only ``ssh -G`` meets the flag
        assert peer_win_ssh._is_win32_openssh(sys.executable, tmp_path, lambda _closing: False) is True
    holder = _holder(tmp_path, ["0000000000a1"])
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    holder._current_proc = dropped = _exited()
    assert holder._teardown_master(dropped, graceful=False) and holder._master_retiring and holder._current_proc is None
    reached: list[str] = []

    def rise_once(_bin: str, session: str, *_a: Any) -> tuple:
        reached.append(session)
        return holder._fail(REASON_REMOTE_DOOR_UNREACHABLE, "probe_failed", "door closed")

    monkeypatch.setattr(holder, "_rise_once", rise_once)
    failure = holder._establish_rise()[4]
    assert reached == ["0000000000a1"], (failure.reason, failure.subreason)
    assert list(peer_win_ssh._VERSION_CACHE.values()) == [True]


def _admin_dirs(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> tuple[pathlib.Path, pathlib.Path]:
    system_root, program_files = tmp_path / "Windows", tmp_path / "Program Files"
    for name in ("SYSTEMROOT", "PROGRAMFILES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SystemRoot", str(system_root))
    monkeypatch.setenv("ProgramFiles", str(program_files))
    return system_root / "System32" / "OpenSSH" / "ssh.exe", program_files / "OpenSSH" / "ssh.exe"


def _probe_log(monkeypatch: pytest.MonkeyPatch, text: str = BANNER) -> list[str]:
    probed: list[str] = []

    def run_helper(argv: list[str], *_a: Any, **_k: Any) -> PeerSshCommandResult:
        probed.append(argv[0])
        return PeerSshCommandResult(0, "", text)

    monkeypatch.setattr(peer_win_ssh, "_run_helper", run_helper)
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    return probed


def test_ssh_is_taken_only_from_admin_controlled_locations(tmp_path: pathlib.Path,
                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """R3: a PATH ``ssh.exe`` is never even asked for its version."""
    feature, msi = _admin_dirs(tmp_path, monkeypatch)
    on_path = tmp_path / "msys" / "ssh.exe"
    on_path.parent.mkdir()
    on_path.write_text("", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda *_a, **_k: str(on_path))
    probed = _probe_log(monkeypatch)
    assert peer_win_ssh.resolve_windows_ssh(tmp_path) is None and probed == []
    msi.parent.mkdir(parents=True)
    msi.write_text("", encoding="utf-8")
    assert peer_win_ssh.resolve_windows_ssh(tmp_path) == str(msi) and probed == [str(msi)]
    feature.parent.mkdir(parents=True)
    feature.write_text("", encoding="utf-8")
    assert peer_win_ssh.resolve_windows_ssh(tmp_path) == str(feature) and str(on_path) not in probed


def test_an_explicit_ssh_must_also_be_win32_openssh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    portable = tmp_path / "ssh.exe"
    portable.write_text("", encoding="utf-8")
    _probe_log(monkeypatch, "OpenSSH_9.6p1, OpenSSL 3.0.13\n")
    assert peer_win_ssh.resolve_windows_ssh(tmp_path, explicit=str(portable)) is None
    _probe_log(monkeypatch)
    assert peer_win_ssh.resolve_windows_ssh(tmp_path, explicit=str(portable)) == str(portable)
    found, refused = peer_win_ssh.resolve_windows_ssh_for_command(tmp_path, str(tmp_path / "absent.exe"),
                                                                  lambda _closing: False)
    assert found is None and refused.reason == peer_ssh_exec.REASON_SSH_NOT_FOUND


class _Holder:
    def __init__(self, pid: int) -> None:
        self._pid = pid

    def status(self) -> Any:
        return SimpleNamespace(master_pid=self._pid)


def test_door_trusts_only_tunnel_ssh_not_one_shot_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """R6: a one-shot helper (``-G``, ``-V``, a command) carries no ``-R`` and is no door client."""
    monkeypatch.setattr(peer_ssh, "_ACTIVE_HOLDERS", frozenset({_Holder(4242)}))
    monkeypatch.setattr(peer_ssh_exec, "_ACTIVE_SUBPROCS", frozenset({_Proc(pid=5151)}))
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: _Layer())
    assert peer_win_ssh.active_windows_ssh_owners() == [(4242, "win-filetime:4242")]
    assert sorted(peer_ssh.active_peer_ssh_pids()) == [4242, 5151]  # shutdown still accounts for helpers


def _door(listener: socket.socket, reply: bytes) -> tuple[bytearray, threading.Thread]:
    got = bytearray()

    def serve() -> None:
        conn, _ = listener.accept()
        with conn:
            conn.settimeout(5)
            while b"\r\n\r\n" not in got and (chunk := conn.recv(1024)):
                got.extend(chunk)
            if got:
                conn.sendall(reply)

    thread = threading.Thread(target=serve, daemon=True, name="win-probe-door")
    thread.start()
    return got, thread


def test_channel_probe_speaks_only_over_a_verified_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """R6: a real loopback door; the probe names ``peer.localhost`` and sends nothing before verification."""
    from ouroboros.platform_layer import windows_tcp_owner

    verdict = {"now": (True, "")}
    monkeypatch.setattr(windows_tcp_owner, "verify_windows_loopback_tcp_peer", lambda **_kw: verdict["now"])
    for verified in (True, False):
        verdict["now"] = (True, "") if verified else (False, "the listener belongs to pid 777")
        listener = socket.create_server(("127.0.0.1", 0))
        got, thread = _door(listener, b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n")
        endpoint = peer_win_ssh.peer_win_endpoint.WindowsChannelEndpoint(
            "link_probe", "0000000000a1", "0000000000a1", listener.getsockname()[1], 4242, "win-filetime:1")
        try:
            result = peer_win_ssh.probe_windows_channel(endpoint, 3.0)
            thread.join(timeout=5)
        finally:
            listener.close()
        if verified:
            assert result == (True, "") and b"\r\nhost: peer.localhost\r\n" in bytes(got).lower()
        else:
            assert result[0] is False and "777" in result[1] and bytes(got) == b""


def test_windows_sleep_recovery_needs_no_clock_drift(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """R8: Windows' monotonic clock counts sleep, so wall/monotonic drift stays zero there. The periodic
    channel check and the ``ServerAlive`` exit still end a dead session (and the holder rises again)."""
    holder = peer_win_ssh.WindowsPeerSshHolder(
        link_id="link_win_sleep", alias="train31", local_dir=tmp_path / "peer", remote_door_dir=DOOR,
        next_session=lambda: "0000000000a1", drive_root=tmp_path / "data", door_port=lambda: 50222,
        main_port=lambda: 8765, check_interval_sec=0.05, clock_fn=lambda: (time.monotonic(), time.monotonic()))
    session = SimpleNamespace(local_end="127.0.0.1:50111")
    reader = SimpleNamespace(join=lambda timeout=None: None)
    monkeypatch.setattr(holder, "_run_probe", lambda _end: (False, "remote peer door closed connection"))
    probe_failure, kicked = holder._monitor_up_session(session, _Proc(), lambda: "", reader)
    assert (probe_failure.reason, kicked) == (REASON_REMOTE_DOOR_UNREACHABLE, False)
    alive_failure, _ = holder._monitor_up_session(session, _Proc(returncode=255),
                                                  lambda: "Timeout, server 10.0.0.5 not responding.", reader)
    assert alive_failure.reason == REASON_SESSION_HUNG
    # P1, the supervising loop itself: ServerAlive ends the first session (ssh.exe exits 255), the holder tears it
    # down and rises again through its own ``ssh.exe -V`` and ``ssh -G`` (the real helper over the custody fake).
    _custody(monkeypatch, _Layer())
    _settled_ledger(monkeypatch)
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    monkeypatch.setattr(peer_ssh, "_ACTIVE_HOLDERS", frozenset())
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "ensure_descriptor_dir", lambda _root: tmp_path)
    issued = iter(f"{n:012x}" for n in range(0xa1, 0x100))
    rising = peer_win_ssh.WindowsPeerSshHolder(
        link_id="link_win_sleep", alias="train31", local_dir=tmp_path / "peer", remote_door_dir=DOOR,
        next_session=lambda: next(issued), drive_root=tmp_path, door_port=lambda: 50222, main_port=lambda: 8765,
        ssh_executable=sys.executable, check_interval_sec=0.05, initial_backoff_sec=0.05, max_backoff_sec=0.1)
    sessions: list[str] = []
    rose_again = threading.Event()

    def rise_once(_bin: str, sess: str, door_port: int, _main: Any) -> tuple:
        sessions.append(sess)
        if len(sessions) > 1:
            rose_again.set()
            return rising._fail(REASON_SESSION_CLOSED, "test_done", "")
        rising._current_proc = proc = _exited()
        up = peer_ssh_exec.PeerSshSession("link_win_sleep", rising._link16, sess, "train31", "127.0.0.1:50111",
                                          f"{DOOR}/r-{rising._link16}-{sess}.sock", f"127.0.0.1:{door_port}",
                                          f"{DOOR}/door.sock", "", proc.pid, "2026-12-06T00:00:00Z")
        return up, proc, (lambda: "Timeout, server 10.0.0.5 not responding."), reader, None

    monkeypatch.setattr(rising, "_rise_once", rise_once)
    assert rising.start()
    try:
        assert rose_again.wait(5.0), rising.status()
    finally:
        rising.stop(timeout_sec=5.0)
    assert sessions[:2] == ["0000000000a1", "0000000000a2"] and rising.is_stopped()


@_WINDOWS
def test_live_channel_probe_verifies_the_real_listener_owner() -> None:
    from ouroboros.platform_layer import process_start_time, windows_tcp_owner

    for birth in (process_start_time(os.getpid()), "win-filetime:1"):
        listener = windows_tcp_owner.bind_windows_exclusive_loopback(0)
        got, thread = _door(listener, b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\n\r\n")
        endpoint = peer_win_ssh.peer_win_endpoint.WindowsChannelEndpoint(
            "link_probe", "0000000000a1", "0000000000a1", listener.getsockname()[1], os.getpid(), birth)
        try:
            result = peer_win_ssh.probe_windows_channel(endpoint, 5.0)
            thread.join(timeout=5)
        finally:
            listener.close()
        assert result[0] is (birth != "win-filetime:1"), result
        assert (b"host: peer.localhost" in bytes(got).lower()) is result[0]


@_WINDOWS
def test_live_resolution_takes_the_windows_feature_ssh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    feature = peer_win_ssh.windows_ssh_candidates()[0]
    if not pathlib.Path(feature).is_file():
        pytest.skip("the OpenSSH Client optional feature is not installed")
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    assert peer_win_ssh.resolve_windows_ssh(tmp_path) == feature  # real -V inside its kill-on-close Job
