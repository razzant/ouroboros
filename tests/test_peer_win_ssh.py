"""Windows opener SSH (``peer_win_ssh``): argv, environment, Job containment, stop, audits and rise rules.

Win32 calls are replaced by a recording layer so these rules run everywhere; the real ssh.exe against a
Linux peer is the qualification harness's job (research/90-windows-peer/qual).
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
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
    args = {"alias": "lab-peer", "local_port": 50111, "remote_door_sock": f"{DOOR}/door.sock",
            "remote_return_sock": f"{DOOR}/r-0123456789abcdef-0000000000a1.sock", "local_door_port": 50222, **kw}
    return build_windows_tunnel_argv(r"C:\Windows\System32\OpenSSH\ssh.exe", **args)


def _opts(argv: list[str]) -> list[str]:
    return [argv[i + 1] for i, tok in enumerate(argv) if tok == "-o"]


def test_tunnel_argv_carries_exactly_the_two_forwards() -> None:
    argv = _argv()
    assert argv[:4] == [r"C:\Windows\System32\OpenSSH\ssh.exe", "-N", "-T", "-v"] and argv[-1] == "lab-peer"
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
        dump = build_ssh_config_dump_argv("ssh.exe", alias="lab-peer", allow_identity_agent=agent)
        assert dump[:2] == ["ssh.exe", "-G"] and dump[-1] == "lab-peer" and not {"-L", "-R", "-v"} & set(dump)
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
    for argv in (_argv(), build_ssh_config_dump_argv("ssh.exe", alias="lab-peer")):
        opts = _opts(argv)
        guard = next(o for o in opts if o.startswith("IgnoreUnknown="))
        assert "LogVerbose" in guard.removeprefix("IgnoreUnknown=").split(",")
        assert opts.index(guard) < opts.index("LogVerbose=none")
    posix = build_master_argv("ssh", alias="box", control_socket="/tmp/peer/control")
    assert not any("LogVerbose" in token for token in posix)


def test_real_config_dump_shows_an_owner_log_verbose_switched_off(tmp_path: pathlib.Path) -> None:
    """F2 against real OpenSSH: the owner's ``LogVerbose *`` would tag every line; the tunnel's options win. The
    config guards its own ``LogVerbose`` (R5 F3), so a client older than 8.5 reads it too and reaches the skip only
    after the product command has run there."""
    ssh = shutil.which("ssh")
    if ssh is None:
        pytest.skip("no OpenSSH client")
    cfg = tmp_path / "config"
    cfg.write_text("IgnoreUnknown LogVerbose\nHost peerhost\n  HostName 127.0.0.1\n  LogVerbose *\n", encoding="utf-8")

    def log_verbose(argv: list[str]) -> list[str]:
        argv[1:1] = ["-F", str(cfg)]  # only this config: neither the owner's nor the system-wide one
        done = subprocess.run(argv, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
        assert done.returncode == 0, done.stderr
        return [line for line in done.stdout.splitlines() if line.startswith("logverbose ")]

    product = log_verbose(build_ssh_config_dump_argv(ssh, alias="peerhost"))
    control = log_verbose([ssh, "-G", "-o", "BatchMode=yes", "peerhost"])
    if not control:
        assert product == []
        pytest.skip("this OpenSSH predates LogVerbose (8.5)")
    assert control == ["logverbose *"] and product == ["logverbose none"]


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


def _audited(ours: dict[str, str], *texts: str) -> peer_win_ssh.ForwardAudit:
    """One rise attempt's stream audit after the drain read ``texts`` (byte-faithful, as the drain reads them; the
    drain's ``b""`` means its stream ended, so an empty text is no read)."""
    audit = peer_win_ssh.ForwardAudit(ours, 50111)
    for text in filter(None, texts):
        audit.feed(text.encode("utf-8", "surrogateescape"))
    return audit


def _stray(ours: dict[str, str], text: str) -> str:
    """The first forward line of ``text`` that is not ours, or one the stream audit cannot read; ``""`` if none."""
    stray = _audited(ours, text).state().stray
    return stray[0] if stray else ""


def _port_taken(text: str, port: int) -> bool:
    audit = peer_win_ssh.ForwardAudit(_ours(), port)
    audit.feed(text.encode("utf-8", "surrogateescape"))
    return audit.state().port_taken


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
    assert _stray(ours, _SETUP + _SUCCESS) == ""
    found = _stray(ours, _SETUP + stray + "\r\n" + _SUCCESS)
    assert found == stray


def test_verbose_audit_reads_only_complete_lines() -> None:
    growing = _SETUP + "debug1: Local connections to LOCALHOST:10"
    assert _stray(_ours(), growing) == ""
    done = growing + "80 forwarded to remote address socks:0\n"
    assert "LOCALHOST:1080" in _stray(_ours(), done)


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
    assert _stray(ours, stderr) == ""
    assert holder._await_reverse(_Proc(), lambda: stderr, _audited(ours, stderr)) is None
    other = _render(ours["success"].replace("Проекты", "Проекти") + "\r\n", raw)
    assert _stray(ours, stderr + other)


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
    # What a remote shell says about a command says nothing about the channel (ouroboros/peer_remote_cli.py reads it).
    shell = peer_win_ssh.classify_windows_ssh_failure("'/bin/sh' is not recognized as an internal or external command")
    assert (shell.reason, shell.subreason) == (REASON_SESSION_CLOSED, "")
    agent = peer_win_ssh.classify_windows_ssh_failure("Error connecting to agent: No such file or directory\n"
                                                      "Permission denied (publickey).", returncode=255)
    assert (agent.reason, agent.subreason) == (REASON_AUTH_REQUIRED, "agent_unavailable")
    refused = peer_win_ssh.classify_windows_ssh_failure(
        "Warning: remote port forwarding failed for listen path /d/r.sock", stage="forward")
    assert (refused.reason, refused.subreason) == (REASON_FORWARDING_REFUSED, "path_occupied")
    disabled = peer_win_ssh.classify_windows_ssh_failure(
        "channel 2: open failed: administratively prohibited: open failed", stage="probe")
    assert (disabled.reason, disabled.subreason) == (REASON_FORWARDING_REFUSED, "disabled")


class _WindowsEnviron(dict):
    """``os.environ`` as CPython keeps it on Windows: names stored upper-cased (``PATH``), read in any case."""

    def __init__(self, values: Any) -> None:
        super().__init__((str(name).upper(), value) for name, value in dict(values).items())

    def __getitem__(self, name: str) -> str:
        return super().__getitem__(name.upper())

    def __contains__(self, name: object) -> bool:
        return super().__contains__(str(name).upper())

    def get(self, name: str, default: Any = None) -> Any:
        return super().get(name.upper(), default)


@pytest.mark.parametrize("parent", ["this platform", "Windows"])
def test_environment_allowlist_is_case_insensitive_and_drops_secrets(monkeypatch: pytest.MonkeyPatch,
                                                                     tmp_path: pathlib.Path, parent: str) -> None:
    """ssh.exe receives each allowed variable once, named as the parent's ``os.environ`` names it: on Windows CPython
    keeps every name upper-cased (``PATH``, ``SYSTEMROOT``; ``env["Path"]`` was a KeyError there in run 6), and Windows
    reads names in any case. No secret passes in any case, and no environment switch widens the allowlist.
    ``ProgramData`` is kept (Gate 0: without it Winsock providers fail to load)."""
    for key in list(os.environ):
        monkeypatch.delenv(key, raising=False)
    for key, value in {"Path": r"C:\Windows\System32", "SystemRoot": r"C:\Windows", "UserProfile": r"C:\Users\u",
                       "ProgramData": r"C:\ProgramData", "OPENAI_API_KEY": "sk-secret", "Anthropic_Api_Key": "sk-a",
                       "OUROBOROS_WINDOWS_SSH_ENV": "inherit"}.items():
        monkeypatch.setenv(key, value)
    environ = os.environ if parent == "this platform" else _WindowsEnviron(os.environ)
    with monkeypatch.context() as scoped:
        scoped.setattr(os, "environ", environ)
        env = peer_win_ssh.build_windows_ssh_env(tmp_path)
    allowed = {name for name in environ if name.upper() in peer_win_ssh._WIN_ENV_ALLOW}
    assert {name for name in env if name.upper() in peer_win_ssh._WIN_ENV_ALLOW} == allowed  # the parent's spelling
    names = {name.upper(): value for name, value in env.items()}
    assert len(names) == len(env), env  # one spelling per name
    assert {name: names[name] for name in ("PATH", "SYSTEMROOT", "USERPROFILE", "PROGRAMDATA")} == {
        "PATH": r"C:\Windows\System32", "SYSTEMROOT": r"C:\Windows", "USERPROFILE": r"C:\Users\u",
        "PROGRAMDATA": r"C:\ProgramData"}
    assert not {"OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OUROBOROS_WINDOWS_SSH_ENV"} & set(names)
    assert (names["SSH_ASKPASS_REQUIRE"], names["DISPLAY"]) == ("never", "")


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
        link_id="link_win_rise", alias="lab-peer", local_dir=tmp_path / "peer", remote_door_dir=DOOR,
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
    holder._raw_alias = "lab-peer"
    monkeypatch.setattr(peer_win_ssh, "_run_helper", lambda *_a, **_k: peer_ssh_exec.PeerSshCommandResult(
        0, "hostname h\nremoteforward /x.sock /y.sock\n", ""))
    failure = holder._config_forwards_failure("ssh.exe")
    assert failure is not None and failure.reason == REASON_SSH_CONFIG_FORWARDS and "/x.sock" in failure.detail


def test_windows_holder_never_multiplexes_commands(tmp_path: pathlib.Path) -> None:
    assert _holder(tmp_path, []).run_command(["ouroboros", "link", "show"]).reason == REASON_SESSION_NOT_UP


def test_reverse_forward_needs_the_exact_reply_for_our_socket(tmp_path: pathlib.Path) -> None:
    """C3: only ``remote forward success for: listen <our return socket>:-2, connect 127.0.0.1:<door>`` counts,
    and a forward line read together with that reply, before anything is published, still refuses."""
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    ours = _ours()

    def wait(text: str) -> Any:
        return holder._await_reverse(_Proc(), lambda: text, _audited(ours, text))

    assert wait(_SETUP + _SUCCESS) is None
    loose = wait(_SETUP + "debug1: remote forward success for: listen 8022, connect 127.0.0.1:8765\n")
    assert (loose.reason, loose.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    refused = wait(_SETUP + f"Warning: remote port forwarding failed for listen path {_RETURN}\n")
    assert refused.reason == REASON_FORWARDING_REFUSED
    assert wait(_SETUP).subreason == "forward_timeout"
    late = wait(_SETUP + _SUCCESS + "Allocated port 40123 for remote forward to x:22\r\n")
    assert late.reason == REASON_SSH_CONFIG_FORWARDS and "Allocated port 40123" in late.detail


def test_reverse_reply_must_name_our_socket_in_its_exact_case(tmp_path: pathlib.Path) -> None:
    """A4: sshd's reply for a socket path that differs from ours only in case is another socket."""
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    other = "debug1: remote forward success for: listen /d/R-1-2.sock:-2, connect 127.0.0.1:50222"
    assert _stray(_ours(), _SETUP + other + "\r\n") == other
    failure = holder._await_reverse(_Proc(), lambda: _SETUP + other + "\r\n", _audited(_ours(), _SETUP + other + "\r\n"))
    assert failure is not None and failure.reason == REASON_SSH_CONFIG_FORWARDS


def test_reverse_reply_counts_only_after_ssh_requested_our_socket(tmp_path: pathlib.Path) -> None:
    """A4: sshd's success for our socket counts only together with ssh's own line requesting that forward."""
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    unrequested = _SETUP.replace(_ours()["remote"] + "\r\n", "") + _SUCCESS
    failure = holder._await_reverse(_Proc(), lambda: unrequested, _audited(_ours(), unrequested))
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
    assert _stray(_ours(), f"{banner}\r\n{_SETUP}{_SUCCESS}") == ""
    holder = _holder(tmp_path, [])
    holder._connect_timeout_sec, holder._forward_timeout_sec = 0.3, 0.3
    proc = _Proc()
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(
        windows_tcp_owner=SimpleNamespace(loopback_listener_owners=lambda port: {proc.pid})))
    reader = SimpleNamespace(join=lambda timeout=None: None)
    audit = _audited(_ours(), f"{banner}\r\n{_SETUP}")
    assert holder._await_tunnel(proc, lambda: f"{banner}\r\n{_SETUP}", reader, local_port=50111, audit=audit) is None
    audit.feed(_SUCCESS.encode())
    assert holder._await_reverse(proc, lambda: f"{banner}\r\n{_SETUP}{_SUCCESS}", audit) is None


def test_an_unreadable_forward_line_fails_closed_without_blaming_the_config(tmp_path: pathlib.Path) -> None:
    """Audit wording: a debug1 forward line in a form this audit does not know refuses the channel as
    unconfirmed; only a well-formed foreign forward reads as the SSH config's own."""
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    odd = "debug1: Local forwarding listening on 127.0.0.1 port 50111 (IPv4)\r\n"
    failure = holder._await_reverse(_Proc(), lambda: _SETUP + odd + _SUCCESS, _audited(_ours(), _SETUP + odd + _SUCCESS))
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "forwards_unconfirmed")
    assert failure.detail.startswith("could not confirm the forward list: debug1: Local forwarding listening on")
    foreign = _SETUP + "debug1: Local forwarding listening on 127.0.0.1 port 18765.\r\n" + _SUCCESS
    assert holder._await_reverse(_Proc(), lambda: foreign, _audited(_ours(), foreign)).subreason == "verbose_audit"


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
    assert _stray(ours, text) == ""
    assert holder._await_reverse(_Proc(), lambda: text, _audited(ours, text)) is None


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
    assert _stray(ours, text) == foreign
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    failure = holder._await_reverse(_Proc(), lambda: text, _audited(ours, text))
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
    text = _SETUP + odd + "\r\n" + _SUCCESS
    assert _stray(_ours(), text) == odd
    failure = holder._await_reverse(_Proc(), lambda: text, _audited(_ours(), text))
    assert failure is not None
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "forwards_unconfirmed")


def test_f2_a_tagged_port_error_still_reads_as_a_taken_port() -> None:
    """F2: forced, an ``error_f`` line carries its function inside the tag instead of before the message."""
    taken = "channels.c:channel_setup_fwd_listener_tcpip():4120 (pid=4242): cannot listen to port: 50111\r\n"
    assert _port_taken(taken, 50111) and not _port_taken(taken, 50112)
    assert _port_taken("channel_setup_fwd_listener_tcpip: cannot listen to port: 50111\r\n", 50111)


def test_f3_our_request_seen_earlier_in_the_attempt_counts_past_the_kept_tail(tmp_path: pathlib.Path) -> None:
    """F3: the drain keeps only the last 32 KiB of stderr. ssh's own ``-R`` request, read once in this attempt,
    still counts when more ordinary diagnostics than that arrive before sshd's exact reply."""
    ours = _ours()
    keep = peer_ssh_exec._STDERR_BUFFER_MAX_BYTES
    noise = "".join(f"debug1: channel 0: ordinary diagnostics {i:06d}\r\n" for i in range(1000))
    stream = _SETUP + noise + _SUCCESS
    tail = stream[-keep:]
    assert len(noise) > keep and ours["remote"] not in tail and ours["success"] in tail
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.5
    chunks = [stream[i:i + 16384] for i in range(0, len(stream), 16384)]  # as the drain reads it
    assert holder._await_reverse(_Proc(), lambda: tail, _audited(ours, *chunks)) is None
    unrequested = holder._await_reverse(_Proc(), lambda: tail, _audited(ours, tail))  # never read the request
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
    feeds: list[Any] = []
    starts = iter([setup, ""])  # the first attempt reads the request while its listener is awaited, the second never

    def drain(_proc: Any, audit: Any = None) -> tuple:
        audit.attach(lambda: b"", lambda _chunk: None)  # the drain's reader: its pipe holds nothing at the decision
        feeds.append(audit.feed)
        if start := next(starts):
            audit.feed(start.encode())
        return (lambda: tail), SimpleNamespace(join=lambda timeout=None: None)

    def probe(*_a: Any) -> tuple:
        feeds[-1]((noise + ours["success"] + "\r\n").encode())  # more than the kept tail, then sshd's reply
        return True, ""

    monkeypatch.setattr(peer_win_ssh, "_free_loopback_port", lambda _exclude: 50111)
    monkeypatch.setattr(peer_win_ssh, "probe_windows_channel", probe)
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
    assert _audited(_ours(), text).state() == _audited(_ours(), _SETUP + _SUCCESS).state()
    assert _stray(_ours(), text) == ""
    assert holder._await_reverse(_Proc(), lambda: text, _audited(_ours(), text)) is None


def test_tunnel_wait_requires_the_listener_to_be_this_ssh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _holder(tmp_path, [])
    holder._connect_timeout_sec, holder._forward_timeout_sec = 0.2, 0.1
    owners: dict[str, set] = {"now": {777}}
    tcp = SimpleNamespace(loopback_listener_owners=lambda port: owners["now"])
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(windows_tcp_owner=tcp))
    reader = SimpleNamespace(join=lambda timeout=None: None)

    def wait(text: str) -> Any:
        return holder._await_tunnel(_Proc(), lambda: text, reader, local_port=50111, audit=_audited(_ours(), text))

    assert wait("").subreason == "local_port_taken"
    owners["now"] = {4242}
    assert wait(_SETUP) is None
    for taken in ("bind [127.0.0.1]:50111: Address already in use", "Could not request local forwarding.",
                  "channel_setup_fwd_listener_tcpip: cannot listen to port: 50111"):  # channels.c, ssh.c
        assert wait(f"{_SETUP}{taken}\r\n").subreason == "local_port_taken"
    stray = "debug1: Local connections to LOCALHOST:1080 forwarded to remote address socks:0\n"
    assert wait(stray).reason == REASON_SSH_CONFIG_FORWARDS


def _quiet_rise(monkeypatch: pytest.MonkeyPatch, holder: peer_win_ssh.WindowsPeerSshHolder) -> None:
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    monkeypatch.setattr(peer_win_ssh, "_windows_ssh_banner", lambda *_a: BANNER.strip())
    monkeypatch.setattr(peer_win_ssh, "_settle_prior_generation_masters", lambda *_a, **_k: [])
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "sweep_dead_descriptors", lambda *_a, **_k: [])
    monkeypatch.setattr(holder, "_config_forwards_failure", lambda _bin: None)


def test_rise_keeps_auditing_forwards_until_the_descriptor_is_published(tmp_path: pathlib.Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """C3 ordering: the ``-L`` listener is ours and the door answers, then a forward line is read before the
    ``-R`` reply is decided: refused, killed, never published."""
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
    feeds: list[Any] = []

    def drain(_proc: Any, audit: Any = None) -> tuple:
        feeds.append(audit.feed)
        audit.feed(setup.encode())
        return (lambda: setup + later), SimpleNamespace(join=lambda timeout=None: None)

    def probe(*_a: Any) -> tuple:
        feeds[-1](later.encode())  # read once the door answered, before the -R reply is decided
        return True, ""

    published: list[Any] = []
    torn: list[Any] = []
    monkeypatch.setattr(peer_win_ssh, "_free_loopback_port", lambda _exclude: 50111)
    monkeypatch.setattr(peer_win_ssh, "probe_windows_channel", probe)
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(
        windows_tcp_owner=SimpleNamespace(loopback_listener_owners=lambda port: {proc.pid}),
        process_start_time=lambda pid: "win-filetime:1"))
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "write_descriptor", lambda _root, ep: published.append(ep))
    monkeypatch.setattr(holder, "_spawn_master", lambda _argv, _env: proc)
    monkeypatch.setattr(holder, "_start_stderr_drain", drain)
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
    monkeypatch.setattr(holder, "_start_stderr_drain",
                        lambda _p, _f=None: (lambda: "", SimpleNamespace(join=lambda timeout=None: None)))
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
             child: str = f"import sys; sys.stderr.write({BANNER!r})", wrap: Any = None,
             spawned: Any = None, refuse: Any = None) -> None:
    """``spawn_supervised`` with its real failure shape: on_spawn runs; on any error the child is killed and
    ``RuntimeError`` is raised from that error, its pipes left as the real one leaves them (open). By default
    the child prints the Win32-OpenSSH banner; ``wrap(proc)`` may replace its streams first. ``spawned`` records
    ``("spawn", popen_kwargs)`` per call; ``refuse`` is raised as ``Popen`` raises it (no process created)."""
    from ouroboros import process_custody

    def spawn_supervised(argv: list[str], *, on_spawn: Any, **_kw: Any) -> subprocess.Popen:
        if spawned is not None:
            spawned.append(("spawn", _kw))
        if refuse is not None:
            raise refuse
        proc = subprocess.Popen([sys.executable, "-c", child],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if wrap is not None:
            wrap(proc)
        try:
            on_spawn(proc)
            if record_fails:
                raise OSError("owned-process ledger unwritable")
        except Exception as exc:
            proc.kill()
            proc.wait()
            raise RuntimeError(f"spawned process could not enter durable custody: {exc}") from exc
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
        peer_win_ssh._windows_ssh_banner(str(ssh), tmp_path, lambda _closing: False)
    layer = _Layer()
    _custody(monkeypatch, layer)
    answers = iter([False] + [True] * 8)  # the stop arrives while ssh.exe is still suspended
    with pytest.raises(peer_win_ssh.WindowsSshSpawnStopped):
        peer_win_ssh._windows_ssh_banner(str(ssh), tmp_path, lambda _closing: next(answers))
    assert peer_win_ssh._VERSION_CACHE == {} and not [c for c in layer.calls if c[0] == "resume"]
    assert ("close", "job-1") in layer.calls
    assert peer_win_ssh._windows_ssh_banner(str(ssh), tmp_path, lambda _closing: False) == BANNER.strip()
    assert list(peer_win_ssh._VERSION_CACHE.values()) == [BANNER.strip()]


def test_version_probe_asks_again_after_a_failed_answer(tmp_path: pathlib.Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """N1, G4: an ``ssh.exe -V`` that exited non-zero may have failed in passing. It reads as no answer at all (a
    retryable refusal, neither "not OpenSSH" nor a version), is not cached, and the next resolve gets the real one."""
    ssh = tmp_path / "ssh.exe"
    ssh.write_text("", encoding="utf-8")
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    _custody(monkeypatch, _Layer(), child="import sys; sys.exit(1)")
    with pytest.raises(peer_win_ssh.WindowsSshVersionUnread):
        peer_win_ssh._windows_ssh_banner(str(ssh), tmp_path, lambda _closing: False)
    assert peer_win_ssh._VERSION_CACHE == {}
    _custody(monkeypatch, _Layer())
    assert peer_win_ssh._windows_ssh_banner(str(ssh), tmp_path, lambda _closing: False) == BANNER.strip()


def test_a_refused_contained_spawn_closes_its_pipes_and_is_not_current(tmp_path: pathlib.Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    """N2: custody refuses the new ssh.exe after Popen (the ledger write fails). Its pipes are closed and, its end
    confirmed, the failed rise leaves no current process behind."""
    holder = _holder(tmp_path, [])
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    _custody(monkeypatch, _Layer(), record_fails=True)
    monkeypatch.setattr(peer_win_ssh, "_lend_door", lambda _port: None, raising=False)  # the door is lent (R8)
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
        assert peer_win_ssh._windows_ssh_banner(sys.executable, tmp_path, lambda _closing: False) == BANNER.strip()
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
    assert list(peer_win_ssh._VERSION_CACHE.values()) == [BANNER.strip()]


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
    found, version, refused = peer_win_ssh.resolve_windows_ssh_for_command(tmp_path, str(tmp_path / "absent.exe"),
                                                                           lambda _closing: False)
    assert found is None and version is None and refused.reason == peer_ssh_exec.REASON_SSH_NOT_FOUND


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
        link_id="link_win_sleep", alias="lab-peer", local_dir=tmp_path / "peer", remote_door_dir=DOOR,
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
        link_id="link_win_sleep", alias="lab-peer", local_dir=tmp_path / "peer", remote_door_dir=DOOR,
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
        up = peer_ssh_exec.PeerSshSession("link_win_sleep", rising._link16, sess, "lab-peer", "127.0.0.1:50111",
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
def test_live_resolution_follows_the_product_rule(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """G5: on this machine's real clients, resolution (real ``-V`` inside its kill-on-close Job) picks what the rule
    says: System32 then %ProgramFiles%\\OpenSSH, the first reporting OpenSSH for Windows 7.7 or later; with only an
    older one installed it refuses with the update sentence. The expectation reads each ``-V`` independently."""
    expected, older = None, ""
    for candidate in peer_win_ssh.windows_ssh_candidates():
        if not pathlib.Path(candidate).is_file():
            continue
        done = subprocess.run([candidate, "-V"], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
        found = re.search(r"OpenSSH_for_Windows_(\d+)\.(\d+)", done.stdout + done.stderr)
        if found and (int(found[1]), int(found[2])) >= (7, 7):
            expected = candidate
            break
        older = older or (found[0] if found else "")
    if expected is None and not older:
        pytest.skip("no Win32-OpenSSH client in System32 or %ProgramFiles%\\OpenSSH")
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    if expected is None:
        with pytest.raises(peer_win_ssh.WindowsSshTooOld):
            peer_win_ssh.resolve_windows_ssh(tmp_path)
        return
    assert peer_win_ssh.resolve_windows_ssh(tmp_path) == expected


# Round 5 (FIX-BRIEF-4, Opus wave 4). ssh.exe's stderr as a real pipe the holder's own drain reads: ``read1`` hands
# out what was written and blocks when nothing is queued, ``take`` (``_read_ready``'s stand-in) never waits, so a test
# knows when every byte it wrote was handled. ``hold`` (round 7) runs on each chunk once it has left the pipe, before
# the reader has it: where Astra's sequence pauses the reader. ``stall`` (round 7) keeps the drain's own thread from
# reading what is queued (``read1`` waits, ``take`` finds nothing); every other thread still reads it.
class _Pipe:
    def __init__(self) -> None:
        self._queue, self._eof, self._asking = bytearray(), False, False
        self._cond = threading.Condition()
        self.closed = threading.Event()
        self.hold: Any = None
        self.stall = False

    def _stalled(self) -> bool:
        return self.stall and threading.current_thread().name.startswith("peer-ssh-stderr")

    def write(self, text: str) -> None:
        with self._cond:
            self._queue += text.encode("utf-8", "surrogateescape")
            self._asking = False
            self._cond.notify_all()

    def end(self) -> None:
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def _hand_out(self, size: int) -> bytes:
        n = len(self._queue) if size is None or size < 0 else min(size, len(self._queue))
        chunk = bytes(self._queue[:n])
        del self._queue[:n]
        return chunk

    def _held(self, chunk: bytes) -> bytes:
        if chunk and self.hold is not None:
            self.hold(chunk)
        return chunk

    def read1(self, size: int = -1) -> bytes:
        with self._cond:
            while (not self._queue or self._stalled()) and not self._eof:
                self._asking = True
                self._cond.notify_all()
                self._cond.wait()
            chunk = self._hand_out(size)
        return self._held(chunk)

    def take(self) -> Any:
        """What is queued now (``b""``: nothing yet), ``None`` once the stream ended and nothing is left."""
        with self._cond:
            if not self._queue or self._stalled():
                if self._eof and not self._queue:
                    return None
                self._asking = True
                self._cond.notify_all()
                return b""
            chunk = self._hand_out(16384)
        return self._held(chunk)

    def read_through(self) -> bool:
        """The drain asked for more after everything written so far: each earlier chunk was handled."""
        with self._cond:
            return self._asking and not self._queue

    def wait_read_through(self, timeout: float = 10.0) -> None:
        with self._cond:
            assert self._cond.wait_for(lambda: self._asking and not self._queue, timeout)

    def close(self) -> None:
        self.closed.set()


class _PipedProc:
    def __init__(self, pid: int = 4242) -> None:
        self.pid, self.returncode, self.stderr = pid, None, _Pipe()

    def poll(self) -> Any:
        return self.returncode


_RISE_RETURN = f"{DOOR}/r-0123456789abcdef-0000000000a1.sock"
# More ordinary diagnostics than the drain keeps (peer_ssh_exec._STDERR_BUFFER_MAX_BYTES, 32 KiB).
_NOISE = "".join(f"debug1: channel 0: ordinary diagnostics {i:06d}\r\n" for i in range(1000))


def _rise_ours() -> dict[str, str]:
    return peer_win_ssh.windows_forward_lines(local_port=50111, remote_door_sock=f"{DOOR}/door.sock",
                                              remote_return_sock=_RISE_RETURN, door_port=50222)


def _rise_setup(ours: dict[str, str]) -> str:
    return "".join(f"{ours[k]}\r\n" for k in ("local", "remote", "listening"))


def _piped_rise(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, *, before_door: str,
                during_door: str = "", probe_answer: tuple = (True, ""), seen: list | None = None,
                holder: Any = None, establish: bool = False) -> tuple[Any, list[Any], list[Any]]:
    """One ``_rise_once`` over the real stderr drain: ``before_door`` is written at spawn, ``during_door`` while the
    peer's door is checked (which answers ``probe_answer``). The ``-L`` listener counts as this ssh.exe's only once the
    drain read everything written before it. Returns ``(failure, published descriptors, torn-down processes)``;
    ``seen`` receives the holder. ``holder``: that of an earlier attempt; ``establish``: the whole attempt, its
    configuration check and descriptor sweep before the rise."""
    holder = holder or _holder(tmp_path, ["0000000000a1"] if establish else [])
    if seen is not None:
        seen.append(holder)
    if establish:
        if (started := holder._validate_configuration()) is not None:
            return started, [], []
        monkeypatch.setattr(peer_win_ssh, "_windows_ssh_banner", lambda *_a: BANNER.strip())
        monkeypatch.setattr(peer_win_ssh, "_settle_prior_generation_masters", lambda *_a, **_k: [])
        monkeypatch.setattr(holder, "_config_forwards_failure", lambda _bin: None)
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    holder._forward_timeout_sec = 0.5
    proc = _PipedProc()
    ready = {"reads": 0}

    def owners(_port: int) -> set:
        if proc.stderr.read_through():
            ready["reads"] += 1
        return {proc.pid} if ready["reads"] >= 2 else set()

    def probe(_endpoint: Any, _timeout: float) -> tuple:
        proc.stderr.write(during_door)
        proc.stderr.wait_read_through()
        return probe_answer

    published: list[Any] = []
    torn: list[Any] = []
    monkeypatch.setattr(peer_win_ssh, "_read_ready", lambda stream: stream.take(), raising=False)
    monkeypatch.setattr(peer_win_ssh, "_free_loopback_port", lambda _exclude: 50111)
    monkeypatch.setattr(peer_win_ssh, "probe_windows_channel", probe)
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(
        windows_tcp_owner=SimpleNamespace(loopback_listener_owners=owners), process_start_time=lambda pid: "win-filetime:1"))
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "write_descriptor", lambda _root, ep: published.append(ep))
    monkeypatch.setattr(holder, "_spawn_master", lambda _argv, _env: proc)
    monkeypatch.setattr(holder, "_teardown_master", lambda p, graceful: torn.append(p) or True)
    proc.stderr.write(before_door)
    try:
        failure = (holder._establish_rise() if establish
                   else holder._rise_once(sys.executable, "0000000000a1", 50222, 8765))[4]
    finally:
        proc.stderr.end()
    return failure, published, torn


def test_r5_f1_a_foreign_forward_that_scrolls_out_of_the_kept_tail_during_the_door_check_is_refused(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F1 (Astra wave 4, high): a ProxyJump hop's forward line arrives while the peer's door is checked, and more
    ordinary diagnostics than the drain keeps follow it before sshd's reply. Each line is judged as the drain reads
    it, so the channel is refused and never published."""
    ours = _rise_ours()
    hop = "debug1: Local connections to LOCALHOST:1080 forwarded to remote address socks:0\r\n"
    assert len(_NOISE) > peer_ssh_exec._STDERR_BUFFER_MAX_BYTES
    failure, published, torn = _piped_rise(tmp_path, monkeypatch, before_door=_rise_setup(ours),
                                           during_door=hop + _NOISE + ours["success"] + "\r\n")
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    assert "LOCALHOST:1080" in failure.detail and published == [] and len(torn) == 1


def test_r5_f2_sshd_reply_read_before_the_door_check_still_counts_after_more_than_the_kept_tail(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F2 (Astra wave 4): ssh's ``-R`` request and sshd's exact reply were read in this attempt before the door
    check; the ordinary diagnostics after them do not turn the rise into ``forward_timeout``."""
    ours = _rise_ours()
    failure, published, torn = _piped_rise(tmp_path, monkeypatch,
                                           before_door=_rise_setup(ours) + ours["success"] + "\r\n",
                                           during_door=_NOISE)
    assert failure is None and len(published) == 1 and torn == []


@pytest.mark.parametrize("banner", [
    "Notice: forwarding here is audited by ssh_init_forwarding():1993. Local connections to the build farm are logged.",
    "Policy (ops): see channels.c:channel_setup_fwd_listener_tcpip():4120 - Allocated port numbers are recorded.",
])
def test_r5_f4_a_banner_naming_a_log_tag_mid_line_is_not_a_forward(tmp_path: pathlib.Path,
                                                                  monkeypatch: pytest.MonkeyPatch, banner: str) -> None:
    """F4 (Astra wave 4): an owner LogVerbose tag sits only at the start of a message (``debug1: `` then the tag).
    A server banner that names one mid-line, followed by forward words, is ordinary text and the channel rises."""
    assert _stray(_ours(), f"{banner}\r\n{_SETUP}{_SUCCESS}") == ""
    ours = _rise_ours()
    failure, published, _torn = _piped_rise(tmp_path, monkeypatch,
                                            before_door=f"{banner}\r\n{_rise_setup(ours)}{ours['success']}\r\n")
    assert failure is None and len(published) == 1


def test_r5_opus1_a_long_banner_line_full_of_tag_shapes_is_judged_quickly() -> None:
    """Opus wave 4 (1): the tag check is linear. A 66 KB banner line that repeats ``x():1`` with no forward in it
    used to backtrack over every pair of positions (about two seconds per check on this Mac)."""
    banner = "x():1 " * 11000
    started = time.monotonic()
    assert _stray(_ours(), f"{banner}\r\n{_SETUP}{_SUCCESS}") == ""
    assert time.monotonic() - started < 0.5
    started = time.monotonic()  # the classifier itself, on the whole line and with spaces in the file part (G3)
    for line in (banner, "x y():1 (" * 11000, "debug1: a b:f():1 (" * 9000):
        assert peer_win_ssh._classify_line(line)[0] == ""
    assert time.monotonic() - started < 0.5


# F5: the ``ssh -V`` banner of each Win32-OpenSSH source tag (version.h: SSH_RELEASE, plus the LibreSSL suffix).
# From v9.8.3.0 on, SSH_RELEASE ends with SSH_WINDOWS_BANNER " Win32-OpenSSH-GitHub" (Opus wave 5, A2).
_WIN32_BANNERS = {
    "7.7p1": "OpenSSH_for_Windows_7.7p1, LibreSSL 2.6.5",
    "8.1p1": "OpenSSH_for_Windows_8.1p1, LibreSSL 3.0.2",
    "8.6p1": "OpenSSH_for_Windows_8.6p1, LibreSSL 3.4.3",
    "8.9p1": "OpenSSH_for_Windows_8.9p1, LibreSSL 3.4.3",
    "9.5p1": "OpenSSH_for_Windows_9.5p1, LibreSSL 3.8.2",
    "9.5p2": "OpenSSH_for_Windows_9.5p2, LibreSSL 3.8.2",
    "9.8p2": "OpenSSH_for_Windows_9.8p2 Win32-OpenSSH-GitHub, LibreSSL 4.0.0",
    "10.0p2": "OpenSSH_for_Windows_10.0p2 Win32-OpenSSH-GitHub, LibreSSL 4.0.0",
    "10.4p1": "OpenSSH_for_Windows_10.4p1 Win32-OpenSSH-GitHub, LibreSSL 4.1.0",
}


def _version_rise(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, banner: str) -> tuple[Any, list[list[str]]]:
    """``_establish_rise`` with ``ssh -V`` answering ``banner``; ``ssh -G`` reports a forward, which ends the rise
    before any spawn. Returns the failure and every helper argv after ``-V``."""
    calls: list[list[str]] = []

    def run_helper(argv: list[str], *_a: Any, **_k: Any) -> PeerSshCommandResult:
        if argv[1:] == ["-V"]:
            return PeerSshCommandResult(0, "", banner + "\r\n")
        calls.append(argv)
        return PeerSshCommandResult(0, "hostname h\nlocalforward [127.0.0.1]:1 [x]:2\n", "")

    monkeypatch.setattr(peer_win_ssh, "_run_helper", run_helper)
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    _settled_ledger(monkeypatch)
    holder = _holder(tmp_path, ["0000000000a1"])
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    monkeypatch.setattr(holder, "_spawn_master", lambda *_a: pytest.fail("no ssh.exe may start"))
    return holder._establish_rise()[4], calls


@pytest.mark.parametrize("banner", ["OpenSSH_for_Windows_7.6p1, LibreSSL 2.6.4", "OpenSSH_for_Windows_7.1p1"])
def test_r5_f5_an_older_win32_openssh_is_refused_before_any_connection(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, banner: str) -> None:
    """F5: below OpenSSH for Windows 7.7 (the oldest source tag whose forward path this channel was checked against)
    the holder refuses before ``ssh -G`` or any connection, naming what it found, what it needs and how to update."""
    failure, calls = _version_rise(tmp_path, monkeypatch, banner)
    assert calls == [] and failure is not None
    assert (failure.reason, failure.subreason) == (peer_ssh_exec.REASON_SSH_TOO_OLD, "")
    assert "7.7" in failure.detail and "Win32-OpenSSH" in failure.detail and "Windows Update" in failure.detail
    assert banner.split(",")[0] in failure.detail
    link_error = __import__("ouroboros.peer_ssh_manager", fromlist=["x"])._ssh_failure_to_link_error(
        failure.reason, failure.subreason, failure.detail, alias="lab-peer")
    assert (link_error.code, link_error.status) == ("ssh_too_old", 503) and str(link_error) == failure.detail


@pytest.mark.parametrize("version", list(_WIN32_BANNERS))
def test_r5_f5_each_supported_version_gets_only_the_options_it_knows(tmp_path: pathlib.Path,
                                                                    monkeypatch: pytest.MonkeyPatch, version: str) -> None:
    """F5 and Opus wave 4 (3): every in-box and MSI version from 7.7 on rises, and gets exactly the options its
    readconf.c knows (SessionType and ForkAfterAuthentication from 8.7, LogVerbose from 8.5; RemoteCommand,
    RequestTTY and the rest in every tag) without an ``IgnoreUnknown`` of ours, so the owner's own
    ``IgnoreUnknown`` (readconf.c keeps the first value) still covers options like ``UseKeychain``."""
    failure, calls = _version_rise(tmp_path, monkeypatch, _WIN32_BANNERS[version])
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "config")
    (dump,) = calls
    opts = _opts(dump)
    major, minor = (int(p) for p in version.split("p")[0].split("."))
    assert not any(o.startswith("IgnoreUnknown") for o in opts)
    assert ("SessionType=none" in opts) is ((major, minor) >= (8, 7))
    assert ("ForkAfterAuthentication=no" in opts) is ((major, minor) >= (8, 7))
    assert ("LogVerbose=none" in opts) is ((major, minor) >= (8, 5))
    for always in ("RemoteCommand=none", "RequestTTY=no", "ClearAllForwardings=no", "ExitOnForwardFailure=no",
                   "StrictHostKeyChecking=yes", "BatchMode=yes", "ControlMaster=no"):
        assert always in opts


def test_r5_opus3_a_windows_one_shot_command_keeps_the_owner_s_ignore_unknown(tmp_path: pathlib.Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Opus wave 4 (3): a one-shot command (pairing, remote checks) on Windows gets the same version-gated options,
    so an owner's ``IgnoreUnknown UseKeychain`` still covers ``UseKeychain yes``. POSIX keeps its guard."""
    monkeypatch.setattr(peer_win_ssh, "_run_helper",
                        lambda argv, *_a, **_k: PeerSshCommandResult(0, "", _WIN32_BANNERS["9.5p2"] + "\r\n"))
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    monkeypatch.setattr(peer_ssh, "IS_WINDOWS", True)
    ran: list[list[str]] = []
    monkeypatch.setattr(peer_ssh_exec, "run_bounded_command",
                        lambda argv, **_k: ran.append(argv) or PeerSshCommandResult(0, "ok", ""))
    done = peer_ssh.run_ssh_command("lab-peer", ["ouroboros", "link", "show"], drive_root=tmp_path,
                                    ssh_executable=sys.executable)
    assert done.ok and len(ran) == 1
    opts = _opts(ran[0])
    assert not any(o.startswith("IgnoreUnknown") for o in opts) and "SessionType=default" in opts
    assert any(o.startswith("IgnoreUnknown=") for o in _opts(peer_ssh_exec.build_oneshot_command_argv(
        "ssh", alias="box", remote_command="true")))


def test_r5_f5_a_windows_one_shot_command_refuses_an_older_client_in_the_same_words(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F5: pairing and remote checks run one-shot. An older client is refused before any connection, and the owner
    API error (``ssh_too_old``) carries the holder's own sentence: found, needed, how to update."""
    from ouroboros import peer_ssh_manager
    from ouroboros.peer_link_store import PeerLinkError

    monkeypatch.setattr(peer_win_ssh, "_run_helper", lambda argv, *_a, **_k: PeerSshCommandResult(
        0, "", "OpenSSH_for_Windows_7.6p1, LibreSSL 2.6.4\r\n"))
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    monkeypatch.setattr(peer_ssh, "IS_WINDOWS", True)
    monkeypatch.setattr(peer_ssh_exec, "run_bounded_command", lambda *_a, **_k: pytest.fail("no ssh.exe may connect"))
    done = peer_ssh.run_ssh_command("lab-peer", ["ouroboros", "link", "show"], drive_root=tmp_path,
                                    ssh_executable=sys.executable)
    assert (done.ok, done.reason) == (False, peer_ssh_exec.REASON_SSH_TOO_OLD)
    assert done.stderr == peer_win_ssh.windows_ssh_too_old("OpenSSH_for_Windows_7.6p1, LibreSSL 2.6.4")
    with pytest.raises(PeerLinkError) as refused:
        peer_ssh_manager._parse_remote_cli_result(done, alias="lab-peer")
    assert (refused.value.code, refused.value.status, str(refused.value)) == ("ssh_too_old", 503, done.stderr)
    assert "OpenSSH_for_Windows_7.6p1" in done.stderr and "7.7 or later" in done.stderr


def _local_openssh() -> tuple[str, tuple[int, int]]:
    ssh = shutil.which("ssh")
    if ssh is None:
        pytest.skip("no OpenSSH client")
    done = subprocess.run([ssh, "-V"], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
    # Portable OpenSSH says "OpenSSH_9.6p1", Win32-OpenSSH "OpenSSH_for_Windows_9.5p2" (version.h SSH_RELEASE).
    found = re.search(r"OpenSSH_(?:for_Windows_)?(\d+)\.(\d+)", done.stderr + done.stdout)
    if found is None:
        pytest.skip("not an OpenSSH client")
    return ssh, (int(found[1]), int(found[2]))


def test_r5_opus3_real_openssh_honours_the_owner_s_ignore_unknown_only_without_our_guard(tmp_path: pathlib.Path) -> None:
    """Opus wave 4 (3) against real OpenSSH: an owner config that guards its own unknown option. Our guard (the first
    ``IgnoreUnknown`` wins) makes ssh refuse that config; the version-gated options leave the owner's guard working."""
    ssh, version = _local_openssh()
    cfg = tmp_path / "config"
    cfg.write_text("Host peerhost\n  HostName 127.0.0.1\n  IgnoreUnknown UseKeychain,OuroborosR5Only\n"
                   "  UseKeychain yes\n  OuroborosR5Only yes\n", encoding="utf-8")

    def dump(argv: list[str]) -> subprocess.CompletedProcess:
        argv[1:1] = ["-F", str(cfg)]
        return subprocess.run(argv, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)

    guarded = dump(build_ssh_config_dump_argv(ssh, alias="peerhost"))
    assert guarded.returncode != 0 and "ouroborosr5only" in guarded.stderr.lower()
    gated = dump(build_ssh_config_dump_argv(ssh, alias="peerhost", client_version=version))
    assert gated.returncode == 0, gated.stderr


def test_r5_f5_real_openssh_takes_the_version_gated_tunnel_options(tmp_path: pathlib.Path) -> None:
    """F5 against real OpenSSH: the options gated by this client's own version parse, and switch off an owner
    ``LogVerbose`` where the client has the option (8.5 and later)."""
    ssh, version = _local_openssh()
    cfg = tmp_path / "config"
    cfg.write_text("IgnoreUnknown LogVerbose\nHost peerhost\n  HostName 127.0.0.1\n  LogVerbose *\n", encoding="utf-8")
    argv = build_ssh_config_dump_argv(ssh, alias="peerhost", client_version=version)
    argv[1:1] = ["-F", str(cfg)]
    done = subprocess.run(argv, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
    assert done.returncode == 0, done.stderr
    shown = [line for line in done.stdout.splitlines() if line.startswith("logverbose ")]
    assert shown == (["logverbose none"] if version >= (8, 5) else [])


# The tag an owner LogVerbose pattern puts before a message, as each Win32-OpenSSH source tag's log.c (sshlogv)
# writes it. Only a ProxyJump hop prints one here: the tunnel passes LogVerbose=none (8.5 and later), and older
# clients have no LogVerbose at all.
_VERSION_TAGS = {
    "8.6": "{where}: ",  # v8.6.0.0 log.c:474 "%.48s:%.48s():%d"
    "8.9-9.5": "{where} (pid=7): ",  # V8.9.1.0 and v9.5.0.0 log.c:477 "%.48s:%.48s():%d (pid=%ld)"
    "10.x": "{where} (bin=ssh, pid=7): ",  # v10.0.0.0 log.c:474, v10.4.0.0 log.c:473 "... (bin=%s, pid=%ld)"
}


@pytest.mark.parametrize("form", list(_VERSION_TAGS))
def test_r5_f5_each_version_s_tag_form_is_read_exactly(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
                                                      form: str) -> None:
    """F5: a hop's tagged ordinary line does not block the rise; its tagged forward is a foreign forward."""
    tag = _VERSION_TAGS[form]
    ours = _rise_ours()
    ordinary = "debug1: " + tag.format(where="sshconnect.c:ssh_connect_direct():451") + "Connecting to jump port 22.\r\n"
    hop = ("debug1: " + tag.format(where="ssh.c:ssh_init_forwarding():1993")
           + "Local connections to LOCALHOST:1080 forwarded to remote address socks:0\r\n")
    tail = _rise_setup(ours) + ours["success"] + "\r\n"
    rose, published, _torn = _piped_rise(tmp_path, monkeypatch, before_door=ordinary + tail)
    assert rose is None and len(published) == 1
    failure, published, _torn = _piped_rise(tmp_path, monkeypatch, before_door=ordinary + hop + tail)
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    assert published == []


def test_r5_f1_the_drain_hands_every_chunk_to_the_audit_and_marks_the_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """F1, round 7: the Windows drain hands every chunk it reads to the forward audit before keeping it (the shared
    POSIX drain is the base one, untouched), then records the end of the stream (no read error: nothing lost); its
    kept tail is the last 32 KiB, byte for byte."""
    monkeypatch.setattr(peer_win_ssh, "_read_ready", lambda stream: stream.take())
    proc = _PipedProc()
    audit = peer_win_ssh.ForwardAudit(_ours(), 50111)
    judged: list[bytes] = []
    feed = audit._feed
    audit._feed = lambda chunk: (judged.append(chunk), feed(chunk))[1]
    ended = threading.Event()
    snapshot, reader = peer_win_ssh.start_audited_stderr_drain(proc, ended.set, audit)
    proc.stderr.write("a" * 40000 + "\r\n")
    proc.stderr.wait_read_through()
    proc.stderr.end()
    reader.join(timeout=5)
    state = audit.state()
    assert ended.is_set() and b"".join(judged) == ("a" * 40000 + "\r\n").encode()
    assert state.ended and state.lost == "" and state.stray is None
    assert len(snapshot()) == peer_ssh_exec._STDERR_BUFFER_MAX_BYTES


def test_r5_f1_a_line_the_audit_could_not_judge_fails_closed(tmp_path: pathlib.Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """F1: any stderr the audit could not judge refuses the channel; the drain keeps reading. Round 14 (P2): no
    foreign forward was classified, so the attempt is retried with a new ssh.exe (``audit_incomplete``)."""
    ours = _rise_ours()
    judge = peer_win_ssh._classify_line
    monkeypatch.setattr(peer_win_ssh, "_ENDING_SEC", 0.2)

    def broken(line: str, **kw: Any) -> Any:
        if "ordinary diagnostics 000500" in line:
            raise RuntimeError("a classifier fault")
        return judge(line, **kw)

    monkeypatch.setattr(peer_win_ssh, "_classify_line", broken)
    failure, published, _torn = _piped_rise(tmp_path, monkeypatch, before_door=_rise_setup(ours),
                                            during_door=_NOISE + ours["success"] + "\r\n")
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "audit_incomplete")
    assert "a classifier fault" in failure.detail and published == []


def test_r5_a_line_longer_than_any_openssh_log_line_is_judged_by_its_start(tmp_path: pathlib.Path,
                                                                           monkeypatch: pytest.MonkeyPatch) -> None:
    """A log line fits log.c's 1024-byte buffer. A longer line is a banner, unless it starts like a forward line:
    then it is a forward line this audit cannot confirm (and no regular expression runs over it)."""
    ours = _rise_ours()
    tail = _rise_setup(ours) + ours["success"] + "\r\n"
    rose, published, _torn = _piped_rise(tmp_path, monkeypatch, before_door="Welcome. " + "x" * 5000 + "\r\n" + tail)
    assert rose is None and len(published) == 1
    forged = "debug1: Local connections to " + "A" * 2000 + ":1 forwarded to remote address x:2\r\n"
    failure, published, _torn = _piped_rise(tmp_path, monkeypatch, before_door=forged + tail)
    assert failure is not None and failure.subreason == "forwards_unconfirmed" and published == []


# Round 6 (FIX-BRIEF-5, Astra wave 5): publication is one decision over the audit's final state; the drain reports the
# end of reading before it closes the stream or waits for ssh.exe; a tag's file part may hold spaces; only a completed
# ``ssh -V`` with a whole release decides the version.
_HOP = "debug1: Local connections to LOCALHOST:1080 forwarded to remote address socks:0"


def _after_reply(monkeypatch: pytest.MonkeyPatch, then: Any) -> None:
    """Run ``then(proc)`` once ``_await_reverse`` saw sshd's reply on its snapshot, before anything is published."""
    seen = peer_win_ssh.WindowsPeerSshHolder._await_reverse

    def await_reverse(self: Any, proc: Any, snapshot: Any, audit: Any) -> Any:
        verdict = seen(self, proc, snapshot, audit)
        if verdict is None:
            then(proc)
        return verdict

    monkeypatch.setattr(peer_win_ssh.WindowsPeerSshHolder, "_await_reverse", await_reverse)


def _confirmed_rise(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, list[Any], list[Any]]:
    ours = _rise_ours()
    return _piped_rise(tmp_path, monkeypatch, before_door=_rise_setup(ours) + ours["success"] + "\r\n")


@pytest.mark.parametrize("late", ["hop", "fault"])
def test_r6_g1_an_error_judged_after_the_reply_was_seen_still_refuses(tmp_path: pathlib.Path,
                                                                     monkeypatch: pytest.MonkeyPatch, late: str) -> None:
    """G1 (Astra wave 5, high): sshd's reply was seen on a snapshot; before anything is published the drain judges a
    hop's forward line, or a line the audit cannot judge (Astra's ``ValueError`` in ``lost``). The decision is taken
    over the audit's final state: refused, torn down, never published (the fault retried: round 14, P2)."""
    monkeypatch.setattr(peer_win_ssh, "_ENDING_SEC", 0.2)
    if late == "fault":
        judge = peer_win_ssh._classify_line

        def broken(line: str, **kw: Any) -> Any:
            if "judged after the reply" in line:
                raise ValueError("a classifier fault")
            return judge(line, **kw)

        monkeypatch.setattr(peer_win_ssh, "_classify_line", broken)
    line = _HOP if late == "hop" else "debug1: channel 3: judged after the reply"

    def judge_one_more(proc: Any) -> None:
        proc.stderr.write(line + "\r\n")
        proc.stderr.wait_read_through()

    _after_reply(monkeypatch, judge_one_more)
    failure, published, torn = _confirmed_rise(tmp_path, monkeypatch)
    assert failure is not None and published == [] and len(torn) == 1
    assert (failure.reason, failure.subreason) == ((REASON_SSH_CONFIG_FORWARDS, "verbose_audit") if late == "hop"
                                                   else (REASON_SESSION_CLOSED, "audit_incomplete"))


@pytest.mark.parametrize("rest", ["forwarded to remote address socks:0\r\n", ""], ids=["completed", "never"])
def test_r6_g1_a_line_still_incomplete_at_the_decision_is_judged_or_refused(tmp_path: pathlib.Path,
                                                                           monkeypatch: pytest.MonkeyPatch,
                                                                           rest: str) -> None:
    """G1: part of a hop's forward line was read when the decision falls (Astra: ``retire()`` dropped 31 such bytes).
    It is never dropped: the decision waits briefly for the line's end and judges the whole line, or refuses this
    attempt (round 14, P2: no foreign forward was classified, so it is retried)."""
    timers: list[threading.Timer] = []

    def read_part(proc: Any) -> None:
        proc.stderr.write("debug1: Local connections to LOCALHOST:1080 ")
        proc.stderr.wait_read_through()
        if rest:
            timers.append(threading.Timer(0.1, proc.stderr.write, args=(rest,)))
            timers[-1].start()

    _after_reply(monkeypatch, read_part)
    failure, published, torn = _confirmed_rise(tmp_path, monkeypatch)
    for timer in timers:
        timer.join(5)
    assert failure is not None and published == [] and len(torn) == 1
    assert (failure.reason, failure.subreason) == ((REASON_SSH_CONFIG_FORWARDS, "verbose_audit") if rest
                                                   else (REASON_SESSION_CLOSED, "audit_incomplete"))
    assert ("LOCALHOST:1080" if rest else "incomplete") in failure.detail


def test_r6_g1_an_ordinary_line_that_ends_during_the_decision_still_rises(tmp_path: pathlib.Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """G1: waiting for a line's end refuses nothing ordinary."""
    timers: list[threading.Timer] = []

    def read_part(proc: Any) -> None:
        proc.stderr.write("debug1: channel 0: ordinary")
        proc.stderr.wait_read_through()
        timers.append(threading.Timer(0.1, proc.stderr.write, args=(" diagnostics\r\n",)))
        timers[-1].start()

    _after_reply(monkeypatch, read_part)
    failure, published, torn = _confirmed_rise(tmp_path, monkeypatch)
    for timer in timers:
        timer.join(5)
    assert failure is None and len(published) == 1 and torn == []


def test_r6_g2_stderr_that_ended_while_ssh_still_runs_refuses_before_publication(tmp_path: pathlib.Path,
                                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    """G2 (Astra wave 5, high), Astra's probe: ssh.exe's stderr reaches its end while ssh.exe is still alive by
    ``poll()``. The drain records the end in the audit before it closes the stream and waits for the process (that
    wait, up to 200 ms for a live ssh.exe, is held open here so the outcome does not depend on timing); the decision
    that follows refuses and nothing is published. Round 14 (P2): ssh.exe outlived the brief wait for its exit, and
    no foreign forward was classified, so the attempt is retried (``audit_incomplete``)."""
    monkeypatch.setattr(peer_win_ssh, "_ENDING_SEC", 0.2)
    released = threading.Event()
    monkeypatch.setattr(peer_ssh_exec, "_quiet_wait", lambda _proc, _timeout: released.wait(5.0))
    seen = peer_win_ssh.WindowsPeerSshHolder._await_reverse

    def await_reverse(self: Any, proc: Any, snapshot: Any, audit: Any) -> Any:
        proc.stderr.end()
        assert proc.stderr.closed.wait(5.0)  # the drain read the end and closed the stream; ssh.exe still runs
        return seen(self, proc, snapshot, audit)

    monkeypatch.setattr(peer_win_ssh.WindowsPeerSshHolder, "_await_reverse", await_reverse)
    try:
        failure, published, torn = _confirmed_rise(tmp_path, monkeypatch)
    finally:
        released.set()
    assert failure is not None
    assert (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "audit_incomplete")
    assert "ended" in failure.detail and published == [] and len(torn) == 1


@pytest.mark.parametrize("when", ["audited", "after_the_decision"])
def test_r6_g2_the_drain_reports_the_end_and_a_read_error_before_closing_or_waiting(
        monkeypatch: pytest.MonkeyPatch, when: str) -> None:
    """G2: the audit holds the end of reading with its read error before the drain closes the stream and before it
    waits for the process, whether reading failed while the audit read the pipe or after the decision."""
    events: list[Any] = []
    broken = OSError(32, "The pipe has been ended")  # Python makes errno 32 a BrokenPipeError
    audit = peer_win_ssh.ForwardAudit(_ours(), 50111)

    class _Broken(_Pipe):
        def take(self) -> Any:
            if (chunk := super().take()) is None:
                raise broken
            return chunk

        def read1(self, size: int = -1) -> bytes:
            if chunk := super().read1(size):
                return chunk
            raise broken

        def close(self) -> None:
            state = audit.state()
            events.append(("close", state.ended, state.lost))

    proc = _PipedProc()
    proc.stderr = _Broken()
    monkeypatch.setattr(peer_win_ssh, "_read_ready", lambda stream: stream.take())
    monkeypatch.setattr(peer_ssh_exec, "_quiet_wait", lambda _proc, _timeout: events.append("wait"))
    ended = threading.Event()
    _snapshot, reader = peer_win_ssh.start_audited_stderr_drain(proc, ended.set, audit)
    proc.stderr.write("x\r\n")
    proc.stderr.wait_read_through()
    if when == "after_the_decision":
        assert audit.settle() is not None  # retired: the drain now reads on its own
    proc.stderr.end()
    reader.join(timeout=5)
    assert ended.is_set()
    assert events == [("close", True, f"{type(broken).__name__}: {broken}"), "wait"]
    assert "The pipe has been ended" in events[0][2]


def test_r6_g2_the_end_of_reading_and_a_read_error_stay_in_the_audit() -> None:
    """G2: the end of reading is durable audit state, recorded with its read error (refused as unjudged lines)."""
    audit = _audited(_ours(), _SETUP + _SUCCESS)
    audit.feed(b"", "OSError: [Errno 32] The pipe has been ended")
    state = audit.state()
    assert state.ended and "The pipe has been ended" in state.lost and state.confirmed


# G3: Win32-OpenSSH is built with MSVC, so a tag's file part is the whole Windows source path, cut to 48 bytes, with
# spaces, parentheses and the drive's colon (log.c sshlogv; strnvis doubles each backslash on the wire).
_SPACED_FILES = {
    "whole": r"C:\Users\John Smith\openssh-portable\ssh.c",
    "cut": r"C:\Users\John Smith\source\repos (x64)\openssh-portable\channels.c"[:48],
}
_TAG_FORMS = {  # the line number is followed by ": " (8.6) or by " (" (8.9 to 9.8, 10.x)
    "8.6": "{where}",
    "8.9-9.8": "{where} (pid=7)",
    "10.x": r"{where} (bin=C:\Program Files\OpenSSH\ssh.exe, pid=7)",
}


def _wire(text: str) -> str:
    return text.replace("\\", "\\\\")


@pytest.mark.parametrize("form", list(_TAG_FORMS))
@pytest.mark.parametrize("file", list(_SPACED_FILES))
def test_r6_g3_a_tag_whose_source_path_holds_spaces_is_read_in_every_form(tmp_path: pathlib.Path,
                                                                         monkeypatch: pytest.MonkeyPatch,
                                                                         form: str, file: str) -> None:
    """G3 (Astra wave 5): the same hop forward line with a spaced-path tag is a forward in every supported tag form,
    so it is refused; the hop's ordinary tagged line still lets the channel rise."""
    def tagged(where: str, message: str) -> str:
        return _wire(f"debug1: {_TAG_FORMS[form].format(where=f'{_SPACED_FILES[file]}:{where}')}: {message}")

    hop = tagged("ssh_init_forwarding():1993", _HOP.removeprefix("debug1: "))
    assert peer_win_ssh._classify_line(hop) == ("forward", _HOP)
    ours = _rise_ours()
    tail = _rise_setup(ours) + ours["success"] + "\r\n"
    failure, published, _torn = _piped_rise(tmp_path, monkeypatch, before_door=hop + "\r\n" + tail)
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    assert published == []
    ordinary = tagged("ssh_connect_direct():451", "Connecting to jump port 22.")
    rose, published, _torn = _piped_rise(tmp_path, monkeypatch, before_door=ordinary + "\r\n" + tail)
    assert rose is None and len(published) == 1


@pytest.mark.parametrize("banner", [
    "Notice: forwarding here is audited by ssh_init_forwarding():1993. Local connections to the build farm are logged.",
    "Policy (ops): see channels.c:channel_setup_fwd_listener_tcpip():4120 - Allocated port numbers are recorded.",
    "See channels.c:channel_setup_fwd_listener_tcpip():4120 - Allocated port numbers are recorded.",
    r"Builds from C:\Program Files\src\ssh.c:ssh_init_forwarding():1993 log Local connections to the farm.",
])
def test_r6_g3_a_banner_naming_a_function_mid_line_is_still_ordinary(tmp_path: pathlib.Path,
                                                                    monkeypatch: pytest.MonkeyPatch, banner: str) -> None:
    """G3: a server banner that names a source location, with spaces before it and forward words after it, is not a
    tag (a tag's line number is followed only by ``": "`` or ``" ("``), and the channel rises."""
    assert peer_win_ssh._classify_line(banner)[0] == ""
    ours = _rise_ours()
    rose, published, _torn = _piped_rise(tmp_path, monkeypatch,
                                         before_door=f"{banner}\r\n{_rise_setup(ours)}{ours['success']}\r\n")
    assert rose is None and len(published) == 1


_TIMED_OUT = {"timed_out": True, "reason": REASON_COMMAND_TIMEOUT}
_UNREAD_ANSWERS = {
    "timeout-cut": PeerSshCommandResult(255, "", "OpenSSH_for_Windows_9.", **_TIMED_OUT),
    "timeout-whole": PeerSshCommandResult(255, "", "OpenSSH_for_Windows_9.5p2, LibreSSL 3.8.2\r\n", **_TIMED_OUT),
    "failed-exit": PeerSshCommandResult(1, "", "OpenSSH_for_Windows_9.5p2, LibreSSL 3.8.2\r\n"),
    "cut-banner": PeerSshCommandResult(0, "", "OpenSSH_for_Windows_9.\r\n"),
}


@pytest.mark.parametrize("answer", list(_UNREAD_ANSWERS))
def test_r6_g4_a_probe_that_did_not_complete_is_retried_and_never_read_as_a_version(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, answer: str) -> None:
    """G4 (Astra F5): only a completed ``ssh -V`` whose banner names a whole release decides the version. A timeout
    (with a cut or a whole banner), a failed exit or a cut banner refuses before any connection with a retryable
    reason, is not cached, and the next rise asks again."""
    asked: list[str] = []
    answers = iter([_UNREAD_ANSWERS[answer], PeerSshCommandResult(0, "", _WIN32_BANNERS["9.5p2"] + "\r\n")])

    def run_helper(argv: list[str], *_a: Any, **_k: Any) -> PeerSshCommandResult:
        if argv[1:] == ["-V"]:
            asked.append(argv[0])
            return next(answers)
        return PeerSshCommandResult(0, "hostname h\nlocalforward [127.0.0.1]:1 [x]:2\n", "")

    monkeypatch.setattr(peer_win_ssh, "_run_helper", run_helper)
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    _settled_ledger(monkeypatch)
    holder = _holder(tmp_path, ["0000000000a1", "0000000000a2"])
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    monkeypatch.setattr(holder, "_spawn_master", lambda *_a: pytest.fail("no ssh.exe may start"))
    failure = holder._establish_rise()[4]
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "ssh_version_unread")
    assert peer_win_ssh._VERSION_CACHE == {}
    again = holder._establish_rise()[4]  # asked again: now a whole 9.5p2 answer, so the rise reaches ``ssh -G``
    assert len(asked) == 2 and (again.reason, again.subreason) == (REASON_SSH_CONFIG_FORWARDS, "config")


@pytest.mark.parametrize("answer", ["timeout-cut", "timeout-whole"])
def test_r6_g4_a_one_shot_command_after_a_timed_out_probe_is_retryable(tmp_path: pathlib.Path,
                                                                      monkeypatch: pytest.MonkeyPatch,
                                                                      answer: str) -> None:
    """G4: pairing and remote checks run one-shot; a timed-out ``ssh -V`` refuses them with a retryable reason,
    never the lasting ``ssh_too_old`` and never as an accepted client."""
    monkeypatch.setattr(peer_win_ssh, "_run_helper", lambda argv, *_a, **_k: _UNREAD_ANSWERS[answer])
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    monkeypatch.setattr(peer_ssh, "IS_WINDOWS", True)
    monkeypatch.setattr(peer_ssh_exec, "run_bounded_command", lambda *_a, **_k: pytest.fail("no ssh.exe may connect"))
    done = peer_ssh.run_ssh_command("lab-peer", ["ouroboros", "link", "show"], drive_root=tmp_path,
                                    ssh_executable=sys.executable)
    assert (done.ok, done.reason) == (False, REASON_SESSION_CLOSED) and "ssh.exe -V" in done.stderr


_RESOLUTION_ANSWERS = {
    "9.5p2": PeerSshCommandResult(0, "", _WIN32_BANNERS["9.5p2"] + "\r\n"),
    "10.0p2": PeerSshCommandResult(0, "", _WIN32_BANNERS["10.0p2"] + "\r\n"),
    "7.6p1": PeerSshCommandResult(0, "", "OpenSSH_for_Windows_7.6p1, LibreSSL 2.6.4\r\n"),
    "timeout": _UNREAD_ANSWERS["timeout-whole"],
}


@pytest.mark.parametrize("feature, msi, chosen", [
    ("9.5p2", "10.0p2", "feature"),
    ("7.6p1", "9.5p2", "msi"),  # Astra: a side-by-side MSI 9.5 next to an in-box 7.6
    (None, "9.5p2", "msi"),
    ("7.6p1", None, "too_old"),
    ("timeout", "9.5p2", "msi"),
    ("7.6p1", "timeout", "unread"),
])
def test_r6_g5_resolution_takes_the_first_admin_location_reporting_7_7_or_later(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, feature: Any, msi: Any, chosen: str) -> None:
    """G5, with substituted ``-V`` answers: the product's rule is System32 then %ProgramFiles%\\OpenSSH (never PATH),
    the first one reporting OpenSSH for Windows 7.7 or later; only an older one installed gives the update sentence;
    an unanswered probe leaves a retryable refusal."""
    places = {"feature": tmp_path / "System32" / "OpenSSH" / "ssh.exe", "msi": tmp_path / "OpenSSH" / "ssh.exe"}
    given = {"feature": feature, "msi": msi}
    for name, path in places.items():
        if given[name] is not None:
            path.parent.mkdir(parents=True)
            path.write_bytes(b"")
    answer_of = {str(places[name]): _RESOLUTION_ANSWERS[given[name]] for name in places if given[name] is not None}
    monkeypatch.setattr(peer_win_ssh, "windows_ssh_candidates", lambda: [str(places["feature"]), str(places["msi"])])
    monkeypatch.setattr(peer_win_ssh, "_run_helper", lambda argv, *_a, **_k: answer_of[argv[0]])
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    if chosen in places:
        assert peer_win_ssh.resolve_windows_ssh(tmp_path) == str(places[chosen])
        return
    with pytest.raises(Exception) as refused:
        peer_win_ssh.resolve_windows_ssh(tmp_path)
    reason = peer_win_ssh.windows_spawn_failure(refused.value)
    assert reason == ((peer_ssh_exec.REASON_SSH_TOO_OLD, "") if chosen == "too_old"
                      else (REASON_SESSION_CLOSED, "ssh_version_unread"))


def test_r6_g5_the_real_ssh_tests_recognise_every_openssh_banner(monkeypatch: pytest.MonkeyPatch) -> None:
    """G5: on Windows ``ssh -V`` prints ``OpenSSH_for_Windows_9.5p2``; the real-SSH tests read it instead of skipping."""
    for banner, version in (("OpenSSH_for_Windows_9.5p2, LibreSSL 3.8.2", (9, 5)),
                            (_WIN32_BANNERS["9.8p2"], (9, 8)),
                            (_WIN32_BANNERS["10.0p2"], (10, 0)),
                            ("OpenSSH_9.6p1 Ubuntu-3ubuntu13.5, OpenSSL 3.0.13 30 Jan 2024", (9, 6)),
                            ("OpenSSH_10.2p1, LibreSSL 3.3.6", (10, 2))):
        monkeypatch.setattr(shutil, "which", lambda _name: sys.executable)
        monkeypatch.setattr(subprocess, "run", lambda *_a, _b=banner, **_k: subprocess.CompletedProcess([], 0, "", _b))
        try:
            assert _local_openssh() == (sys.executable, version)
        except pytest.skip.Exception:
            pytest.fail(f"the real-SSH tests would skip on {banner!r}")


# Round 7 (FIX-BRIEF-6, Astra R6): the publication decision covers every byte read before it; a cut or unread ``ssh -V``
# is no version; every tunnel ssh.exe holds the door's listener for its own lifetime.
@pytest.mark.parametrize("pause", ["taken", "kept"])
def test_r7_h1_a_chunk_read_before_the_decision_is_judged_before_it(tmp_path: pathlib.Path,
                                                                    monkeypatch: pytest.MonkeyPatch, pause: str) -> None:
    """H1 (Astra R6, high), Astra's sequence: sshd's reply was seen, then the drain takes a hop's forward line out of
    ssh.exe's stderr ("taken": the bytes left the pipe; "kept": they already show in the drain's diagnostic tail) and
    stops there while the publication decision falls. A chunk that was read is never dropped: the decision covers it,
    so the channel is refused, torn down and never published."""
    taken, decided = threading.Event(), threading.Event()

    def hold(chunk: bytes) -> None:
        if _HOP.encode() in chunk:
            taken.set()
            decided.wait(0.5)  # the decision falls meanwhile, or waits for this read to be judged

    verdict = peer_win_ssh.WindowsPeerSshHolder._publish_verdict

    def publish_verdict(self: Any, *args: Any) -> Any:
        try:
            return verdict(self, *args)
        finally:
            decided.set()

    monkeypatch.setattr(peer_win_ssh.WindowsPeerSshHolder, "_publish_verdict", publish_verdict)
    if pause == "kept":
        append = peer_ssh_exec._append_tail

        def kept(tail: bytearray, chunk: bytes, limit: int) -> None:
            append(tail, chunk, limit)
            hold(chunk)

        monkeypatch.setattr(peer_ssh_exec, "_append_tail", kept)

    def read_hop(proc: Any) -> None:
        if pause == "taken":
            proc.stderr.hold = hold
        proc.stderr.write(_HOP + "\r\n")
        assert taken.wait(5.0)

    _after_reply(monkeypatch, read_hop)
    failure, published, torn = _confirmed_rise(tmp_path, monkeypatch)
    assert failure is not None and published == [] and len(torn) == 1
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    assert "LOCALHOST:1080" in failure.detail


def test_r7_h1_the_decision_reads_what_the_pipe_already_holds(tmp_path: pathlib.Path,
                                                              monkeypatch: pytest.MonkeyPatch) -> None:
    """H1: a hop's forward line is already in ssh.exe's stderr pipe when the decision falls, and the drain has not
    read it (its thread is held). The decision itself takes what the pipe holds and judges it before anything is
    published: refused, torn down, never published."""
    def queue_hop(proc: Any) -> None:
        proc.stderr.stall = True
        proc.stderr.write(_HOP + "\r\n")  # queued in the pipe; the drain's thread does not get it

    _after_reply(monkeypatch, queue_hop)
    failure, published, torn = _confirmed_rise(tmp_path, monkeypatch)
    assert failure is not None and published == [] and len(torn) == 1
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    assert "LOCALHOST:1080" in failure.detail


def _writer(data: bytes) -> subprocess.Popen:
    """A child that writes ``data`` to its stderr pipe, says ``ready`` on stdout once it is written, then waits."""
    proc = _python(f"import sys, time\nsys.stderr.buffer.write({data!r}); sys.stderr.flush()\n"
                   "sys.stdout.write('ready\\n'); sys.stdout.flush(); time.sleep(60)")
    assert proc.stdout.readline().strip() == b"ready"
    return proc


def test_r7_h1_a_real_pipe_reads_what_it_holds_nothing_and_its_end() -> None:
    """H1's reader over a real pipe (on Windows the native peek, elsewhere its POSIX twin): it returns what the pipe
    holds without waiting, ``b""`` while nothing is there, and ``None`` once the writer is gone."""
    proc = _writer(b"x\r\n")
    try:
        assert peer_win_ssh._read_ready(proc.stderr) == b"x\r\n"
        assert peer_win_ssh._read_ready(proc.stderr) == b""
    finally:
        proc.kill()
        proc.wait()
    try:
        deadline = time.monotonic() + 5
        while (got := peer_win_ssh._read_ready(proc.stderr)) == b"":
            assert time.monotonic() < deadline, "the pipe's end was never seen"
            time.sleep(0.01)
        assert got is None
    finally:
        proc.stdout.close()
        proc.stderr.close()


def test_r7_h1_the_decision_covers_a_real_pipe_read_or_unread() -> None:
    """H1 over a real pipe and the real drain thread: a hop's forward line written before the decision is judged by
    it, whether the drain already took it or it still waits in the pipe, and the drain's tail keeps it byte for byte.
    After the decision the drain reads on its own and records the end before it closes the stream."""
    line = (_HOP + "\r\n").encode()
    proc, reader, ended = _writer(line), None, threading.Event()
    try:
        audit = peer_win_ssh.ForwardAudit(_ours(), 50111)
        snapshot, reader = peer_win_ssh.start_audited_stderr_drain(proc, ended.set, audit)
        deadline = time.monotonic() + 5
        while (state := audit.settle()) is None:
            assert time.monotonic() < deadline, "the decision never settled"
            time.sleep(0.01)
        assert state.stray is not None and "LOCALHOST:1080" in state.stray[0]
        assert snapshot() == line.decode()
    finally:
        proc.kill()
        proc.wait()
        if reader is not None:
            reader.join(timeout=5)
        proc.stdout.close()
        proc.stderr.close()
    assert ended.is_set() and audit.state().ended


@pytest.mark.parametrize("banner", ["OpenSSH_for_Windows_7.6p", "OpenSSH_for_Windows_9.5p", "OpenSSH_for_Windows_9.5",
                                    "OpenSSH_for_Windows"])
def test_r7_m1_a_release_cut_short_is_no_version_and_is_asked_again(tmp_path: pathlib.Path,
                                                                     monkeypatch: pytest.MonkeyPatch, banner: str) -> None:
    """M1 (Astra R6): a completed ``ssh -V`` whose release is cut short (Astra: ``7.6p`` gave ``ssh_too_old`` twice,
    ``9.5p`` allowed the client twice, the second time from the cache) refuses retryably, is not cached, and the next
    rise asks again."""
    _asked_again(tmp_path, monkeypatch, banner)


@pytest.mark.parametrize("banner", ["OpenSSH_for_Windows, LibreSSL 2.6.4", "OpenSSH_for_Windows LibreSSL 3.8.2",
                                    "OpenSSH_for_Windows_9.5p2x, LibreSSL 3.8.2", "", "LibreSSL 3.8.2",
                                    "OpenSSH_for_Win", "NotOpenSSH_for_Windows_9.5p2, LibreSSL 3.8.2"])
def test_r8_g2_only_a_whole_release_token_is_an_answer(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
                                                       banner: str) -> None:
    """G2 (Astra R7): ``OpenSSH_for_Windows, LibreSSL 2.6.4`` names no release, yet it was read as an answer, cached and
    refused as ``ssh_too_old`` for as long as the file stayed the same. Only a whole ``OpenSSH_for_Windows_X.YpZ`` token
    at the start of its line and ending at a separator or the line's end is an answer. A bare name, a token that runs
    on, one inside another word (Astra R8: ``NotOpenSSH_for_Windows_9.5p2`` was read as 9.5 and cached), an empty or
    foreign output (no whole release of any OpenSSH) is none: ``ssh_version_unread``, nothing cached, asked again."""
    _asked_again(tmp_path, monkeypatch, banner)


def _asked_again(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, banner: str) -> None:
    """``ssh -V`` answers ``banner``, then a whole release: the first rise refuses retryably and caches nothing, the
    second asks again and goes on (to the forward this fake ``ssh -G`` reports)."""
    asked: list[str] = []
    answers = iter([PeerSshCommandResult(0, "", banner + "\r\n"),
                    PeerSshCommandResult(0, "", _WIN32_BANNERS["9.5p2"] + "\r\n")])

    def run_helper(argv: list[str], *_a: Any, **_k: Any) -> PeerSshCommandResult:
        if argv[1:] == ["-V"]:
            asked.append(argv[0])
            return next(answers)
        return PeerSshCommandResult(0, "hostname h\nlocalforward [127.0.0.1]:1 [x]:2\n", "")

    monkeypatch.setattr(peer_win_ssh, "_run_helper", run_helper)
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    _settled_ledger(monkeypatch)
    holder = _holder(tmp_path, ["0000000000a1", "0000000000a2"])
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    monkeypatch.setattr(holder, "_spawn_master", lambda *_a: pytest.fail("no ssh.exe may start"))
    failure = holder._establish_rise()[4]
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "ssh_version_unread")
    assert peer_win_ssh._VERSION_CACHE == {}
    again = holder._establish_rise()[4]
    assert len(asked) == 2 and (again.reason, again.subreason) == (REASON_SSH_CONFIG_FORWARDS, "config")
    assert peer_win_ssh.windows_ssh_version(banner) is None


class _CutStream:
    """A pipe whose first read returns ``first`` and whose next read fails (Astra: the reader swallowed the error)."""

    def __init__(self, stream: Any, first: bytes) -> None:
        self._stream, self._first = stream, first

    def read1(self, _size: int = -1) -> bytes:
        if self._first:
            first, self._first = self._first, b""
            return first
        raise OSError(5, "Access is denied")

    def close(self) -> None:
        self._stream.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def test_r7_m1_a_read_error_on_ssh_v_is_no_answer_and_is_asked_again(tmp_path: pathlib.Path,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    """M1 (Astra R6): what the Windows reader had read before an I/O error (here a whole-looking release) passed as
    the answer of a completed ``ssh -V`` and was cached. A failed read is no answer: the result is not ok, the probe
    refuses retryably, nothing is cached, and the next resolve asks again."""
    ssh = tmp_path / "ssh.exe"
    ssh.write_text("", encoding="utf-8")
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    cut = (lambda proc: setattr(proc, "stderr", _CutStream(proc.stderr, b"OpenSSH_for_Windows_9.5p2")))
    _custody(monkeypatch, _Layer(), wrap=cut)
    done = peer_win_ssh._run_helper([str(ssh), "-V"], tmp_path, 5.0, shutdown_begun=lambda _closing: False)
    assert not done.ok and done.reason == REASON_SESSION_CLOSED and "Access is denied" in done.stderr
    with pytest.raises(peer_win_ssh.WindowsSshVersionUnread):
        peer_win_ssh._windows_ssh_banner(str(ssh), tmp_path, lambda _closing: False)
    assert peer_win_ssh._VERSION_CACHE == {}
    _custody(monkeypatch, _Layer())
    assert peer_win_ssh._windows_ssh_banner(str(ssh), tmp_path, lambda _closing: False) == BANNER.strip()


def _contained_rise(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Any]:
    """One ``_rise_once`` through the real ``_spawn_master`` and containment (custody faked by ``_custody``), ended
    right after the spawn. Returns ``(failure, the spawned child or None, holder)``."""
    holder = _holder(tmp_path, [])
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    monkeypatch.setattr(peer_win_ssh, "_free_loopback_port", lambda _exclude: 50111)
    monkeypatch.setattr(holder, "_start_stderr_drain",
                        lambda *_a, **_k: (lambda: "", SimpleNamespace(join=lambda timeout=None: None)))
    monkeypatch.setattr(holder, "_await_tunnel",
                        lambda *_a, **_k: PeerSshFailure(REASON_SESSION_CLOSED, "test_done", "", occurred_at=""))
    monkeypatch.setattr(holder, "_teardown_master", lambda _proc, graceful: True)
    spawned: list[Any] = []
    spawn = holder._spawn_master

    def recorded_spawn(argv: list[str], env: dict[str, str]) -> Any:
        try:
            return spawn(argv, env)
        finally:
            spawned.append(holder._current_proc)

    monkeypatch.setattr(holder, "_spawn_master", recorded_spawn)
    failure = holder._rise_once(sys.executable, "0000000000a1", 50222, 8765)[4]
    child = spawned[0] if spawned else None
    if child is not None:
        child.wait(timeout=10)
        for stream in (child.stdout, child.stderr):
            if stream is not None:
                stream.close()
    return failure, child, holder


_BASE = 0x2B4  # the base provider handle the faked SIO_BASE_HANDLE reports for a loan's copy


class _StartupInfo:
    """``subprocess.STARTUPINFO`` off Windows: the custody fake never hands it to a real ``Popen``."""

    def __init__(self, **kw: Any) -> None:
        self.lpAttributeList = kw.get("lpAttributeList") or {"handle_list": []}


class _DoorListener(socket.socket):
    """The letters door's real listener; each ``dup`` (a loan's private copy) is kept, or fails as ``dup_error``."""

    def dup(self) -> socket.socket:
        if self.dup_error is not None:
            raise self.dup_error
        copy = super().dup()
        self.copies.append(copy)
        return copy


def _winerror(code: int) -> OSError:
    """An ``OSError`` carrying the Windows error ``code`` on every platform."""
    return type("WinError", (OSError,), {"winerror": code})(f"Windows error {code}")


@pytest.fixture
def door(monkeypatch: pytest.MonkeyPatch) -> Any:
    """The real loan path (``peer_door.lend_door_listener``, ``platform_tcp_owner.lend_listener``) over a real listener
    registered as the door on 50222, only the Win32 calls faked: ``WSAIoctl(SIO_BASE_HANDLE)`` reports ``_BASE`` (or
    fails with ``base_error``, the real last error on Windows) and ``SetHandleInformation`` is recorded (or fails).
    Every other ws2_32 call, and ``ctypes.get_last_error`` on Windows, stays real. ``door(calls, ...)`` installs it."""
    import ctypes

    from ouroboros import peer_door
    from tests.test_platform_tcp_owner import _stand_in

    made: list[_DoorListener] = []

    def install(calls: list, *, held: bool = True, base_error: int = 0, inherit_error: Any = None,
                dup_error: Any = None) -> _DoorListener:
        listener = _DoorListener(socket.AF_INET, socket.SOCK_STREAM)
        made.append(listener)
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.copies, listener.dup_error = [], dup_error
        monkeypatch.setattr(peer_door, "_DOOR_SOCKETS", {50222: listener} if held else {})

        def wsa_ioctl(_sock: int, code: int, _in: Any, _in_len: int, out: Any, _out_len: int, _size: Any,
                      _overlapped: Any, _routine: Any) -> int:
            calls.append(("base", code))
            if base_error:
                if sys.platform == "win32":
                    ctypes.set_last_error(base_error)  # this thread's copy, which the product reads next
                return -1
            out._obj.value = _BASE
            return 0

        def set_handle_inheritable(handle: int, inheritable: bool) -> None:
            calls.append(("inherit", handle, inheritable))
            if inherit_error is not None and inheritable:
                raise inherit_error

        _stand_in(monkeypatch, "_ws2_32", WSAIoctl=wsa_ioctl)
        monkeypatch.setattr(os, "set_handle_inheritable", set_handle_inheritable, raising=False)
        if sys.platform != "win32":  # absent off Windows: these stand in for the Windows-only names alone
            monkeypatch.setattr(ctypes, "get_last_error", lambda: base_error, raising=False)
            monkeypatch.setattr(subprocess, "STARTUPINFO", _StartupInfo, raising=False)
        return listener

    yield install
    for listener in made:
        for sock in (listener, *listener.copies):
            sock.close()


def test_r8_g1_each_tunnel_ssh_inherits_the_door_listener_through_its_own_handle_list(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, door: Any) -> None:
    """G1 (Astra R7, high): ``DuplicateHandle`` must not carry a socket into another process, so the tunnel ssh.exe
    inherits instead. A private copy of the door listener has its base provider handle (``SIO_BASE_HANDLE``) made
    inheritable; that handle alone is in the new process's ``PROC_THREAD_ATTRIBUTE_HANDLE_LIST`` (CPython adds the std
    handles) and ``close_fds`` keeps every other inheritable handle out. The flag is cleared and the copy closed as soon
    as ``CreateProcess`` returned, before the Job and the resume. The door's own listener is never touched."""
    layer = _Layer()
    _custody(monkeypatch, layer, spawned=layer.calls)
    listener = door(layer.calls)
    failure, child, _holder_ = _contained_rise(tmp_path, monkeypatch)
    assert failure is not None and failure.subreason == "test_done" and child is not None
    assert [call[0] for call in layer.calls] == ["base", "inherit", "spawn", "inherit", "create", "assign", "resume"]
    assert layer.calls[0] == ("base", 0x48000022) and layer.calls[-1] == ("resume", child.pid)
    assert layer.calls[1] == ("inherit", _BASE, True) and layer.calls[3] == ("inherit", _BASE, False)
    spawned = layer.calls[2][1]
    assert spawned["startupinfo"].lpAttributeList == {"handle_list": [_BASE]} and spawned["close_fds"] is True
    assert spawned["suspended"] is True and (spawned["stdin"], spawned["stderr"]) == (subprocess.DEVNULL, subprocess.PIPE)
    assert len(listener.copies) == 1 and listener.copies[0].fileno() == -1 and listener.fileno() != -1


def test_r8_g1_a_spawn_refused_before_create_process_still_releases_the_loan(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, door: Any) -> None:
    """G1: when custody refuses before ``CreateProcess`` (Pause, a stop), the loan is released all the same: no handle
    to the door listener stays inheritable in this process."""
    layer = _Layer()
    _custody(monkeypatch, layer, spawned=layer.calls, refuse=OSError("spawn refused while paused"))
    listener = door(layer.calls)
    failure, child, _holder_ = _contained_rise(tmp_path, monkeypatch)
    assert (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "spawn_failed") and child is None
    assert [call[0] for call in layer.calls] == ["base", "inherit", "spawn", "inherit"]
    assert layer.calls[-1] == ("inherit", _BASE, False) and listener.copies[0].fileno() == -1


def test_r8_g1_one_shot_helpers_never_inherit_the_door_listener(tmp_path: pathlib.Path,
                                                                monkeypatch: pytest.MonkeyPatch, door: Any) -> None:
    """G1: only a tunnel (it carries ``-R``) inherits the door listener; ``-V``, ``-G`` and one-shot commands get no
    loan, no handle list and no changed inherit flag."""
    layer = _Layer()
    _custody(monkeypatch, layer, spawned=layer.calls)
    door(layer.calls)
    assert peer_win_ssh._run_helper(["ssh.exe", "-V"], tmp_path, 5.0, shutdown_begun=lambda _closing: False).ok
    assert [call[0] for call in layer.calls][:4] == ["spawn", "create", "assign", "resume"]
    assert not {"startupinfo", "close_fds"} & set(layer.calls[0][1])
    assert not [call for call in layer.calls if call[0] in ("base", "inherit")]


def test_r8_g1_no_spawn_of_ours_inherits_every_inheritable_handle() -> None:
    """G1: a loan's handle is inheritable only around its one ``CreateProcess``, and only that call lists it. CPython's
    ``Popen`` with ``close_fds`` (its default) lets a child inherit no unlisted handle, so another spawn of ours cannot
    take it meanwhile: this pins that no code of ours spawns inheriting every inheritable handle."""
    root = pathlib.Path(peer_win_ssh.__file__).resolve().parent
    found = [f"{path.name}:{number}" for path in sorted(root.rglob("*.py"))
             for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
             if re.search(r"close_fds\s*=\s*False|\bos\.(?:system|spawn\w*)\(|_winapi\.CreateProcess\(", line)]
    assert found == []


@pytest.mark.parametrize("held", ["absent", "closed", "copy_short", "base_short", "copy_memory", "loan_memory"])
def test_r8_g3_a_door_gone_or_short_of_resources_is_retried_and_creates_no_ssh(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, door: Any, held: str) -> None:
    """G3 (Astra R7): a door that stopped or is restarting (no listener on the rise's port, or a closed one), or a copy
    or base handle refused for lack of resources (WSAENOBUFS), may be fine at the next attempt: ``door_not_ready``,
    retried. So may memory that ran short while the copy or the loan was made (Astra R8: a ``MemoryError`` making the
    loan was the lasting ``peer_door_unshareable``, and the link stopped retrying). No ssh.exe is created, so none can
    run without the door's listener."""
    from ouroboros import platform_tcp_owner

    layer = _Layer()
    _custody(monkeypatch, layer, spawned=layer.calls)
    listener = door(layer.calls, held=held != "absent", base_error=10055 if held == "base_short" else 0,
                    dup_error={"copy_short": _winerror(10055), "copy_memory": MemoryError()}.get(held))
    if held == "closed":
        listener.close()
    if held == "loan_memory":
        def no_memory(*_args: Any) -> Any:
            raise MemoryError()

        monkeypatch.setattr(platform_tcp_owner, "ListenerLoan", no_memory)
    failure, child, holder = _contained_rise(tmp_path, monkeypatch)
    assert (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "door_not_ready") and child is None
    assert "port 50222" in failure.detail and holder._current_proc is None
    assert layer.calls == {"base_short": [("base", 0x48000022)],  # nothing created; no handle left inheritable
                           "loan_memory": [("base", 0x48000022), ("inherit", _BASE, True)]}.get(held, [])
    assert all(copy.fileno() == -1 for copy in listener.copies)
    assert len(listener.copies) == (held in ("base_short", "loan_memory"))  # a copy made is closed again
    holder.request_stop()  # the wait returns at once; the recorded state is what this checks
    holder._wait_after_failure(failure, immediate=False)
    assert holder.status().next_retry_at is not None


@pytest.mark.parametrize("refusal", ["base_handle", "inherit_flag", "copy"])
def test_r8_g3_a_provider_refusal_is_lasting_and_named_for_the_owner(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, door: Any, refusal: str) -> None:
    """G3 (Astra R7): a network provider that will not let a child inherit the door listener (``SIO_BASE_HANDLE``
    refused, the inherit flag refused, the socket copy refused) refuses the same way at every attempt. It was retried
    as ``door_not_ready`` every minute at most, forever. Now it is ``peer_door_unshareable``: no ssh.exe is created, the
    holder waits for the owner, and the owner reads what happened and what to do."""
    from ouroboros import peer_ssh_manager

    layer = _Layer()
    _custody(monkeypatch, layer, spawned=layer.calls)
    listener = door(layer.calls, base_error=10045 if refusal == "base_handle" else 0,
                    inherit_error=_winerror(87) if refusal == "inherit_flag" else None,
                    dup_error=_winerror(10106) if refusal == "copy" else None)
    failure, child, holder = _contained_rise(tmp_path, monkeypatch)
    assert (failure.reason, failure.subreason) == ("peer_door_unshareable", "provider") and child is None
    assert not [call for call in layer.calls if call[0] in ("spawn", "create", "resume")]
    assert all(copy.fileno() == -1 for copy in listener.copies) and listener.fileno() != -1
    holder.request_stop()  # the wait returns at once; the recorded state is what this checks
    holder._wait_after_failure(failure, immediate=False)
    status = holder.status()
    assert (status.state, status.reason, status.next_retry_at) == (STATE_FAILED, "peer_door_unshareable", None)
    error = peer_ssh_manager._ssh_failure_to_link_error(failure.reason, failure.subreason, failure.detail,
                                                       alias="lab-peer")
    assert (error.code, error.status) == ("peer_door_unshareable", 503)
    assert all(words in str(error) for words in ("ssh.exe", "letters door", "network add-on", "try again"))


class _RaceStream:
    """A pipe whose first read returns ``first`` at once and whose next one returns ``last`` only once ``go`` is set
    (``waiting`` says the reader asked for it): the last block of a child that has exited, read after a size check."""

    def __init__(self, first: bytes, last: bytes) -> None:
        self._blocks, self._stream = [first, last], None
        self.waiting, self.go = threading.Event(), threading.Event()

    def install(self, proc: subprocess.Popen, name: str) -> None:
        self._stream = getattr(proc, name)
        setattr(proc, name, self)

    def read1(self, _size: int = -1) -> bytes:
        if len(self._blocks) == 1:
            self.waiting.set()
            self.go.wait(10)
        return self._blocks.pop(0) if self._blocks else b""

    def close(self) -> None:
        if self._stream is not None:
            self._stream.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


def _late_last_block(stream: _RaceStream, child: Any) -> Any:
    """A ``stopping`` check that, at its first call while this test's readers run, lets the last block in right after
    a size check: once the first block is counted it releases the last, joins the readers and waits for ``child()``
    to exit, then answers "not stopping"."""
    before = set(threading.enumerate())

    def stopping(*_closing: Any) -> bool:
        readers = [t for t in threading.enumerate() if t.name.startswith("peer-ssh-") and t not in before]
        if readers and not stream.go.is_set():
            assert stream.waiting.wait(10)  # the first block is counted; the reader waits for the last
            stream.go.set()
            for reader in readers:
                reader.join(10)
            child().wait(10)
        return False

    return stopping


@pytest.mark.parametrize("name,first,overflow", [("stdout", 1000, True), ("stderr", 1000, True),
                                                 ("stdout", 999, False)])
def test_r8_g2_a_last_block_read_after_the_size_check_is_still_counted(name: str, first: int, overflow: bool) -> None:
    """G2 (Astra R7): one byte over the limit, its last block read after the last size check, was accepted (the end
    was seen before that block was counted) and the truncated output used. The end is now seen before the size check
    that lets it stand: 1,001 bytes against 1,000 overflow on either pipe; exactly 1,000 still pass."""
    proc = _python("pass")
    stream = _RaceStream(b"x" * first, b"y")
    stream.install(proc, name)
    try:
        result = peer_win_ssh.read_bounded_windows_output(proc, ["py"], 10.0,
                                                          stopping=_late_last_block(stream, lambda: proc),
                                                          stdout_max=1000, stderr_max=1000)
    finally:
        stream.go.set()
        proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()
    assert result.overflow is overflow
    if not overflow:
        assert result.ok and getattr(result, name) == "x" * first + "y"


def test_r8_g2_an_ssh_v_one_byte_over_its_limit_is_no_answer(tmp_path: pathlib.Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """G2 (Astra R7): an ``ssh -V`` whose stderr was 65,537 bytes against its 65,536 limit, the last byte read after
    the last size check, was accepted and its banner cached. Now it overflows: no answer, nothing cached, asked again."""
    ssh = tmp_path / "ssh.exe"
    ssh.write_text("", encoding="utf-8")
    monkeypatch.setattr(peer_win_ssh, "_VERSION_CACHE", {})
    first = BANNER.encode().ljust(peer_ssh_exec._STDERR_MAX_BYTES, b" ")
    stream, children = _RaceStream(first, b"\n"), []
    _custody(monkeypatch, _Layer(), child="pass",
             wrap=lambda proc: (children.append(proc), stream.install(proc, "stderr")))
    try:
        with pytest.raises(peer_win_ssh.WindowsSshVersionUnread, match="too much output"):
            peer_win_ssh._windows_ssh_banner(str(ssh), tmp_path, _late_last_block(stream, lambda: children[0]))
    finally:
        stream.go.set()
    assert peer_win_ssh._VERSION_CACHE == {}
    _custody(monkeypatch, _Layer())
    assert peer_win_ssh._windows_ssh_banner(str(ssh), tmp_path, lambda _closing: False) == BANNER.strip()


def test_r8_g2_an_ssh_g_dump_one_block_over_its_limit_is_refused(tmp_path: pathlib.Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    """G2: the same reader serves ``ssh -G``. A dump whose last block (here a forward) arrives after the last size
    check and takes it past 1 MiB was accepted cut at 1 MiB, without that forward. Now it is refused as unread."""
    stream = _RaceStream(b"x" * peer_ssh_exec._STDOUT_MAX_BYTES, b"\nlocalforward [127.0.0.1]:1 [x]:2\n")
    children: list[Any] = []
    _custody(monkeypatch, _Layer(), child="pass",
             wrap=lambda proc: (children.append(proc), stream.install(proc, "stdout")))
    holder = _holder(tmp_path, [])
    holder._link16, holder._ssh_version = "0123456789abcdef", (9, 5)
    monkeypatch.setattr(holder, "_helper_stopping", _late_last_block(stream, lambda: children[0]))
    try:
        failure = holder._config_forwards_failure(sys.executable)
    finally:
        stream.go.set()
    assert failure is not None and failure.subreason == "ssh_config_unreadable"


# Round 14 (FIX-REPORT-10): a Linux peer that restarts never parks the Windows holder. Astra R12 P1: after a key
# sign-in, ``-v``'s "Authentications that can continue: publickey,keyboard-interactive" stayed in the tail, so the
# door's brief absence read as auth_required (waiting_owner, no retry). P2: Windows closes ssh.exe's pipes before the
# process is signalled; an audit that met their end in that gap refused for good as ssh_config_forwards.
_SIGNED_IN = ("debug1: Authentications that can continue: publickey,keyboard-interactive\r\n"
              "debug1: Next authentication method: publickey\r\n"
              'Authenticated to lab-peer ([10.0.0.5]:22) using "publickey".\r\n')
_DOOR_GONE = "channel 2: open failed: connect failed: open failed\r\n"
_CLASSIFIERS = {"shared": peer_ssh_exec.classify_ssh_failure, "windows": peer_win_ssh.classify_windows_ssh_failure}


def _retried(holder: peer_win_ssh.WindowsPeerSshHolder, failure: PeerSshFailure) -> Any:
    """The holder's state after ``failure``: the transition only (stop is set, so no backoff is waited out)."""
    holder._stop_event.set()
    holder._wait_after_failure(failure, immediate=False)
    return holder.status()


@pytest.mark.parametrize("classifier", list(_CLASSIFIERS))
def test_r14_p1_a_successful_sign_in_s_words_never_classify_a_later_failure(classifier: str) -> None:
    """P1 (Astra R12 §6), shared with POSIX: a cause is read from the attempt's failing phase. ``-v`` debug lines
    narrate (sshd's offered methods too), and before a sign-in its words are history; genuine refusals keep their
    class."""
    classify = _CLASSIFIERS[classifier]
    probe = classify(f"the peer's door did not answer\n{_SIGNED_IN}{_DOOR_GONE}", returncode=255, stage="probe")
    assert (probe.reason, probe.subreason) == (REASON_REMOTE_DOOR_UNREACHABLE, "open_failed")
    drop = classify(_SIGNED_IN + "Connection to lab-peer closed by remote host.\r\n", returncode=255, was_up=True)
    assert drop.reason == REASON_SESSION_CLOSED
    scrolled = classify("debug1: Authentications that can continue: publickey,keyboard-interactive\r\n" + _DOOR_GONE,
                        returncode=255, stage="probe")  # the sign-in line left the 32 KiB tail, the offer did not
    assert scrolled.reason == REASON_REMOTE_DOOR_UNREACHABLE
    old = classify("debug1: Authentications that can continue: publickey,keyboard-interactive\r\n"
                   "debug1: Authentication succeeded (publickey).\r\n" + _DOOR_GONE, returncode=255, stage="probe")
    assert old.reason == REASON_REMOTE_DOOR_UNREACHABLE  # Win32-OpenSSH 7.7 reports the sign-in at debug1
    interactive = classify('Authenticated to lab-peer ([10.0.0.5]:22) using "keyboard-interactive".\r\n'
                           "Connection to lab-peer closed by remote host.\r\n", returncode=255, was_up=True)
    assert interactive.reason == REASON_SESSION_CLOSED
    denied = classify("debug1: Authentications that can continue: publickey,keyboard-interactive\r\n"
                      "lab-peer: Permission denied (publickey,keyboard-interactive).\r\n", returncode=255)
    assert (denied.reason, denied.subreason) == (REASON_AUTH_REQUIRED, "password_or_code")
    assert classify("lab-peer: Permission denied (publickey).\r\n", returncode=255).subreason == "publickey"
    disabled = classify(_SIGNED_IN + "debug1: Remote: Server has disabled streamlocal forwarding.\r\n", stage="forward")
    assert (disabled.reason, disabled.subreason) == (REASON_FORWARDING_REFUSED, "disabled")


@pytest.mark.parametrize("classifier", ["shared", "windows"])
def test_r14_p1_a_jump_host_s_sign_in_leaves_the_target_s_refusal_its_cause(classifier: str) -> None:
    """P1's bound: ``-v`` reaches a ProxyJump hop's ``ssh`` too, whose sign-in prints first. A refusal by the target
    after that line still names the sign-in and waits for the owner; only words after the last sign-in count."""
    classify, hop = _CLASSIFIERS[classifier], 'Authenticated to jump ([10.0.0.9]:22) using "publickey".\r\n'
    denied = classify(hop + "debug1: Authentications that can continue: publickey,keyboard-interactive\r\n"
                      "lab-peer: Permission denied (publickey,keyboard-interactive).\r\n", returncode=255)
    assert (denied.reason, denied.subreason) == (REASON_AUTH_REQUIRED, "password_or_code")
    probe = classify(hop + _SIGNED_IN + _DOOR_GONE, returncode=255, stage="probe")
    assert probe.reason == REASON_REMOTE_DOOR_UNREACHABLE
    if classifier == "windows":
        agent = classify(hop + "Error connecting to agent: No such file or directory\r\n"
                         "lab-peer: Permission denied (publickey).\r\n", returncode=255)
        assert (agent.reason, agent.subreason) == (REASON_AUTH_REQUIRED, "agent_unavailable")
        reset = classify("Error connecting to agent: No such file or directory\r\n"
                         "kex_exchange_identification: read: Connection reset by peer\r\n", returncode=255)
        assert reset.reason != REASON_AUTH_REQUIRED  # the agent explains a refusal; without one it explains nothing


def test_r14_p1_an_agent_that_failed_before_a_successful_sign_in_caused_nothing() -> None:
    """P1, Windows wording: the agent line counts only while the attempt never signed in."""
    agent = "Error connecting to agent: No such file or directory\r\n"
    later = peer_win_ssh.classify_windows_ssh_failure(agent + _SIGNED_IN + _DOOR_GONE, returncode=255, stage="probe")
    assert later.reason == REASON_REMOTE_DOOR_UNREACHABLE
    refused = peer_win_ssh.classify_windows_ssh_failure(agent + "Permission denied (publickey).\r\n", returncode=255)
    assert (refused.reason, refused.subreason) == (REASON_AUTH_REQUIRED, "agent_unavailable")


def test_r14_p1_the_door_s_brief_absence_after_a_key_sign_in_is_retried(tmp_path: pathlib.Path,
                                                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """P1 through the rise: the Linux door socket is gone for a moment while its Ouroboros restarts; the channel
    check fails after a key sign-in whose ``-v`` tail lists keyboard-interactive. A retried failure, never a park."""
    ours, holders = _rise_ours(), []
    failure, published, torn = _piped_rise(tmp_path, monkeypatch, seen=holders,
                                           before_door=_SIGNED_IN + _rise_setup(ours) + ours["success"] + "\r\n",
                                           during_door=_DOOR_GONE,
                                           probe_answer=(False, "the peer's door did not answer"))
    assert failure is not None
    assert (failure.reason, failure.subreason) == (REASON_REMOTE_DOOR_UNREACHABLE, "open_failed")
    assert published == [] and len(torn) == 1
    status = _retried(holders[0], failure)
    assert status.state == STATE_FAILED and status.next_retry_at


@pytest.mark.parametrize("end", ["eof", "read_error"])
def test_r14_p2_stderr_that_ends_before_ssh_exe_is_signalled_is_a_failed_attempt(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, end: str) -> None:
    """P2 (Astra R12 §6): sshd closed the session; Windows closed ssh.exe's pipes (an end, or a read error on the
    closing pipe) a moment before its process is signalled. The audit waits briefly for the exit, and the exit
    explains the attempt: retried with a new ssh.exe under the backoff, nothing published."""
    seen, timers, holders = peer_win_ssh.WindowsPeerSshHolder._await_reverse, [], []

    def closing(stream: Any) -> Any:
        if (chunk := stream.take()) is None:
            raise OSError(232, "The pipe is being closed")
        return chunk

    def await_reverse(self: Any, proc: Any, snapshot: Any, audit: Any) -> Any:
        if end == "read_error":
            monkeypatch.setattr(peer_win_ssh, "_read_ready", closing)
        proc.stderr.write("Connection to lab-peer closed by remote host.\r\n")
        proc.stderr.end()
        assert proc.stderr.closed.wait(5.0)  # the drain met the end; ssh.exe is not signalled yet
        timers.append(threading.Timer(0.2, setattr, args=(proc, "returncode", 255)))
        timers[-1].start()
        return seen(self, proc, snapshot, audit)

    monkeypatch.setattr(peer_win_ssh.WindowsPeerSshHolder, "_await_reverse", await_reverse)
    ours = _rise_ours()
    failure, published, torn = _piped_rise(tmp_path, monkeypatch, seen=holders,
                                           before_door=_rise_setup(ours) + ours["success"] + "\r\n")
    for timer in timers:
        timer.join(5)
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "")
    assert "closed by remote host" in failure.detail and published == [] and len(torn) == 1
    status = _retried(holders[0], failure)
    assert status.state == STATE_FAILED and status.next_retry_at


def test_r14_p2_a_foreign_forward_still_refuses_for_good_when_stderr_then_ends(tmp_path: pathlib.Path,
                                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """P2's limit: a positively classified foreign forward stays non-retryable, however the attempt ends."""
    def end_now(proc: Any) -> None:
        proc.stderr.write(_HOP + "\r\n")
        proc.stderr.end()
        assert proc.stderr.closed.wait(5.0)
        proc.returncode = 255

    _after_reply(monkeypatch, end_now)
    holders: list[Any] = []
    ours = _rise_ours()
    failure, published, _torn = _piped_rise(tmp_path, monkeypatch, seen=holders,
                                            before_door=_rise_setup(ours) + ours["success"] + "\r\n")
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    status = _retried(holders[0], failure)
    assert published == [] and status.state == STATE_FAILED and status.next_retry_at is None


def test_r14_a_descriptor_that_cannot_be_written_for_a_moment_is_retried(tmp_path: pathlib.Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    """The descriptor write is local storage (an ``OSError`` after the bounded replace retries): a failed attempt,
    retried. A ``PeerLinkError`` (the state directory is not private) stays a lasting refusal."""
    from ouroboros.peer_link_store import PeerLinkError

    def refusing(exc: Exception) -> Any:
        def write(*_a: Any) -> Any:
            raise exc
        return lambda _proc: monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "write_descriptor", write)

    _after_reply(monkeypatch, refusing(PermissionError(13, "in use by another process")))
    failure, published, torn = _confirmed_rise(tmp_path, monkeypatch)
    assert (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "descriptor_unwritable") and len(torn) == 1
    _after_reply(monkeypatch, refusing(PeerLinkError("peer_door_dir_invalid", "not private", 503)))
    failure, published, torn = _confirmed_rise(tmp_path, monkeypatch)
    assert (failure.reason, failure.subreason) == (peer_ssh_exec.REASON_INVALID_CONFIG, "descriptor_unwritable")


def test_r14_a_registry_read_that_meets_a_replace_is_retried(tmp_path: pathlib.Path,
                                                             monkeypatch: pytest.MonkeyPatch) -> None:
    """Every rise allocates its session from state/peer_links.json, read unlocked. A Windows open that meets another
    thread's replace of that file is denied for a moment (both versions intact): retried, as the other readers in
    utils do, instead of a 503 the holder parks on as invalid_config."""
    from ouroboros import peer_channel, peer_link_store

    peer_link_store.update_registry(tmp_path,
                                    lambda doc: doc["links"].update({"link_x": {"channel_session": "00000000a1a1"}}))
    real, denied = pathlib.Path.read_text, [2]

    def read_text(self: pathlib.Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "peer_links.json" and denied[0]:
            denied[0] -= 1
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    assert int(peer_channel.allocate_channel_session(tmp_path, "link_x"), 16) > 0xa1a1 and denied == [0]


def test_r14_the_holder_logs_each_state_change_and_each_rise_without_secrets(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """One INFO line per state change (old and new state, reason, subreason, next retry, whether it waits for the
    owner) and per rise (session, ssh.exe pid, exit code, Job verdict, outcome); the failure detail never."""
    holder = _holder(tmp_path, ["0000000000a1"])
    _quiet_rise(monkeypatch, holder)
    proc = _PipedProc(pid=5151)

    def rise_once(_bin: str, session: str, _door: int, _main: Any) -> tuple:
        holder._rise_proc, holder._rise_contained, proc.returncode = proc, "job", 255
        return None, None, None, None, PeerSshFailure(REASON_REMOTE_DOOR_UNREACHABLE, "open_failed", "detail-x")

    monkeypatch.setattr(holder, "_rise_once", rise_once)
    with caplog.at_level(logging.INFO, logger=peer_ssh.log.name):
        failure = holder._establish_rise()[4]
        _retried(holder, failure)
        holder._wait_after_failure(PeerSshFailure(REASON_AUTH_REQUIRED, "publickey", "detail-y"), immediate=False)
        holder._wait_after_failure(PeerSshFailure(REASON_AUTH_REQUIRED, "publickey", "detail-z"), immediate=False)
    lines = [r.getMessage() for r in caplog.records if r.name == peer_ssh.log.name]
    assert ("peer-ssh 0123456789abcdef: rise session=0000000000a1 pid=5151 exit=255 contained=job "
            "outcome=remote_door_unreachable/open_failed") in lines
    moved = [line for line in lines if " -> " in line]
    assert len(moved) == 2  # the repeated auth failure changed nothing
    assert moved[0].startswith("peer-ssh 0123456789abcdef: stopped -> failed reason=remote_door_unreachable "
                               "subreason=open_failed next_retry_at=20") and moved[0].endswith("non_retryable=no")
    assert moved[1] == ("peer-ssh 0123456789abcdef: failed -> waiting_owner reason=auth_required subreason=publickey "
                        "next_retry_at=- non_retryable=yes")
    assert not any("detail-" in line for line in lines)


# Round 15 (FIX-BRIEF-11, Astra R13). P1: sshd's MaxAuthTries disconnect is the owner's to fix. P2: a line that stderr's
# end cut short is never judged. P3: an unreadable registry or state directory refuses one attempt, a verified
# violation stays lasting. P5: a peer's refusal text never becomes a subreason or a log line.
_TOO_MANY = ("Received disconnect from 10.0.0.5 port 22:2: Too many authentication failures\r\n"
             "Disconnected from 10.0.0.5 port 22\r\n")


@pytest.mark.parametrize("classifier", list(_CLASSIFIERS))
def test_r15_p1_too_many_authentication_failures_waits_for_the_owner(tmp_path: pathlib.Path, classifier: str) -> None:
    """P1 (Astra R13), shared with POSIX: sshd's MaxAuthTries ends the sign-in with "Too many authentication failures"
    (OpenSSH auth.c). The same keys would fail again: an auth failure for the owner, never retried, read in its failing
    phase like any refusal (a target's refusal after a ProxyJump hop's sign-in counts; words before a sign-in do
    not)."""
    classify = _CLASSIFIERS[classifier]
    verbose = ("debug1: Authentications that can continue: publickey,keyboard-interactive\r\n"
               "debug1: Offering public key: C:\\Users\\u/.ssh/id_rsa RSA SHA256:x explicit\r\n" + _TOO_MANY)
    older = "Received disconnect from 10.0.0.5 port 22:2: Too many authentication failures for u\r\n"
    jumped = ('Authenticated to jump ([10.0.0.9]:22) using "publickey".\r\n'
              "Received disconnect from UNKNOWN port 65535:2: Too many authentication failures\r\n"
              "Disconnected from UNKNOWN port 65535\r\n")
    for text in (_TOO_MANY, verbose, older, jumped):
        assert classify(text, returncode=255).reason == REASON_AUTH_REQUIRED, text
    status = _retried(_holder(tmp_path, []), classify(verbose, returncode=255))
    assert status.state == peer_ssh_exec.STATE_WAITING_OWNER and status.next_retry_at is None
    later = classify(_TOO_MANY + _SIGNED_IN + _DOOR_GONE, returncode=255, stage="probe")
    assert later.reason == REASON_REMOTE_DOOR_UNREACHABLE  # the phase rule is kept: a later sign-in is the cut


def _cut_at_the_end(monkeypatch: pytest.MonkeyPatch, tail: str, end: str, *,
                    exit_after: float | None = None) -> list[threading.Timer]:
    """Once the tunnel listens, write ``tail`` and end stderr (``eof``, or ``read_error`` on the closing pipe);
    ssh.exe exits ``exit_after`` seconds later, or keeps running. Returns the exit timers."""
    seen, timers = peer_win_ssh.WindowsPeerSshHolder._await_reverse, []

    def closing(stream: Any) -> Any:
        if (chunk := stream.take()) is None:
            raise OSError(232, "The pipe is being closed")
        return chunk

    def await_reverse(self: Any, proc: Any, snapshot: Any, audit: Any) -> Any:
        if end == "read_error":
            monkeypatch.setattr(peer_win_ssh, "_read_ready", closing)
        proc.stderr.write(tail)
        proc.stderr.end()
        assert proc.stderr.closed.wait(5.0)  # the drain met the end
        if exit_after is not None:
            timers.append(threading.Timer(exit_after, setattr, args=(proc, "returncode", 255)))
            timers[-1].start()
        return seen(self, proc, snapshot, audit)

    monkeypatch.setattr(peer_win_ssh.WindowsPeerSshHolder, "_await_reverse", await_reverse)
    return timers


@pytest.mark.parametrize("end", ["eof", "read_error"])
@pytest.mark.parametrize("cut", ["own_request", "own_reply", "foreign"])
def test_r15_p2_a_line_cut_short_by_the_end_of_stderr_is_never_judged(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, cut: str, end: str) -> None:
    """P2 (Astra R13): stderr ends, or its read fails, inside a line. The unfinished tail is never classified, so it is
    no stray forward: our own ``-R`` request or sshd's reply cut short, or a foreign forward line cut short, refuse only
    this attempt (``session_closed/audit_incomplete`` under the backoff), and nothing is published."""
    monkeypatch.setattr(peer_win_ssh, "_ENDING_SEC", 0.2)
    ours, holders = _rise_ours(), []
    line = {"own_request": ours["remote"], "own_reply": ours["success"], "foreign": _HOP}[cut]
    setup = f"{ours['local']}\r\n{ours['listening']}\r\n" if cut == "own_request" else _rise_setup(ours)
    _cut_at_the_end(monkeypatch, line[:len(line) // 2], end)
    failure, published, torn = _piped_rise(tmp_path, monkeypatch, seen=holders, before_door=setup)
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "audit_incomplete")
    assert published == [] and len(torn) == 1
    status = _retried(holders[0], failure)
    assert status.state == STATE_FAILED and status.next_retry_at


@pytest.mark.parametrize("end", ["eof", "read_error"])
def test_r15_p2_a_whole_foreign_forward_line_before_the_end_still_refuses_for_good(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, end: str) -> None:
    """P2's limit: the same end after a complete foreign forward line keeps the lasting refusal."""
    monkeypatch.setattr(peer_win_ssh, "_ENDING_SEC", 0.2)
    holders: list[Any] = []
    _cut_at_the_end(monkeypatch, _HOP + "\r\n", end)
    failure, published, _torn = _piped_rise(tmp_path, monkeypatch, seen=holders, before_door=_rise_setup(_rise_ours()))
    assert failure is not None and (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit")
    assert published == [] and _retried(holders[0], failure).next_retry_at is None


def _registry_rise(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
                   denied: list[bool]) -> tuple[peer_win_ssh.WindowsPeerSshHolder, list[str]]:
    """A holder whose sessions come from state/peer_links.json, as the manager's allocator reads it. While
    ``denied[0]``, every open of that file is refused as a Windows open meeting a replace. Returns the holder and the
    sessions its rises reached."""
    from ouroboros import peer_channel, peer_link_store

    root = tmp_path / "data"
    root.mkdir(exist_ok=True)
    peer_link_store.update_registry(
        root, lambda doc: doc["links"].update({"link_win_rise": {"channel_session": "a1a1"}}))
    holder = peer_win_ssh.WindowsPeerSshHolder(
        link_id="link_win_rise", alias="lab-peer", local_dir=tmp_path / "peer", remote_door_dir=DOOR,
        next_session=lambda: peer_channel.allocate_channel_session(root, "link_win_rise"), drive_root=root,
        door_port=lambda: 50222, main_port=lambda: 8765, ssh_executable=sys.executable)
    _quiet_rise(monkeypatch, holder)
    real, rose = pathlib.Path.read_text, []

    def read_text(self: pathlib.Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "peer_links.json" and denied[0]:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        return real(self, *args, **kwargs)

    def rise_once(_bin: str, session: str, _door: int, _main: Any) -> tuple:
        rose.append(session)
        return None, None, None, None, PeerSshFailure(REASON_REMOTE_DOOR_UNREACHABLE, "open_failed", "")

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    monkeypatch.setattr(holder, "_rise_once", rise_once)
    return holder, rose


def test_r15_p3_a_registry_unreadable_past_its_read_retries_refuses_one_attempt(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """P3 (Astra R13): the registry stays denied past the bounded replace retries (ten reads in about 0.4 s) and reads
    again later. That attempt is refused and retried under the backoff; the next one reads the registry and rises."""
    denied = [True]
    holder, rose = _registry_rise(tmp_path, monkeypatch, denied)
    failure = holder._establish_rise()[4]
    assert (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "peer_links_unreadable") and rose == []
    denied[0] = False
    assert holder._establish_rise()[4].reason == REASON_REMOTE_DOOR_UNREACHABLE and len(rose) == 1
    status = _retried(holder, failure)
    assert status.state == STATE_FAILED and status.next_retry_at


def _dir_check_at_publish(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    """The real descriptor write once sshd's reply was seen, over a state directory whose check raises ``exc``."""
    from ouroboros import platform_layer

    real_write = peer_win_ssh.peer_win_endpoint.write_descriptor

    def failing(_path: Any, **_k: Any) -> Any:
        raise exc

    def then(_proc: Any) -> None:
        monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "write_descriptor", real_write)
        monkeypatch.setattr(platform_layer.windows_tcp_owner, "ensure_windows_owner_only_dir", failing)

    _after_reply(monkeypatch, then)


def _dir_failure(check: str) -> Exception:
    from ouroboros import platform_layer

    if check == "io":  # the check could not finish: another process held the directory for a moment
        return PermissionError(13, "The process cannot access the file because it is being used by another process")
    return platform_layer.windows_tcp_owner.PrivatePathViolation("state\\peer is not owned by the current account")


@pytest.mark.parametrize("check", ["io", "violation"])
def test_r15_p3_the_state_directory_check_parks_only_on_a_verified_violation(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, check: str) -> None:
    """P3 (Astra R13): a check of state/peer that could not finish refuses only the current attempt (none at the
    start, the publishing one after it, retried); a verified violation (foreign owner, reparse point, not a directory)
    stays lasting. Callers that answer one refusal keep ``peer_door_dir_invalid`` for both."""
    from ouroboros import platform_layer
    from ouroboros.peer_link_store import PeerLinkError

    failing = _dir_failure(check)

    def ensure(_path: Any, **_k: Any) -> Any:
        raise failing

    with monkeypatch.context() as patched:
        patched.setattr(platform_layer.windows_tcp_owner, "ensure_windows_owner_only_dir", ensure)
        started = _holder(tmp_path, [])._validate_configuration()
        if check == "io":
            assert started is None  # nothing is published without the check: the attempt's own write repeats it
        else:
            assert (started.reason, started.subreason) == (peer_ssh_exec.REASON_INVALID_CONFIG, "unsafe_local_dir")
        with pytest.raises(PeerLinkError, match="peer state directory"):
            peer_win_ssh.peer_win_endpoint.ensure_descriptor_dir(tmp_path)
        with pytest.raises(PeerLinkError if check == "violation" else PermissionError):
            peer_win_ssh.peer_win_endpoint.verify_descriptor_dir(tmp_path)
    holders: list[Any] = []
    _dir_check_at_publish(monkeypatch, failing)
    ours = _rise_ours()
    failure, published, torn = _piped_rise(tmp_path, monkeypatch, seen=holders,
                                           before_door=_rise_setup(ours) + ours["success"] + "\r\n")
    status = _retried(holders[0], failure)
    assert failure.subreason == "descriptor_unwritable" and published == [] and len(torn) == 1
    if check == "io":
        assert failure.reason == REASON_SESSION_CLOSED and status.next_retry_at
    else:
        assert failure.reason == peer_ssh_exec.REASON_INVALID_CONFIG and status.next_retry_at is None


def test_r15_p5_a_peer_s_refusal_text_never_becomes_a_subreason_or_a_log_line(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    """P5 (Astra R13): the peer's ``error`` text became the holder's subreason and reached two INFO lines. A refusal
    keeps its code only when it is one this side knows; any other text is one fixed local code, logged as such."""
    import asyncio
    import json

    from ouroboros import peer_channel, peer_ssh_manager

    marker = "PRIVATE-MARKER-7f3a9c owner's note"
    answers = iter([{"error": marker, "detail": f"{marker} in detail"}, {"refusal_code": "channel_session_stale"}])

    async def answer(*_a: Any, **_k: Any) -> tuple:
        await asyncio.sleep(0)
        return 409, json.dumps(next(answers)).encode()

    monkeypatch.setattr(peer_channel, "_active_channel_row", lambda *_a: {"channel_role": "opener"})
    monkeypatch.setattr(peer_channel, "_channel_target", lambda *_a: ("door", {}))
    monkeypatch.setattr(peer_channel, "_bounded_channel_answer", answer)
    holder, manager = _holder(tmp_path, []), peer_ssh_manager._PeerSshManager(tmp_path / "data")
    holder._link16 = "0123456789abcdef"
    session = SimpleNamespace(link_id="link_win_rise", session="0000000000a1")
    with caplog.at_level(logging.DEBUG):
        unknown = manager._observe_channel(holder, session)
        _retried(holder, unknown)
        known = manager._observe_channel(holder, session)
    assert caplog.records and not any("PRIVATE-MARKER" in record.getMessage() for record in caplog.records)
    assert "PRIVATE-MARKER" not in unknown.subreason and "PRIVATE-MARKER" not in holder.status().subreason
    assert (unknown.reason, unknown.subreason) == (REASON_SESSION_CLOSED, peer_channel.UNRECOGNIZED_REFUSAL)
    assert known.subreason == "channel_session_stale"


def _restart_state(state: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any]:
    """``(failure, holder)`` of one rise left in ``state`` by a restart of the Linux peer, through the real path."""
    ours, holders = _rise_ours(), []
    confirmed = _rise_setup(ours) + ours["success"] + "\r\n"
    if state == "registry_unreadable":
        holder, _rose = _registry_rise(tmp_path, monkeypatch, [True])
        return holder._establish_rise()[4], holder
    if state == "door_gone_after_key_sign_in":  # round 14, P1
        failure = _piped_rise(tmp_path, monkeypatch, seen=holders, before_door=_SIGNED_IN + confirmed,
                              during_door=_DOOR_GONE, probe_answer=(False, "the peer's door did not answer"))[0]
        return failure, holders[0]
    timers: list[threading.Timer] = []
    if state == "stderr_ended_before_exit":  # round 14, P2
        timers = _cut_at_the_end(monkeypatch, "Connection to lab-peer closed by remote host.\r\n", "eof",
                                 exit_after=0.2)
    elif state == "stderr_ended_inside_a_line":  # R13, P2
        _cut_at_the_end(monkeypatch, ours["success"][:len(ours["success"]) // 2], "eof")
        confirmed = _rise_setup(ours)
    elif state == "descriptor_write_failed":  # round 14: the write itself meets another process for a moment
        def write(*_a: Any) -> Any:
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")

        _after_reply(monkeypatch, lambda _proc: monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "write_descriptor",
                                                                    write))
    elif state == "state_directory_unreadable":  # R13, P3
        _dir_check_at_publish(monkeypatch, _dir_failure("io"))
    failure = _piped_rise(tmp_path, monkeypatch, seen=holders, before_door=confirmed)[0]
    for timer in timers:
        timer.join(5)
    return failure, holders[0]


@pytest.mark.parametrize("state", ["door_gone_after_key_sign_in", "stderr_ended_before_exit", "registry_unreadable",
                                   "descriptor_write_failed", "stderr_ended_inside_a_line",
                                   "state_directory_unreadable"])
def test_r15_item6_each_transient_state_of_a_linux_restart_schedules_the_next_rise(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, state: str) -> None:
    """Item 6 (Astra R13 met ``next_retry_at=None`` twice): round 14's four transient states of a Linux restart and
    R13's two each fail one Windows rise and schedule the next one; none waits for the owner."""
    monkeypatch.setattr(peer_win_ssh, "_ENDING_SEC", 0.2)
    failure, holder = _restart_state(state, tmp_path, monkeypatch)
    assert failure is not None and failure.reason in (REASON_SESSION_CLOSED, REASON_REMOTE_DOOR_UNREACHABLE), failure
    status = _retried(holder, failure)
    assert status.state == STATE_FAILED and status.next_retry_at, (state, status)


def _publish_for_real(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real descriptor write once sshd's reply was seen: its own state/peer check decides the publication."""
    real_write = peer_win_ssh.peer_win_endpoint.write_descriptor
    _after_reply(monkeypatch, lambda _proc: monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "write_descriptor",
                                                                real_write))


@pytest.mark.parametrize("unread", ["TokenOwner", "TokenUser", "complete"])
def test_r16_b1_an_incomplete_token_read_refuses_one_attempt_and_the_next_publishes(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, unread: str) -> None:
    """B1 (Astra R14): our own state directory belongs to the token's default owner (an elevated token: Administrators)
    or to its user, and the publishing attempt's TokenOwner or TokenUser read fails once (the real owner checks run
    over a recorded token). That attempt publishes nothing and is retried, never ``invalid_config``; the next, read
    whole, publishes. ``complete``: a whole read of a directory another account owns stays the lasting refusal."""
    import json

    from ouroboros import platform_layer
    from tests.test_platform_tcp_owner import ADMINS, OTHER, USER, _win32_token

    (tmp_path / "data").mkdir()
    monkeypatch.setattr(platform_layer, "restrict_to_owner", lambda path: None, raising=False)
    token = _win32_token(monkeypatch, user=USER, default_owner=ADMINS,
                         objects={"TokenOwner": ADMINS, "TokenUser": USER, "complete": OTHER}[unread])
    token.failing = {"TokenOwner": [4], "TokenUser": [1]}.get(unread, [])
    _publish_for_real(monkeypatch)
    ours, holders = _rise_ours(), []
    confirmed = _rise_setup(ours) + ours["success"] + "\r\n"
    failure, _published, torn = _piped_rise(tmp_path, monkeypatch, seen=holders, before_door=confirmed)
    descriptor = peer_win_ssh.peer_win_endpoint.descriptor_path(tmp_path / "data", "link_win_rise")
    status = _retried(holders[0], failure)
    assert failure.subreason == "descriptor_unwritable" and not descriptor.exists() and len(torn) == 1, failure
    if unread == "complete":
        assert failure.reason == peer_ssh_exec.REASON_INVALID_CONFIG and status.next_retry_at is None
        return
    assert failure.reason == REASON_SESSION_CLOSED and status.state == STATE_FAILED and status.next_retry_at, failure
    holders[0]._stop_event.clear()  # the backoff's next attempt, on the same holder
    failure, _published, torn = _piped_rise(tmp_path, monkeypatch, holder=holders[0], before_door=confirmed)
    assert failure is None and torn == [], failure
    assert json.loads(descriptor.read_text(encoding="utf-8"))["generation"] == "0000000000a1"


def test_r16_b2_an_attempt_over_an_unverified_directory_removes_nothing_and_is_retried(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """B2 (Astra R14): the check of state/peer could not finish and the descriptor an earlier rise left cannot be
    opened right now. The whole attempt (configuration check, sweep, rise) unlinks nothing, publishes nothing and is
    retried under the backoff."""
    import json

    from ouroboros import confined_files, platform_layer

    def held(*_a: Any, **_k: Any) -> Any:
        raise PermissionError(13, "The process cannot access the file because it is being used by another process")

    earlier = peer_win_ssh.peer_win_endpoint.descriptor_dir(tmp_path / "data") / "l-0123456789abcdef.json"
    earlier.parent.mkdir(parents=True)
    earlier.write_text(json.dumps({"version": 1, "link_id": "link_win_rise"}), encoding="utf-8")
    unlinked: list[str] = []
    monkeypatch.setattr(pathlib.Path, "unlink", lambda self, missing_ok=False: unlinked.append(self.name))
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "ensure_windows_owner_only_dir", held)
    monkeypatch.setattr(confined_files, "open_regular_file", held)
    _publish_for_real(monkeypatch)
    ours, holders = _rise_ours(), []
    failure, published, torn = _piped_rise(tmp_path, monkeypatch, seen=holders, establish=True,
                                           before_door=_rise_setup(ours) + ours["success"] + "\r\n")
    status = _retried(holders[0], failure)
    assert unlinked == [] and earlier.exists() and published == [] and len(torn) == 1, unlinked
    assert (failure.reason, failure.subreason) == (REASON_SESSION_CLOSED, "descriptor_unwritable"), failure
    assert status.state == STATE_FAILED and status.next_retry_at


@pytest.mark.parametrize("check", ["io", "violation"])
def test_r16_b1_the_manager_creates_a_windows_holder_whose_own_attempts_check_state_peer(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, check: str) -> None:
    """B1 audit: the manager checked state/peer before creating a Windows holder, so a check that could not finish
    left the link with no holder and no retry. The holder's attempts check it themselves: an unfinished check lets it
    start (retried at publication); a verified violation parks it with ``unsafe_local_dir`` shown."""
    from ouroboros import peer_channel, peer_ssh_manager, platform_layer

    failing = _dir_failure(check)

    def ensure(_path: Any, **_k: Any) -> Any:
        raise failing

    monkeypatch.setattr(peer_channel, "IS_WINDOWS", True)
    monkeypatch.setattr(platform_layer.windows_tcp_owner, "ensure_windows_owner_only_dir", ensure)
    (tmp_path / "data").mkdir()
    holder = peer_ssh_manager._PeerSshManager(tmp_path / "data")._new_holder("link_win_rise", "lab-peer", DOOR)
    assert isinstance(holder, peer_win_ssh.WindowsPeerSshHolder)
    started = holder._validate_configuration()
    if check == "io":
        assert started is None
    else:
        assert (started.reason, started.subreason) == (peer_ssh_exec.REASON_INVALID_CONFIG, "unsafe_local_dir")
