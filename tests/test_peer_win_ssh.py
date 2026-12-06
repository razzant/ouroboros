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
from ouroboros.peer_ssh_argv import build_ssh_config_dump_argv, build_windows_tunnel_argv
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


def test_config_forward_dump_is_parsed() -> None:
    dump = "hostname 10.0.0.5\nlocalforward [127.0.0.1]:8080 [localhost]:80\nDynamicForward 1080\nuser u\n"
    assert peer_win_ssh.parse_config_forwards(dump) == ["localforward [127.0.0.1]:8080 [localhost]:80",
                                                         "DynamicForward 1080"]
    assert peer_win_ssh.parse_config_forwards("hostname h\nclearallforwardings no\n") == []


_RETURN = "/d/r-1-2.sock"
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
    "debug1: Allocated port 40123 for remote forward to 127.0.0.1:22",
    "debug1: remote forward success for: listen 8022, connect 127.0.0.1:8765",
    "debug1: remote forward success for: listen /d/r-1-2.sock:-2, connect 127.0.0.1:9999",
    "Warning: remote port forwarding failed for listen port 8022",
])
def test_verbose_audit_refuses_every_forward_but_ours(stray: str) -> None:
    ours = _ours()
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(_SETUP + _SUCCESS, expected=ours) == ""
    found = peer_win_ssh.audit_windows_ssh_stderr_forwards(_SETUP + stray + "\r\n" + _SUCCESS, expected=ours)
    assert found and found in stray.lower()


def test_verbose_audit_reads_only_complete_lines() -> None:
    growing = _SETUP + "debug1: Local connections to LOCALHOST:10"
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(growing, expected=_ours()) == ""
    done = growing + "80 forwarded to remote address socks:0\n"
    assert "localhost:1080" in peer_win_ssh.audit_windows_ssh_stderr_forwards(done, expected=_ours())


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
    reads = iter([_SETUP + _SUCCESS, _SETUP + _SUCCESS + "debug1: Allocated port 40123 for remote forward to x:22\n"])
    late = holder._await_reverse(_Proc(), lambda: next(reads), ours)
    assert late.reason == REASON_SSH_CONFIG_FORWARDS and "allocated port 40123" in late.detail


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
    later = ("debug1: Allocated port 40123 for remote forward to 127.0.0.1:22\n"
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
    assert "allocated port 40123" in failure.detail and published == [] and torn == [proc]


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


def _custody(monkeypatch: pytest.MonkeyPatch, layer: _Layer, *, record_fails: bool = False) -> None:
    """``spawn_supervised`` with its real failure shape: on_spawn runs; on any error the child is killed and
    ``RuntimeError`` is raised from that error. The child prints the Win32-OpenSSH banner."""
    from ouroboros import process_custody

    def spawn_supervised(argv: list[str], *, on_spawn: Any, **_kw: Any) -> subprocess.Popen:
        proc = subprocess.Popen([sys.executable, "-c", f"import sys; sys.stderr.write({BANNER!r})"],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            on_spawn(proc)
            if record_fails:
                raise OSError("owned-process ledger unwritable")
        except Exception as exc:
            proc.kill()
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()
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
