"""Windows opener SSH (``peer_win_ssh``): argv, environment, Job containment, stop, audits and rise rules.

Win32 calls are replaced by a recording layer so these rules run everywhere; the real ssh.exe against a
Linux peer is the qualification harness's job (research/90-windows-peer/qual).
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from ouroboros import peer_ssh_exec, peer_win_ssh
from ouroboros.peer_ssh_argv import build_ssh_config_dump_argv, build_windows_tunnel_argv
from ouroboros.peer_ssh_exec import (
    REASON_AUTH_REQUIRED,
    REASON_COMMAND_TIMEOUT,
    REASON_FORWARDING_REFUSED,
    REASON_REMOTE_DOOR_UNREACHABLE,
    REASON_REMOTE_IS_WINDOWS,
    REASON_SESSION_NOT_UP,
    REASON_SSH_CONFIG_FORWARDS,
    PeerSshFailure,
)

DOOR = "/home/u/.local/share/Ouroboros/state/peer"


def _argv(**kw: Any) -> list[str]:
    args = {"alias": "train31", "local_port": 50111, "remote_door_sock": f"{DOOR}/door.sock",
            "remote_return_sock": f"{DOOR}/r-0123456789abcdef-0000000000a1.sock", "local_door_port": 50222, **kw}
    return build_windows_tunnel_argv(r"C:\Windows\System32\OpenSSH\ssh.exe", **args)


def test_tunnel_argv_carries_exactly_the_two_forwards() -> None:
    argv = _argv()
    assert argv[:4] == [r"C:\Windows\System32\OpenSSH\ssh.exe", "-N", "-T", "-v"] and argv[-1] == "train31"
    opts = [argv[i + 1] for i, tok in enumerate(argv) if tok == "-o"]
    for required in ("ClearAllForwardings=no", "ExitOnForwardFailure=no", "ControlMaster=no", "ControlPath=none",
                     "ForwardAgent=no", "ForwardX11=no", "Tunnel=no", "PermitLocalCommand=no", "BatchMode=yes",
                     "StrictHostKeyChecking=yes", "SessionType=none", "RemoteCommand=none"):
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
    assert build_ssh_config_dump_argv("ssh.exe", alias="train31") == ["ssh.exe", "-G", "-o", "BatchMode=yes",
                                                                       "train31"]


def test_config_and_verbose_forward_audits() -> None:
    dump = "hostname 10.0.0.5\nlocalforward [127.0.0.1]:8080 [localhost]:80\nDynamicForward 1080\nuser u\n"
    assert peer_win_ssh.parse_config_forwards(dump) == ["localforward [127.0.0.1]:8080 [localhost]:80",
                                                         "DynamicForward 1080"]
    assert peer_win_ssh.parse_config_forwards("hostname h\nclearallforwardings no\n") == []
    ours = ("debug1: Local connections to 127.0.0.1:50111 forwarded to remote address /d/door.sock:-2\n"
            "debug1: Remote connections from /d/r-1-2.sock:-2 forwarded to local address 127.0.0.1:50222\n")
    assert peer_win_ssh.audit_windows_ssh_stderr_forwards(ours, local_port=50111, remote_return_sock="/d/r-1-2.sock") == ""
    stray = ours + "debug1: Local connections to LOCALHOST:1080 forwarded to remote address socks:0\n"
    assert "1080" in peer_win_ssh.audit_windows_ssh_stderr_forwards(stray, local_port=50111,
                                                                     remote_return_sock="/d/r-1-2.sock")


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
    with pytest.raises(peer_win_ssh.WindowsSshContainmentError):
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
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    monkeypatch.setattr(peer_win_ssh, "_settle_prior_generation_masters", lambda *_a, **_k: [])
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "sweep_dead_descriptors", lambda *_a, **_k: [])
    monkeypatch.setattr(holder, "_config_forwards_failure", lambda _bin: None)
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
    holder._link16, holder._remote_door_dir = "0123456789abcdef", DOOR
    monkeypatch.setattr(peer_win_ssh, "_settle_prior_generation_masters", lambda *_a, **_k: [])
    monkeypatch.setattr(peer_win_ssh.peer_win_endpoint, "sweep_dead_descriptors", lambda *_a, **_k: [])
    monkeypatch.setattr(holder, "_config_forwards_failure", lambda _bin: None)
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


def test_reverse_forward_reply_decides_the_rise(tmp_path: pathlib.Path) -> None:
    holder = _holder(tmp_path, [])
    holder._forward_timeout_sec = 0.3
    ok = holder._await_reverse(_Proc(), lambda: "debug1: remote forward success for: listen /d/r.sock, connect")
    refused = holder._await_reverse(_Proc(), lambda: "Warning: remote port forwarding failed for listen path /d/r.sock")
    silent = holder._await_reverse(_Proc(), lambda: "")
    assert ok is None and refused.reason == REASON_FORWARDING_REFUSED and silent.subreason == "forward_timeout"


def test_tunnel_wait_requires_the_listener_to_be_this_ssh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    holder = _holder(tmp_path, [])
    holder._connect_timeout_sec, holder._forward_timeout_sec = 0.2, 0.1
    owners: dict[str, set] = {"now": {777}}
    tcp = SimpleNamespace(loopback_listener_owners=lambda port: owners["now"])
    monkeypatch.setattr(peer_win_ssh, "_platform", lambda: SimpleNamespace(windows_tcp_owner=tcp))
    reader = SimpleNamespace(join=lambda timeout=None: None)
    squatted = holder._await_tunnel(_Proc(), lambda: "", reader, local_port=50111, remote_end="/d/r.sock")
    assert squatted.subreason == "local_port_taken"
    owners["now"] = {4242}
    assert holder._await_tunnel(_Proc(), lambda: "", reader, local_port=50111, remote_end="/d/r.sock") is None
    stray = "debug1: Local connections to LOCALHOST:1080 forwarded to remote address socks:0"
    assert holder._await_tunnel(_Proc(), lambda: stray, reader, local_port=50111,
                                remote_end="/d/r.sock").reason == REASON_SSH_CONFIG_FORWARDS
