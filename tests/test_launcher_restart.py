"""The launcher must finish the restart with the code it loaded before the server ran."""
from contextlib import nullcontext
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest


REPO = Path(__file__).resolve().parents[1]
CASES = ("server", "audit-failure", "legacy", "no-receipt", "spawn-refused", "exec", "windows", "windows-refused")
CHECKOUT = {"ouroboros", "supervisor", *(path.stem for path in REPO.glob("*.py"))}


def test_restart_after_checkout(tmp_path):
    from ouroboros.test_environment import isolated_environment
    from supervisor.restart_returns import record_named_returns
    from tests._shared import suite_python

    # Prepare once, outside the launcher: only the server has loaded the receipt writers.
    env = isolated_environment(tmp_path, tmp_path / "checkout")
    assert record_named_returns(Path(env["OUROBOROS_DATA_DIR"]), "tx", extension_only=False, task_ids={"saved"})
    result = subprocess.run([suite_python(), "-m", "tests.test_launcher_restart", str(os.getpid())],
                            cwd=REPO, env=env, capture_output=True, text=True, timeout=90)
    assert result.returncode == 0 and result.stdout.splitlines() == list(CASES), result.stdout + result.stderr


def _cold_restarts(pid):
    from ouroboros.test_environment import isolated_environment

    prepared = Path(os.environ["OUROBOROS_DATA_DIR"])
    for case in CASES:
        base = prepared.parent / case
        target = base / "checkout"
        (target / "ouroboros").mkdir(parents=True)
        (target / "ouroboros/delegate_restart_records.py").touch()
        env = isolated_environment(base, target)
        if case != "no-receipt":
            shutil.copytree(prepared, env["OUROBOROS_DATA_DIR"], dirs_exist_ok=True)
        # Drop whole packages, including parents' submodule attributes and all transport doubles.
        # Keep third-party extensions loaded: they need not support reinitialization.
        for name in tuple(sys.modules):
            if name.partition(".")[0] in CHECKOUT:
                del sys.modules[name]
        with (patch.dict(os.environ, env, clear=True),
              patch.object(sys, "meta_path", sys.meta_path.copy()), patch.object(logging.root, "handlers", []),
              patch.object(sys, "excepthook", sys.excepthook), patch.object(threading, "excepthook", threading.excepthook)):
            try:
                _exercise_launcher(pid, case)
                print(case, flush=True)  # even an unexpected _exit(0) must fail the parent
            finally:
                for handler in logging.root.handlers:
                    handler.close()


class Handoff(BaseException):
    """A simulated exec or spawn reached the process boundary."""


def _source_transport(launcher, case):
    """Use the real change detector, import probe and handover, with Git and process calls doubled."""
    boot = sys.modules["ouroboros.launcher_bootstrap"]
    platform_layer = sys.modules["ouroboros.platform_layer"]
    windows = case.startswith("windows")
    native = platform_layer.IS_WINDOWS
    calls = []

    def diff(argv, **kwargs):
        assert argv[1:5] == ["diff", "--quiet", "before", "after"]
        platform_layer.IS_WINDOWS = windows  # only during the source transfer, never real file locking
        return SimpleNamespace(returncode=1)

    def probe(argv, **kwargs):
        assert argv[1] == "-c" and argv[2].startswith("import launcher")
        calls.append("probe")
        return SimpleNamespace(returncode=0)

    def replace(command, env, **kwargs):
        calls.append((command, env))
        if case == "windows-refused":
            platform_layer.IS_WINDOWS = native
            raise OSError("replacement refused")
        if windows:
            return SimpleNamespace(pid=123)
        raise Handoff

    def leave(code):
        calls.append(code)
        raise Handoff

    boot._LOADED_CHECKOUT_SHA = "before"
    boot.checkout_sha = lambda repo: "after"
    boot.subprocess = SimpleNamespace(run=diff, Popen=replace)
    boot.os = SimpleNamespace(**vars(os))
    boot.os.execve = lambda executable, command, env: replace(command, env)
    boot.os._exit = leave
    launcher._hidden_run = probe
    launcher.IS_MACOS = False  # POSIX without AppKit
    launcher.release_pid_lock = lambda: calls.append("release")
    launcher.acquire_pid_lock = lambda: calls.append("reacquire") or True
    sys.modules["ouroboros.launcher_windows_runtime"].IS_WINDOWS = windows  # portable copy in the isolated home
    platform_layer.inheritable_self_handle = lambda: nullcontext((501, {}))
    platform_layer.inherited_console_kwargs = lambda: {}
    return calls


def _exercise_launcher(pid, case):
    import launcher
    from ouroboros import delegate_recovery as recovery  # launcher.main observes the Windows parent
    from tests.launcher_network_guard import deny_real_network

    root, key = launcher.DATA_DIR, recovery.PLANNED_RESTART_TRANSACTION_ENV
    assert root == Path(os.environ["OUROBOROS_DATA_DIR"]) and launcher.REPO_DIR == root.parent / "checkout"
    events = root / "logs/events.jsonl"
    if case == "audit-failure":
        events.mkdir()  # actual append fails at the OS
    source = case in {"exec", "windows", "windows-refused"}
    calls = _source_transport(launcher, case) if source else []
    refused, starts, retained = [], [], []

    class ChangedCheckout:
        def find_spec(self, fullname, path, target=None):
            if fullname.partition(".")[0] in CHECKOUT:
                refused.append(fullname)  # even a caught ImportError fails this test
                raise ImportError(fullname)

    def exited():
        assert bool(launcher._generation_at) == source  # both a ready server and one that exited before serving
        if case == "legacy":
            (launcher.REPO_DIR / "ouroboros/delegate_restart_records.py").unlink()
        # The first cleanup saw an empty ledger. Only the next one has a row to identify.
        daemon = {"pid": os.getpid(), "purpose": "claudexor_daemon", "scope": "daemon",
                  "kernel_birth": sys.modules["ouroboros.platform_layer"].process_start_time(os.getpid())}
        (root / "state/process_ledger.jsonl").write_text(json.dumps(daemon) + "\n")
        sys.modules["ouroboros.process_custody"].pid_is_alive = lambda n: n == os.getpid()  # no signal probes
        sys.meta_path.insert(0, ChangedCheckout())
        return 42

    def spawn(command, *, env, **kwargs):
        starts.append(env.get(key))
        if len(starts) == 2:
            if case == "spawn-refused":
                raise OSError("server spawn refused")
            raise Handoff
        if source:
            launcher.PORT_FILE.write_text("1")
        return SimpleNamespace(pid=pid, stdout=None, poll=lambda: None if source else 42, wait=exited, returncode=42)

    launcher._hidden_popen = spawn
    sys.modules["ouroboros.launcher_readiness"].read_health = lambda *a: b"{}"
    launcher.IS_WINDOWS = False  # no Job assignment to a fixture PID
    launcher.threading = SimpleNamespace(Thread=lambda **kw: SimpleNamespace(start=lambda: None))
    launcher._write_server_process_record = lambda *a, **kw: None
    launcher._reap_same_install_strays_impl = lambda *a, **kw: retained.append(kw["retained_descendant_roots"]) or []
    launcher.hold_computer_awake = lambda: None
    launcher._shutdown_event.wait = lambda seconds: False
    launcher.sync_existing_repo_from_bundle = lambda context: None
    expected = pytest.raises(OSError, match="server spawn refused") if case == "spawn-refused" else pytest.raises(Handoff)
    with deny_real_network() as attempts, expected:
        launcher.agent_lifecycle_loop(1)
    assert not attempts and not refused, (attempts, refused)
    if source:
        assert calls[:2] == ["probe", "release"]
        command, env = calls[2]
        assert command[1] == str(launcher.REPO_DIR / "launcher.py")
        assert env[key] == "launcher-return-tx" and env["OUROBOROS_LAUNCHER_HANDOFF"] == "1"
        if case.startswith("windows"):
            assert env[recovery.PLANNED_RESTART_PARENT_ENV] == "501"
        assert calls[3:] == {"exec": [], "windows": [0], "windows-refused": ["reacquire"]}[case]
    if case in {"exec", "windows"}:
        assert starts == [None]
    else:
        offer = None if case in {"legacy", "no-receipt"} else "launcher-return-tx"
        assert starts == [None, offer] and key not in os.environ
        assert retained == [set(), {os.getpid()}]
    row = recovery.records.RestartLook(root).active
    if case == "no-receipt":
        assert not row and not events.exists()
        return
    status = "normal_exit_acknowledged" if case == "legacy" else "prepared"
    assert (row["status"], row["exit_code"], row["ack_source"]) == (status, 42, "launcher_waitpid")
    assert row["exit_acknowledged_at"] and row["updated_at"] and row["task_ids"] == ["saved"]
    if case == "audit-failure":
        log = (root / "logs/launcher.log").read_text(encoding="utf-8")
        assert log.count("append_jsonl: write not confirmed") == 1 and events.is_dir(), log
        return
    event, = map(json.loads, events.read_text().splitlines())
    assert event["type"] == "delegate_restart_transaction_acknowledged" and event["event_id"] and event["ts"]
    assert (event["restart_transaction_id"], event["receipt_status"], event["task_ids"]) == ("tx", status, ["saved"])


def test_audit_failure_preserves_handoff(tmp_path, monkeypatch, caplog):
    from ouroboros import delegate_recovery as recovery
    from supervisor.restart_returns import record_named_returns

    key = recovery.PLANNED_RESTART_TRANSACTION_ENV
    monkeypatch.setenv(key, "")
    assert record_named_returns(tmp_path, "tx", extension_only=False, task_ids={"saved"})
    observed = []

    def broken_log(root):
        observed.append((recovery.records.RestartLook(root).active, os.environ[key]))
        raise OSError("audit unavailable")

    monkeypatch.setattr(recovery.custody, "event_log_path", broken_log)
    caplog.clear()
    assert recovery.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42,
                                                      bind_successor=True)
    row = recovery.records.RestartLook(tmp_path).active
    assert row["exit_code"] == 42 and row["task_ids"] == ["saved"]
    assert observed == [(row, "launcher-return-tx")] and os.environ[key] == "launcher-return-tx"
    assert len(caplog.records) == 1 and "audit unavailable" in caplog.text


if __name__ == "__main__":
    if os.environ.get("OUROBOROS_PYTEST_ACTIVE") != "1" or not os.environ.get("OUROBOROS_DATA_DIR"):
        raise SystemExit("Run through pytest with an isolated data root")
    _cold_restarts(int(sys.argv[1]))
