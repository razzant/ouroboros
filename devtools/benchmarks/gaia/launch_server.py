"""The one server a GAIA launch owns: up before the eval, stopped when the launch ends.

It runs from a private clone of the checkout under test, on this launch's own data root, ports and
settings file, inside the same answer-cache mask as every other solver process. Attempts only connect
to it. Everything that is stopped here was started here: the process this object holds, the server
recorded in this launch's own data root, and the successors that root's own ledger proves.
"""
from __future__ import annotations

import contextlib
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

from devtools.benchmarks.common.run_profile import ForeignDataRoot, claim_data_root, clone_checkout
from devtools.benchmarks.common.server_runner import IsolatedServer, alarm_deferred
from devtools.benchmarks.gaia import bwrap_isolate
from ouroboros.cli import ConnectionCLIError
from ouroboros.platform_layer import IS_WINDOWS, deliver_signal, kill_pid_tree, subprocess_new_group_kwargs
from ouroboros.process_containment import process_group_has_live_members
from ouroboros.server_process import read_verified_service_binding


class ServerNotStarted(RuntimeError):
    """This launch's own server did not come up, so no task was sent."""


class LaunchServer(IsolatedServer):
    """``IsolatedServer`` behind the answer-cache mask, on the ports and scratch folder of one launch."""

    def __init__(self, clone: pathlib.Path, data_root: pathlib.Path, settings_path: pathlib.Path, *,
                 port: int, host_service_port: int, user_files: pathlib.Path, stdio_path: pathlib.Path,
                 shared_files: pathlib.Path | None = None, expected_settings_sha256: str | None = None) -> None:
        super().__init__(clone, data_root, settings_path, settings_authoritative_env=True, stdio_path=stdio_path,
                         expected_settings_sha256=expected_settings_sha256)
        self.port, self.host_service_port = port, host_service_port
        self.base_url = f"http://{self.host}:{port}"
        self.user_files = user_files
        self.shared_files = shared_files
        self.masked, self.masked_dirs = False, []

    def _env(self) -> dict:
        return {**super()._env(), "OUROBOROS_USER_FILES_ROOT": str(self.user_files),
                "OUROBOROS_DELIVERABLES_ROOT": str(self.user_files / "Deliverables")}

    def start(self, ready_timeout: float = 300.0) -> "LaunchServer":
        server = [sys.executable, "server.py"]
        try:
            command = bwrap_isolate.wrap(server, launch=self.data_root.parent, shared_files=self.shared_files,
                                         user_files=self.user_files)
        except SystemExit as exc:  # the mask was asked for and its program is missing
            raise ServerNotStarted(str(exc)) from exc
        self.masked, self.masked_dirs = command != server, bwrap_isolate.masked_dirs(command)
        self._read_authoritative_settings()
        self._patch_settings_ports()
        descriptor = os.open(self.stdio_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(descriptor, "ab") as sink:
            self.proc = subprocess.Popen(command, cwd=str(self.clone), env=self._env(), stdout=sink,
                                         stderr=subprocess.STDOUT, **subprocess_new_group_kwargs())
        try:
            self._wait_ready(ready_timeout)
        except BaseException:
            self.stop()
            raise
        return self

    def stop(self) -> list[str]:
        """Stop this launch's server; behind the mask, let the server leave before the mask does.

        ``bwrap`` stays as the server's parent and dies at once of a signal to the group, which would
        end the wait while the server is still finishing. So the server itself is asked, by the binding
        it recorded in this launch's own data root, and ``bwrap`` leaves after it."""
        with alarm_deferred():
            pid = self.proc.pid if self.proc is not None else 0
            if self.masked and pid and self.proc.poll() is None:
                self._stop_behind_mask(pid)
            unconfirmed = super().stop()
            if pid and not IS_WINDOWS and process_group_has_live_members(pid):
                # Its leader is gone, so nothing proves who these are: told, never signalled.
                unconfirmed.append(f"server {pid}: its process group still has live members")
        self.stop_unconfirmed = unconfirmed
        return unconfirmed

    def _stop_behind_mask(self, pid: int) -> None:
        deadline = time.monotonic() + self.stop_grace_sec
        try:
            deliver_signal(int(read_verified_service_binding(self.data_root, "main")["pid"]), graceful=True)
        except (ConnectionCLIError, KeyError, TypeError, ValueError):
            deadline = 0.0  # it never recorded itself, so there is no one to ask
        while self.proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        if self.proc.poll() is None:
            kill_pid_tree(pid, include_process_group=True)
            with contextlib.suppress(subprocess.TimeoutExpired):
                self.proc.wait(timeout=5)


@contextlib.contextmanager
def _sigterm_unwinds() -> Iterator[None]:
    """Turn a polite stop of the launcher into an ordinary exit, so its server is stopped on the way out."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def leave(_signum: int, _frame: Any) -> None:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second one must not cut the stop short
        raise SystemExit(143)

    previous = signal.signal(signal.SIGTERM, leave)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL if previous is None else previous)


@contextlib.contextmanager
def own_server(launch: pathlib.Path, repo: pathlib.Path, settings_path: pathlib.Path, *, port: int,
               host_service_port: int, user_files: pathlib.Path, record: dict[str, Any],
               shared_files: pathlib.Path | None = None, expected_settings_sha256: str | None = None) -> Iterator[LaunchServer]:
    """This launch's server for the length of the block; ``record`` receives what ran and how it ended."""
    data_root, clone = launch / "ouroboros_data", launch / "seed" / "repo"
    server: LaunchServer | None = None
    with _sigterm_unwinds():
        try:
            try:
                record["data_root"] = claim_data_root(data_root, fresh=True)
                record["untracked_files_left_behind"] = clone_checkout(repo, clone)
                server = LaunchServer(clone, data_root, settings_path, port=port, user_files=user_files,
                                      host_service_port=host_service_port, stdio_path=launch / "server.log",
                                      shared_files=shared_files, expected_settings_sha256=expected_settings_sha256)
                server.start()
            except (ForeignDataRoot, OSError, RuntimeError) as exc:
                raise ServerNotStarted(f"this launch's own server did not start: {exc}") from exc
            record["answer_cache_masked"] = server.masked_dirs  # the folders covered; none without the mask
            record["runtime_attestation"] = {key: server.attestation.get(key) for key in (
                "runtime_version", "repo_head", "repo_version", "ok", "reason", "overridden")}
            yield server
        finally:
            if server is not None:
                record["stop_unconfirmed"] = server.stop()
