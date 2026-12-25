import pathlib
import runpy
import sys

from ouroboros import extension_companion
from ouroboros.extension_companion import (
    CompanionDescriptor,
    CompanionSupervisor,
    init_server_process_pid,
)
from tests._extension_dispatch_harness import _restore_server_pid  # noqa: F401 (autouse fixture)


def test_companions_start_only_in_server_process(tmp_path: pathlib.Path) -> None:
    init_server_process_pid(999999)
    supervisor = CompanionSupervisor(tmp_path)
    descriptor = CompanionDescriptor(
        skill_name="demo",
        name="worker_skip",
        command=[sys.executable, "-c", "raise SystemExit(99)"],
        cwd=tmp_path,
        env={},
    )

    assert supervisor.start(descriptor) is False
    assert supervisor.snapshot() == {}


def test_fresh_worker_import_is_not_server_process(monkeypatch) -> None:
    monkeypatch.delenv("OUROBOROS_SERVER_PROCESS_PID", raising=False)
    fresh = runpy.run_path(extension_companion.__file__)
    assert fresh["is_server_process"]() is False
