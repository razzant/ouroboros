"""Durability of Windows local foreground records; no flush on the emergency paths."""
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from ouroboros import install_identity, owned_shutdown, platform_layer, process_custody as custody, tool_custody, utils
from ouroboros import workspace_executor as executor


@pytest.fixture(autouse=True)
def isolated_install(tmp_path, monkeypatch):
    # Minting the install identity has its own fsync, not a custody write under test.
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    install_identity.initialize_install()


@pytest.mark.parametrize("fault", [None, "file"])
def test_executor_flush_before_index_and_unconfirmed_publication(tmp_path, monkeypatch, fault):
    folder = tmp_path / "state/workspace_executor_processes"
    calls, failed = [], []
    monkeypatch.setattr(tool_custody, "retain_unconfirmed_host_operation", failed.append)
    monkeypatch.setattr(owned_shutdown, "record_executor_process", lambda path, _row: calls.append(("index", path)) or True)
    monkeypatch.setattr(owned_shutdown, "forget_executor_process", lambda path: calls.append(("forget", path)))

    def sync(fd):
        calls.append(("stage", os.fstat(fd).st_size, list(folder.glob("*.json"))))
        if fault == "file":
            raise OSError("sync refused before rename")

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(executor, "IS_WINDOWS", True)
    result = executor._register_process(tmp_path, {"record_type": "foreground", "executor_type": "local", "host_pid": 0})
    assert calls[0][0] == "stage" and calls[0][1] > 0 and not calls[0][2]
    assert failed == (["executor_custody_write_failed"] if fault else [])
    if fault == "file":
        assert result is None and len(calls) == 1 and not list(folder.iterdir())
    else:
        [path] = folder.glob("*.json")
        assert result == path and calls[1:] == [("index", path)]
        assert executor._valid_process_record(path, executor._load_process_record(path), check_identity=False)


def test_panic_daemon_stop_and_request_only_do_not_wait_for_flush(tmp_path, monkeypatch):
    from ouroboros import server_control

    row = {"pid": 1234, "purpose": "claudexor_daemon", "scope": "daemon"}
    path = custody.ledger_path(tmp_path)
    assert utils.append_jsonl(path, row)
    monkeypatch.setattr(custody, "IS_WINDOWS", True)
    monkeypatch.setattr(custody, "_fingerprint_matches", lambda _entry, *, require_measured=False: require_measured)
    monkeypatch.setattr(custody, "signal_recorded", lambda _entry, **kw: kw["at_once"])
    monkeypatch.setattr(custody, "recorded_tree_owed", lambda _: False)
    monkeypatch.setattr(owned_shutdown, "forget_ledgered_rows", lambda *_: True)
    monkeypatch.setattr(executor, "_FOREGROUND", {})
    monkeypatch.setattr(executor, "_SERVICES", {})
    monkeypatch.setattr(executor, "_panic_requested", False)
    monkeypatch.setattr(os, "fsync", lambda _: pytest.fail("Panic must not flush custody"))
    assert server_control._retained_daemon_panic_step(tmp_path) == [row["pid"]]
    assert path.read_bytes() == b""
    assert executor.kill_all_foreground(tmp_path, request_only=True) == []
    assert executor.kill_all_services(tmp_path, request_only=True) == []


def test_panic_reaches_handle_during_stalled_flush(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    proc = Mock(pid=41001)
    request = Mock(return_value={'requested': True})
    monkeypatch.setattr(executor, '_FOREGROUND', {})
    monkeypatch.setattr(executor, '_panic_requested', False)
    monkeypatch.setattr(executor, 'IS_WINDOWS', True)
    monkeypatch.setattr(executor, '_host_fingerprint', lambda _: {})
    monkeypatch.setattr(executor, 'request_process_tree_kill', request)
    monkeypatch.setattr(owned_shutdown, 'record_executor_process', lambda *_: True)

    def stall(_fd):
        entered.set()
        assert release.wait(10)

    monkeypatch.setattr(os, 'fsync', stall)
    with ThreadPoolExecutor(2) as pool:
        writer = pool.submit(executor._hold_foreground, proc, Mock(kind='local', executor_id='fake'), Mock(), tmp_path, {})
        try:
            assert entered.wait(5)
            panic = pool.submit(executor.kill_all_foreground, tmp_path, request_only=True)
            assert panic.result(timeout=3) == [{'executor_type': 'local', 'requested': True}]
            request.assert_called_once_with(proc)
            assert not writer.done()
        finally:
            release.set()
        assert writer.result() is not None
