"""A measured stranger ends stale custody; an unknown or live owner does not."""

import json
import time

import pytest

from ouroboros import owned_shutdown as owned, platform_layer, process_custody as custody

BORN, ANOTHER = "darwin-start:1793143271.251840", "darwin-start:1793143299.000001"


@pytest.fixture
def member(tmp_path, monkeypatch):
    row = {"pid": 600, "pgid": 600, "purpose": "service:fixture", "scope": "task",
           "owner_task": "task", "session_id": "previous-generation",
           "fingerprint": {"start_time": BORN, "cmd_sha256": custody._cmd_sha256("service")}}
    state = {"alive": True, "birth": BORN, "command": row["fingerprint"]["cmd_sha256"]}
    signals = []
    monkeypatch.setattr(custody, "IS_WINDOWS", False)
    monkeypatch.setattr(custody, "pid_is_alive", lambda _: state["alive"])
    monkeypatch.setattr(custody, "pid_is_zombie", lambda _: False)
    monkeypatch.setattr(custody, "process_start_time", lambda _: state["birth"])
    monkeypatch.setattr(custody, "_live_cmd_sha256", lambda _: state["command"])
    monkeypatch.setattr(custody, "process_group_has_live_members", lambda _: state["alive"])
    monkeypatch.setattr(owned, "_exit_proven", lambda _: not state["alive"])
    monkeypatch.setattr(platform_layer, "kill_pid_tree", lambda pid, **_: signals.append(pid))
    monkeypatch.setattr(custody, "kill_process_group_id", lambda pid, **_: signals.append(pid))
    assert owned.record_ledgered_process(tmp_path, row)
    owned._stamp(tmp_path, "stop_requested_at", owned._is_stop_target)
    return row, state, signals


def _stop(root, *, expired=False):
    [entry] = owned.owned_records(root)
    return owned._stop_ledgered(root, entry, time.monotonic() + (-1 if expired else 30), set())


def _outcomes(root):
    path = root / "logs" / "supervisor.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def test_foreign_leader_is_retired_without_signals_or_a_wait(tmp_path, monkeypatch, member):
    row, state, signals = member
    state["birth"] = ANOTHER
    monkeypatch.setattr(owned.time, "sleep", lambda _: pytest.fail("waiting for a stranger"))
    assert not custody._service_group_survives_leader(row)
    assert _stop(tmp_path)
    assert signals == [] and owned.owned_records(tmp_path) == []
    [event] = _outcomes(tmp_path)
    assert event["outcome"] == "not_ours" and event["record_id"] == "pid-600"
    assert event["mismatches"] == ["start_time"]
    assert event["recorded"]["start_time"] != event["measured"]["start_time"]
    assert owned.finish_unconfirmed_stops(tmp_path) == {"retried": 0, "confirmed": 0, "unconfirmed": 0}

    # The recorded process itself, under whatever command it runs by now: the ordinary signal/exit path.
    state.update(birth=BORN, command="what it became by exec")
    assert owned.record_ledgered_process(tmp_path, row)
    monkeypatch.setattr(custody, "kill_process_group_id",
                        lambda pid, **_: (signals.append(pid), state.update(alive=False)))
    assert _stop(tmp_path)
    assert signals == [600] and owned.owned_records(tmp_path) == []
    assert _outcomes(tmp_path) == [event]


@pytest.mark.parametrize("unknown", [False, True])
@pytest.mark.parametrize("pgid", [0, 600])
def test_failed_signal_or_unreadable_identity_never_expires_custody(tmp_path, monkeypatch, member, unknown, pgid):
    row, state, signals = member
    row["pgid"] = pgid
    assert owned.record_ledgered_process(tmp_path, row)
    if unknown:
        state.update(birth="", command="")
    assert custody.measured_identity_mismatch(row) == {}
    assert not _stop(tmp_path, expired=True)  # EPERM/no-op cannot prove an exit
    assert len(owned.owned_records(tmp_path)) == 1 and _outcomes(tmp_path) == []
    assert signals == ([] if unknown else [600])  # a live PID whose birth cannot be read is nobody's to signal
    # A missing leader and missing group do prove exit, independently of the deadline.
    state["alive"] = False
    assert _stop(tmp_path)
    assert owned.owned_records(tmp_path) == []


def test_a_group_the_process_does_not_lead_is_its_parents_and_is_never_signalled(tmp_path, monkeypatch, member):
    """A worker used to be recorded before its own ``setsid``: its row then named the server's group."""
    row, state, signals = member
    row.update(pgid=601, purpose="worker:1", scope="session")
    assert owned.record_ledgered_process(tmp_path, row)
    monkeypatch.setattr(platform_layer, "kill_pid_tree", lambda pid, **_: (signals.append(pid), state.update(alive=False)))
    assert _stop(tmp_path)
    assert signals == [600] and owned.owned_records(tmp_path) == []


def test_an_older_release_s_date_refutes_nothing_without_another_command_too(tmp_path, monkeypatch, member):
    """Its row holds ``ps``'s date in the language and zone of its writer: another date alone, like another command
    alone, may still be this process, and so may one whose date nobody could read. It stays recorded and unsignalled;
    both together, both read, are another process. ``ps`` spells an argument outside ASCII by language too: the plain
    spelling of the same command is the same command."""
    row, state, signals = member
    row["pgid"], row["fingerprint"]["start_time"] = 0, "четверг, 24 декабря 2026 г. 07:41:59"
    assert owned.record_ledgered_process(tmp_path, row)
    ours, another, english = row["fingerprint"]["cmd_sha256"], "another-command", "Thu Dec 24 07:41:59 2026"
    for read, command, plain in (("", ours, ""), (english, ours, ""), (row["fingerprint"]["start_time"], another, ""),
                                 ("", another, another), (english, another, ours)):
        for name in ("process_start_time_legacy", "process_start_date"):
            monkeypatch.setattr(custody, name, lambda _, read=read: read)
        monkeypatch.setattr(custody, "_plain_cmd_sha256", lambda _, plain=plain: plain)
        state["command"] = command
        assert custody._fingerprint_matches(row) and custody.measured_identity_mismatch(row) == {}
        assert not custody._fingerprint_matches(row, require_measured=True)
        assert not _stop(tmp_path) and signals == [] and len(owned.owned_records(tmp_path)) == 1
    monkeypatch.setattr(custody, "_plain_cmd_sha256", lambda _: another)
    assert custody.measured_identity_mismatch(row)["mismatches"] == ["start_time", "cmd_sha256"]


@pytest.mark.parametrize("purpose,scope", [("worker:1", "session"), ("service:kept", "daemon")])
def test_the_update_door_leaves_a_row_it_may_not_stop_to_the_sweep(tmp_path, monkeypatch, member, purpose, scope):
    """A stranger on the pid of a row that is no task or session service costs the door no measurement and no record;
    the row stays as it is, and the ordinary sweep journals the refutation and retires it."""
    row, state, signals = member
    row.update(purpose=purpose, scope=scope)
    assert custody.append_jsonl(custody.ledger_path(tmp_path), row)
    stored = custody.ledger_path(tmp_path).read_bytes()
    state["birth"] = ANOTHER
    with monkeypatch.context() as patch:
        patch.setattr(custody, "pid_is_alive", lambda _: pytest.fail("measured a row the door may not stop"))
        assert custody.quiesce_custodied_services(tmp_path, timeout_sec=0) == (True, [])
    assert custody.ledger_path(tmp_path).read_bytes() == stored and _outcomes(tmp_path) == []
    assert custody.reap_orphaned_processes(tmp_path) == []
    assert custody._read_ledger(tmp_path) == [] and signals == []
    assert [event["outcome"] for event in _outcomes(tmp_path)] == ["not_ours"]


@pytest.mark.parametrize("operation", ["stop", "reap", "quiesce"])
def test_refutation_must_be_recorded_before_retirement(tmp_path, monkeypatch, member, operation):
    row, state, signals = member
    assert custody.append_jsonl(custody.ledger_path(tmp_path), row)
    state["birth"] = ANOTHER

    def attempt():
        if operation == "stop":
            return _stop(tmp_path)
        if operation == "reap":
            assert custody.reap_orphaned_processes(tmp_path) == []
        else:
            custody.quiesce_custodied_services(tmp_path, timeout_sec=0)

    with monkeypatch.context() as patch:
        patch.setattr(custody, "record_not_ours", lambda *_, **__: False)
        attempt()
    assert owned.owned_records(tmp_path) and custody._read_ledger(tmp_path) == [row]
    assert _outcomes(tmp_path) == [] and signals == []
    attempt()
    assert owned.owned_records(tmp_path) == [] and signals == []
    assert _outcomes(tmp_path)[0]["outcome"] == "not_ours"
    if operation != "stop":
        assert custody._read_ledger(tmp_path) == []


def test_retirement_cannot_forget_a_concurrently_registered_successor(tmp_path, monkeypatch, member):
    row, state, signals = member
    state["birth"] = ANOTHER
    successor = {**row, "fingerprint": {**row["fingerprint"], "start_time": ANOTHER}}
    record = custody.record_not_ours

    def record_and_register(*args, **kwargs):
        assert record(*args, **kwargs)
        assert owned.record_ledgered_process(tmp_path, successor)
        return True

    monkeypatch.setattr(custody, "record_not_ours", record_and_register)
    _stop(tmp_path)
    assert owned.owned_records(tmp_path)[0]["ledger_entry"] == successor
    assert signals == []
