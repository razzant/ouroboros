"""Read-only evidence for singleton task writers, independent of folder retirement (#5784)."""
from __future__ import annotations

import json
import subprocess

import pytest

from ouroboros import launch_custody as lc
from ouroboros import owned_shutdown, process_census, process_scope
from ouroboros import platform_layer as pl
from ouroboros import process_custody as pc
from ouroboros import process_identity as identity

PID = 880201
OWNER = "synthetic-task"
START = "Mon Jan 1 00:00:00 2024"
DARWIN = "darwin-start:1704067200.000001"
WINDOWS = "win-filetime:133485408000000001"
LINUX = "12345." + "a" * 32


@pytest.fixture
def observed(monkeypatch):
    state = {"birth": DARWIN, "live": True, "group": PID, "gone": False}
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected ps or signal command"))
    for mod in (pc, pl):
        monkeypatch.setattr(mod, "process_group_id", lambda pid: state["group"])
        monkeypatch.setattr(mod, "pid_is_alive", lambda pid: not state["gone"])
        monkeypatch.setattr(mod, "pid_provably_gone", lambda pid: state["gone"])
    monkeypatch.setattr(identity, "process_kernel_birth", lambda pid: state["birth"])
    monkeypatch.setattr(identity, "observe_process", lambda pid: (state["birth"], state["live"]))
    monkeypatch.setattr(pc, "process_fingerprint", lambda *a: {"start_time": START, "cmd_sha256": "a" * 64})
    return state


def _selected(root):
    paths = pc.ledger_path(root), owned_shutdown.owned_processes_path(root)
    before = {p: p.read_bytes() for p in paths if p.exists()}
    selected = lc.unsettled_rows(root, {OWNER})
    assert {p: p.read_bytes() for p in paths if p.exists()} == before
    return [state for row, state in selected if row["pid"] == PID]


@pytest.mark.parametrize("recorded,current,live,expected", [
    (DARWIN, DARWIN, True, ["live"]),
    (DARWIN, "darwin-start:1704067200.000002", True, []),
    (DARWIN, WINDOWS, True, ["unknown"]), (DARWIN, START, True, ["unknown"]),
    (DARWIN, None, None, ["unknown"]), (None, None, False, []),
    (DARWIN, DARWIN, None, ["unknown"]), ("12345.", "12345", True, ["unknown"]),
])
def test_recorded_birth_in_both_stores_decides_the_writer(tmp_path, observed, recorded, current, live, expected):
    observed["birth"] = recorded
    row = pc.record_process(tmp_path, pid=PID, cmd=["synthetic"], purpose="synthetic-tool",
                            scope="task", owner_task_id=OWNER)
    [ledger] = pc._read_ledger(tmp_path)
    [record] = owned_shutdown.owned_records(tmp_path, strict=True)
    assert row["kernel_birth"] == ledger["kernel_birth"] == record["ledger_entry"]["kernel_birth"] == (recorded or "")
    assert record["birth"] == ledger["fingerprint"]["start_time"] == START
    observed.update(birth=current, live=live)
    assert _selected(tmp_path) == expected


@pytest.mark.parametrize("fingerprint,birth", [
    ({"start_time": START, "start_time_boot": LINUX}, LINUX), ({"start_time": WINDOWS}, WINDOWS),
])
def test_record_process_reuses_validated_fingerprint_birth(tmp_path, monkeypatch, observed, fingerprint, birth):
    monkeypatch.setattr(pc, "process_fingerprint", lambda *_: fingerprint)
    monkeypatch.setattr(identity, "process_kernel_birth", lambda _: pytest.fail("second PID sample"))
    row = pc.record_process(tmp_path, pid=PID, cmd=[], purpose="query_data", scope="task", owner_task_id=OWNER)
    assert row["kernel_birth"] == birth
    observed.update(birth=birth)
    assert _selected(tmp_path) == ["live"]


def test_retry_boot_id_only_at_spawn_without_resampling_pid(tmp_path, monkeypatch, observed):
    monkeypatch.setattr(pl, "IS_LINUX", True)
    monkeypatch.setattr(pl, "_proc_boot_id", lambda: "a" * 32)
    monkeypatch.setattr(pc, "process_fingerprint", lambda *_: {"start_time": "12345", "start_time_boot": "12345."})
    monkeypatch.setattr(identity, "process_kernel_birth", lambda _: pytest.fail("second PID sample"))
    row = pc.record_process(tmp_path, pid=PID, cmd=[], purpose="query_data", scope="task", owner_task_id=OWNER)
    assert row["kernel_birth"] == LINUX
    assert lc._fingerprint_birth(row) == "12345."  # never attach the current boot when reading an old record


def _legacy(root, purpose="query_data", **changes):
    entry = dict(pid=PID, pgid=PID, scope="task", owner_task=OWNER, purpose=purpose,
                 fingerprint={"start_time": START, "cmd_sha256": "a" * 64})
    entry.update(changes)
    path = pc.ledger_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entry) + "\n", encoding="utf-8")
    return entry


@pytest.mark.parametrize("purpose,expected", [("query_data", []), ("other", ["unknown"])])
def test_only_a_known_posix_session_leader_can_be_refuted_by_group(tmp_path, monkeypatch, observed, purpose, expected):
    monkeypatch.setattr(pc, "IS_WINDOWS", False)
    _legacy(tmp_path, purpose)
    observed.update(group=PID + 1, birth=None)
    assert _selected(tmp_path) == expected


@pytest.mark.parametrize("kernel", [None, "", LINUX, "12345."])
def test_session_evidence_survives_incomparable_or_empty_birth(tmp_path, monkeypatch, observed, kernel):
    monkeypatch.setattr(pc, "IS_WINDOWS", False)
    _legacy(tmp_path, "memory_view", **({} if kernel is None else {"kernel_birth": kernel}))
    observed.update(birth="12345.")
    assert _selected(tmp_path) == ["unknown"]
    observed.update(group=PID + 1)
    assert _selected(tmp_path) == []


def test_empty_birth_keeps_valid_fingerprint_evidence(tmp_path, observed):
    _legacy(tmp_path, "unrelated", kernel_birth="", fingerprint={"start_time_boot": LINUX, "start_time": START})
    observed.update(birth=LINUX)
    assert _selected(tmp_path) == ["live"]
    observed.update(birth="12346." + "a" * 32)
    assert _selected(tmp_path) == []


def test_a_damaged_pid_copy_cannot_override_a_proven_exit(tmp_path, observed):
    _legacy(tmp_path)
    pending = owned_shutdown.owned_processes_path(tmp_path).with_name(owned_shutdown.PENDING_DIRNAME)
    pending.mkdir(exist_ok=True)
    (pending / f"pid-{PID}.broken.json").write_bytes(b"{")
    assert lc.read_custody(tmp_path).damaged == {f"pid-{PID}"}
    observed.update(birth=None, live=False)
    assert _selected(tmp_path) == []


@pytest.mark.parametrize("newer", [False, True], ids=["removal-alone", "newer-pending-copy"])
def test_a_helper_whose_removal_waits_is_no_version_of_its_pid(tmp_path, monkeypatch, observed, newer):
    """A compaction dropped a helper's row while the custody lock was contended, so the set's removal waits as a
    pending file. That helper holds nothing, alone or beside a newer helper under the same ``pid-<n>`` whose own
    copy waits too: the newer one is still judged, and the removed one does not come back as a version of the PID."""
    def spawn():
        return pc.record_process(tmp_path, pid=PID, cmd=["synthetic"], purpose="synthetic-tool", scope="task",
                                 owner_task_id=OWNER)

    assert spawn()["kernel_birth"] == DARWIN
    previous = pc.ledger_path(tmp_path).read_bytes()
    observed.update(birth=WINDOWS)  # a birth of another kind on that pid: the old helper alone reads unknown
    assert _selected(tmp_path) == ["unknown"]
    with monkeypatch.context() as contended:
        contended.setattr(owned_shutdown, "_update", lambda *args, **kwargs: False)
        pc._rewrite_ledger(tmp_path, [], previous=previous)
        if newer:
            assert spawn()["kernel_birth"] == WINDOWS
    pending = owned_shutdown.owned_processes_path(tmp_path).with_name(owned_shutdown.PENDING_DIRNAME)
    assert sorted(path.suffix for path in pending.iterdir()) == ([".forget", ".json"] if newer else [".forget"])
    assert _selected(tmp_path) == (["live"] if newer else [])


def test_a_removal_that_cannot_be_read_is_no_damaged_pid_copy(tmp_path, monkeypatch, observed):
    """A torn pending removal named for a PID is no registration that could name that PID's replacement: the selection
    stays whole and a reused PID is cleared as without it. The same bytes under a registration's name are such a copy."""
    monkeypatch.setattr(pc, "IS_WINDOWS", False)
    _legacy(tmp_path)
    observed.update(group=PID + 1, birth=None)  # another measured group refutes the recorded session leader: reused
    pending = owned_shutdown.owned_processes_path(tmp_path).with_name(owned_shutdown.PENDING_DIRNAME)
    pending.mkdir(exist_ok=True)
    torn = pending / f"pid-{PID}.broken.forget"
    torn.write_bytes(b"{")
    assert lc.read_custody(tmp_path).damaged == frozenset()
    assert lc.writer_selection(tmp_path, {OWNER}) == ([], [], True)
    torn.rename(torn.with_suffix(".json"))
    assert lc.writer_selection(tmp_path, {OWNER}) == ([], ["a pending process ownership copy cannot be read"], True)


def test_an_old_group_leader_does_not_add_a_storage_hold(tmp_path, monkeypatch, observed):
    monkeypatch.setattr(pc, "IS_WINDOWS", False)
    _legacy(tmp_path)
    monkeypatch.setattr(process_census, "read_identities", lambda pids: {PID: process_census._Identity("alive")})
    monkeypatch.setattr(pc, "pid_is_zombie", lambda pid: False)
    monkeypatch.setattr(pc, "process_command", lambda pid: "after-exec")
    for name in ("process_start_time", "process_start_time_legacy", "process_start_date"):
        monkeypatch.setattr(pc, name, lambda pid: "Sun Dec 31 16:00:00 2023")
    assert lc.retained_processes(tmp_path, lc.read_custody(tmp_path), matches=lambda *_: True) == []
    assert _selected(tmp_path) == ["unknown"]


@pytest.mark.parametrize("purpose", ["service:test", "workspace_service:test", "foreground_command:test", "maintenance"])
def test_independent_group_obligation_survives_leader_exit(tmp_path, monkeypatch, observed, purpose):
    _legacy(tmp_path, purpose)
    observed.update(live=False, gone=True)
    monkeypatch.setattr(pc, "pid_is_zombie", lambda pid: pytest.fail("zombie probe of a gone PID"))
    monkeypatch.setattr(pc, "process_group_has_live_members", lambda pgid: pgid == PID)
    assert _selected(tmp_path) == ["live"]
    monkeypatch.setattr(pc, "process_group_has_live_members", lambda pgid: False)
    assert _selected(tmp_path) == []


@pytest.mark.parametrize("holder,expected", [(WINDOWS, ["live"]), ("win-filetime:133485408000000002", [])])
def test_task_marker_on_windows_does_not_enter_the_singleton_path(tmp_path, monkeypatch, observed, holder, expected):
    """The row answers by the birth of whoever bears its number now, read natively: a stranger there is no service."""
    monkeypatch.setattr(pc, "IS_WINDOWS", True)
    monkeypatch.setattr(pc, "pid_is_zombie", lambda _pid: False)
    monkeypatch.setattr(pc, "process_start_time", lambda _pid: holder)

    def unexpected(*args, **kwargs):
        pytest.fail("Windows launch entered POSIX census or singleton observation")

    monkeypatch.setattr(identity, "observe_process", unexpected)
    monkeypatch.setattr(process_scope, "observe_owned_processes", unexpected)
    marker = process_census.LAUNCH_SCOPE_PREFIX + "a" * 32
    assert process_census.is_launch_marker(marker)
    _legacy(tmp_path, "service:test", scope_marker=marker, pgid=0, scope_birth=WINDOWS,
            fingerprint={"start_time": WINDOWS})
    assert _selected(tmp_path) == expected


def test_relative_writer_address_needs_a_known_base(tmp_path, monkeypatch):
    from pathlib import Path

    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    gaps = []
    # Resolving a path from an unknown writer cwd would happen to work from this reader's cwd.
    assert list(lc._writer_drives(root, [Path("data/task_drives/owner")], gaps)) == []
    assert gaps


@pytest.mark.parametrize("state,kind", [("unknown", "process_exit_unconfirmed"),
                                        ("unreadable", "process_custody_unreadable")])
def test_cold_sleep_names_the_unconfirmed_pid(monkeypatch, state, kind):
    from types import SimpleNamespace

    from ouroboros import budget_pause, model_sleep

    blocker = lc.unconfirmed_process_blocker({"pid": PID, "purpose": "memory_view"}, state)
    monkeypatch.setattr(model_sleep, "cold_blockers", lambda *a, **kw: [blocker])
    monkeypatch.setattr(budget_pause, "request_pause", lambda *a, **kw: pytest.fail("blocked sleep parked"))
    ctx = SimpleNamespace(_model_sleep={"sleep_id": "s1", "mode": model_sleep.MODE_COLD},
                          _owner_wait_requested="sleep:s1", _owner_wait_deadline_at="later")
    limit = SimpleNamespace(tools=SimpleNamespace(_ctx=ctx), messages=[])
    model_sleep.enter_cold_sleep(limit)

    assert ctx._model_sleep is None
    assert ctx._owner_wait_requested == ctx._owner_wait_deadline_at == ""
    assert limit.messages == [{
        "role": "user",
        "content": "[SYSTEM NOTICE]\nYour cold sleep was not taken: "
                   f"{kind} {PID}. Sleep warm or wait for exit confirmation.",
    }]

    early = str(model_sleep.ColdSleepBlocked([blocker]))
    assert early.endswith(f"{kind} {PID}. Sleep warm or wait for exit confirmation")
