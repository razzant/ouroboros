"""#6847: the exit census of a pidless inline pseudo-slot.

An ``InlineCarrier`` pseudo-slot has no pid: its thread's end IS the confirmation. A joined
carrier must never appear in the census as unconfirmed PID 0 (which ``body_adoption.arm``
then reads as ``worker_exits_unconfirmed`` and a stop could target), a surviving carrier
stays unconfirmed under its slot marker instead of disappearing from the proof, and PID 0
is never a census entry. Both passes are covered: ``_confirm_dead_slots`` directly and
``kill_workers`` (whose census the exit tail arms on).
"""

import threading

import pytest

from supervisor import workers
from supervisor.inline_carrier import InlineCarrier


@pytest.fixture
def census_table(tmp_path, monkeypatch):
    (tmp_path / "logs").mkdir()
    (tmp_path / "state").mkdir()
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "_LAST_WORKER_EXIT_CENSUS", None)
    monkeypatch.setattr("supervisor.queue.persist_queue_snapshot", lambda **kw: True)
    workers.WORKERS.clear()
    yield
    workers.WORKERS.clear()


def _joined_carrier() -> InlineCarrier:
    """A carrier whose body ran to its end and was joined: dead, with no pid."""
    done = threading.Event()
    carrier = InlineCarrier(done.set, name="inline-joined")
    carrier.start()
    assert done.wait(5)
    carrier.join(5)
    assert not carrier.is_alive()
    return carrier


def _surviving_carrier(release: threading.Event) -> InlineCarrier:
    """A carrier whose body is still blocked: alive after any cooperative teardown."""
    carrier = InlineCarrier(release.wait, name="inline-survivor")
    carrier.start()
    assert carrier.is_alive()
    return carrier


def test_joined_inline_carrier_is_confirmed_dead_by_the_direct_pass(census_table):
    carrier = _joined_carrier()
    slot = workers.Worker(wid=0, proc=carrier, in_q=object(), busy_task_id="t-joined")
    dead_pids, unconfirmed, dead_workers = workers._confirm_dead_slots([slot])
    assert unconfirmed == []  # never an unconfirmed PID 0 (#6847)
    assert dead_pids == set()  # the pseudo-slot has no pid to name
    assert dead_workers == {(0, "t-joined")}  # its slot is in the confirmed-dead proof


def test_joined_inline_carrier_clears_the_kill_workers_census(census_table):
    carrier = _joined_carrier()
    workers.WORKERS[0] = workers.Worker(wid=0, proc=carrier, in_q=object(), busy_task_id="t-joined")
    assert workers.kill_workers(force=True, archive_service_logs=False) is True
    census = workers.last_worker_exit_census()
    assert census["unconfirmed"] == []
    assert census["doomed"] == [] and census["dead"] == []  # no pid, and never PID 0
    # A second cleanup over the now empty table reports no unconfirmed exits.
    assert workers.kill_workers(force=True, archive_service_logs=False) is True
    census = workers.last_worker_exit_census()
    assert census["unconfirmed"] == [] and census["doomed"] == [] and census["dead"] == []


def test_surviving_inline_carrier_stays_unconfirmed_by_slot_not_pid0(census_table):
    release = threading.Event()
    carrier = _surviving_carrier(release)
    try:
        slot = workers.Worker(wid=-2, proc=carrier, in_q=object(), busy_task_id="t-survivor")
        dead_pids, unconfirmed, dead_workers = workers._confirm_dead_slots([slot])
        assert dead_pids == set() and dead_workers == set()
        assert unconfirmed == ["inline:-2"]  # the live thread stays in the proof, by its slot
        assert 0 not in unconfirmed  # PID 0 is never a stop target
    finally:
        release.set()
        carrier.join(5)


def test_kill_workers_census_keeps_a_surviving_carrier_unconfirmed(census_table):
    release = threading.Event()
    carrier = _surviving_carrier(release)
    workers.WORKERS[-2] = workers.Worker(wid=-2, proc=carrier, in_q=object(), busy_task_id="t-survivor")
    try:
        assert workers.kill_workers(force=True, archive_service_logs=False) is True
        census = workers.last_worker_exit_census()
        assert census["unconfirmed"] == ["inline:-2"]
        assert 0 not in census["doomed"] and 0 not in census["dead"] and 0 not in census["unconfirmed"]
        # The census readers' question (``body_adoption.arm``, ``store_switch``): truthy blocks the arm.
        assert bool(census["unconfirmed"]) is True
    finally:
        release.set()
        carrier.join(5)


def test_census_sorts_real_pids_before_inline_slot_markers(census_table, monkeypatch):
    monkeypatch.setattr(workers, "_confirm_dead_slots",
                        lambda doomed: ({4001}, [4002, "inline:-2", 7], {(0, None)}))
    assert workers.kill_workers(force=True, archive_service_logs=False) is True
    census = workers.last_worker_exit_census()
    assert census["unconfirmed"] == [7, 4002, "inline:-2"]
    assert census["dead"] == [4001]
