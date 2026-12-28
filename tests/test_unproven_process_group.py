"""A group number whose leader is gone is nobody's proof (razzant/ouroboros#6007).

An update once ended another program: an old maintenance child had exited, the system gave its number to a new group,
and the update signalled that group. These tests hold the rule that replaced it over substituted process tables: what
is provably ours is ended, earlier maintenance of which only a number is left is named and let be, and whatever is
unknown, is a service's or may still write blocks the update, on the first attempt and on every later one. No process
is started, read or signalled here.
"""

from __future__ import annotations

import builtins
import contextlib
import errno
import gc
import importlib
import io
import itertools
import json
import multiprocessing
import os
import signal
import socket
import sys
import threading
import time
import weakref
from types import SimpleNamespace

import pytest

from ouroboros import (
    held_launches,
    launch_custody,
    maintenance,
    owned_shutdown,
    platform_layer,
    platform_linux_abi,
    platform_process_target,
    process_census,
    process_containment,
    process_identity,
    process_scope,
    startup_historical_audit,
    workspace_executor,
)
from ouroboros import process_custody as custody
from tests._launch_stop_shared import (
    _CARRIER,
    _CHILD,
    _HEX_A,
    _MARK_A,
    _NEW_BIRTH,
    _OLD_BIRTH,
    _OTHER,
    _PID,
    _controlled,
    _launch_row,
)

posix_only = pytest.mark.skipif(os.name == "nt", reason="process groups are POSIX; Windows is tested by its handles below")
KEPT = {"scope": "session", "owner_task": ""}


def _row(pid, *, group=_PID, birth=_NEW_BIRTH, markers=(), parent=1):
    return process_census._Row(pid, parent, group, birth, 123.0, "alive", None if markers is None else set(markers))


def _maintenance(*, marker=_MARK_A, session="previous-generation", **extra):
    return {**_launch_row("", marker=marker, purpose="maintenance", session=session), **KEPT, **extra}


def _world(tmp_path, monkeypatch, *live):
    """``_controlled`` over the ``live`` rows, with the leaderless-group facts a group rule asks for."""
    rows = {row.pid: row for row in live}
    world = _controlled(tmp_path, monkeypatch, rows)
    world.rows, world.liveness, world.untold = rows, None, set()  # ``untold``: alive, and its identity cannot be read
    matches = custody._fingerprint_matches

    def liveness(group):  # ``world.liveness``: an answer of its own, such as an unreadable one
        return world.liveness[0] if world.liveness else any(
            row.pgid == group and row.state != "zombie" for row in rows.values())

    monkeypatch.setattr(held_launches, "process_group_liveness", liveness)
    monkeypatch.setattr(custody, "process_group_has_live_members", lambda group: liveness(group) is not False)
    monkeypatch.setattr(custody, "pid_provably_gone", lambda pid: pid not in rows)
    monkeypatch.setattr(custody, "_service_group_survives_leader",
                        lambda row: row["pid"] not in rows and liveness(row["pid"]) is not False)
    monkeypatch.setattr(custody, "_recorded_identity",
                        lambda row: (True if row["pid"] in rows and row["pid"] not in world.untold else None, {}, []))
    monkeypatch.setattr(custody, "_fingerprint_matches", lambda row, *, require_measured=False: (
        matches(row) and not (require_measured and row["pid"] in world.untold)))
    monkeypatch.setattr(process_census, "birth_text", lambda pid: rows[pid].birth if pid in rows else "")
    monkeypatch.setattr(process_scope, "_KILL_CONFIRM_SEC", 0.0)
    monkeypatch.setattr(custody, "_REAP_CONFIRM_SEC", 0.0)
    return world


def _update(root):
    return custody.quiesce_custodied_services(root, timeout_sec=0)


def _journal(root, kind):
    path = root / "logs" / "supervisor.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [row for row in rows if row["type"] == kind]


# --- the three answers of the update door ---


@posix_only
@pytest.mark.parametrize("proof", ["leader", "marker", "recorded member"])
def test_an_update_ends_the_whole_group_it_can_prove_is_its_own(tmp_path, monkeypatch, proof):
    leader = [_row(_PID, birth=_OLD_BIRTH)] if proof == "leader" else []
    world = _world(tmp_path, monkeypatch, *leader, _row(_CHILD, markers=[_MARK_A] if proof == "marker" else ()),
                   _row(_OTHER))
    known = {"known_members": [{"pid": _CHILD, "birth": _NEW_BIRTH}]} if proof == "recorded member" else {}
    world.spawned(_maintenance(**known))

    assert _update(tmp_path) == (True, [])

    assert world.rows == {} and world.kills == [], "each member by its own measured identity, no group signal"
    assert custody._read_ledger(tmp_path) == [] and _journal(tmp_path, "process_group_unproven") == []


@posix_only
@pytest.mark.parametrize("extra", [{}, {"scope_birth": ""}, {"marker": ""}],
                         ids=["launch row", "launch row without a birth", "older release's row"])
def test_an_update_passes_earlier_maintenance_of_which_only_a_number_is_left(tmp_path, monkeypatch, extra):
    """The owner's case: the leader is gone, a live group answers to its number and nothing shows whose it is. The
    record stays, the group is never signalled, the journal says so, and a second attempt and a restart answer alike."""
    world = _world(tmp_path, monkeypatch, _row(_CHILD), _row(_OTHER))
    world.spawned(_maintenance(**extra))
    stored = custody._read_ledger(tmp_path)

    for attempt in (1, 2):
        assert _update(tmp_path) == (True, [])
        facts = _journal(tmp_path, "process_group_unproven")
        assert len(facts) == attempt
        assert (facts[-1]["pid"], facts[-1]["pgid"], facts[-1]["signalled"]) == (_PID, _PID, False)
    monkeypatch.setattr(custody, "_SESSION_ID", "after-the-restart")
    assert custody.reap_orphaned_processes(tmp_path) == []
    assert _update(tmp_path) == (True, [])

    assert world.signals == world.kills == world.native == [] and set(world.rows) == {_CHILD, _OTHER}
    assert [row["pid"] for row in custody._read_ledger(tmp_path)] == [_PID] == [row["pid"] for row in stored]
    del world.rows[_CHILD], world.rows[_OTHER]
    assert _update(tmp_path) == (True, []) and custody._read_ledger(tmp_path) == [], "an emptied group owes nothing"


@posix_only
def test_a_waived_group_beside_a_member_that_proved_itself_says_both(tmp_path, monkeypatch):
    """The launch's marker shows on a process in a group of its own: that one is ended, and the journal names it beside
    the number nobody could prove."""
    world = _world(tmp_path, monkeypatch, _row(_CHILD), _row(_OTHER, group=_OTHER, markers=[_MARK_A]))
    world.spawned(_maintenance())

    assert _update(tmp_path) == (True, [])

    assert [pid for pid, _birth in world.signals] == [_OTHER] and set(world.rows) == {_CHILD} and world.kills == []
    [fact] = _journal(tmp_path, "process_group_unproven")
    assert (fact["pgid"], fact["signalled"], fact["ended"]) == (_PID, True, [_OTHER])
    assert [row["pid"] for row in custody._read_ledger(tmp_path)] == [_PID]


@posix_only
@pytest.mark.parametrize("why", [
    "service", "older service", "this generation", "task's", "owed member unreadable", "table unreadable",
    "group unreadable", "stop left unmeasured"])
def test_an_update_waits_for_whatever_it_cannot_rule_out_and_every_retry_waits_too(tmp_path, monkeypatch, why):
    world = _world(tmp_path, monkeypatch, _row(_CHILD))
    row = _maintenance()
    if why in ("service", "older service"):
        row = {**_launch_row("", marker=_MARK_A if why == "service" else ""), **KEPT}
    elif why == "this generation":
        row = _maintenance(session=custody._SESSION_ID)
    elif why == "task's":
        row = _maintenance(owner_task="t-a")
    elif why == "owed member unreadable":  # a possible writer: named by an earlier stop, not to be read now
        row = _maintenance(known_members=[{"pid": _OTHER, "birth": _NEW_BIRTH}])
        world.unreadable.add(_OTHER)
    elif why == "stop left unmeasured":
        row = _maintenance(exit_unmeasured=True)
    elif why == "table unreadable":
        world.unknown = True
    else:
        world.liveness = [None]
    world.spawned(row)

    for _attempt in range(2):
        ok, blockers = _update(tmp_path)
        assert not ok and len(blockers) == 1 and blockers[0].startswith(f"custody_service:{_PID} ("), blockers
    assert world.signals == world.kills == world.native == [] and _CHILD in world.rows
    [kept] = custody._read_ledger(tmp_path)
    if why == "owed member unreadable":
        assert [member["pid"] for member in kept["known_members"]] == [_OTHER], "a retry forgets nobody"
    assert _journal(tmp_path, "process_group_unproven") == []


@posix_only
def test_a_table_that_shows_a_living_group_empty_proves_no_end(tmp_path, monkeypatch):
    """Neither a stop nor a reader takes it for one, and it is a failed reading, so earlier maintenance is not waived."""
    world = _world(tmp_path, monkeypatch)
    world.liveness = [True]
    row = _maintenance()
    world.spawned(row)

    ok, blockers = _update(tmp_path)
    assert not ok and process_scope.UNVERIFIED_CENSUS in blockers[0], blockers
    assert list(process_scope.observe_owned_processes([custody._launch_target(row)]).values()) == ["unknown"]
    assert _journal(tmp_path, "process_group_unproven") == [] and len(custody._read_ledger(tmp_path)) == 1
    world.liveness = [False]
    assert list(process_scope.observe_owned_processes([custody._launch_target(row)]).values()) == ["settled"]
    assert _update(tmp_path) == (True, []) and custody._read_ledger(tmp_path) == []


@posix_only
@pytest.mark.parametrize("birth", [_OLD_BIRTH, ""], ids=["leader's birth recorded", "birth unread at the start"])
def test_a_stop_that_lost_the_leader_mid_way_is_not_forgiven_by_a_retry(tmp_path, monkeypatch, birth):
    """The pass met the leader but could not read the table; the leader then exits. The next attempt sees exactly what
    the waived case looks like, so the first one's doubt is on the record, and it blocks until the group is empty. The
    next server's sweep keeps it too: without a birth its own pass judges no group, and a live one is not empty."""
    world = _world(tmp_path, monkeypatch, _row(_PID, birth=_OLD_BIRTH), _row(_CHILD))
    world.unknown = True
    world.spawned(_maintenance(scope_birth=birth))
    assert _update(tmp_path)[0] is False
    world.unknown = False
    del world.rows[_PID]
    monkeypatch.setattr(custody, "_SESSION_ID", "after-the-restart")

    for _attempt in range(2):
        assert custody.reap_orphaned_processes(tmp_path) == []
        ok, blockers = _update(tmp_path)
        assert not ok and blockers[0].startswith(f"custody_service:{_PID} (maintenance): "), blockers
        assert not birth or process_scope.UNVERIFIED_GROUP in blockers[0], blockers
    assert custody._read_ledger(tmp_path)[0]["exit_unmeasured"] is True and _CHILD in world.rows
    world.rows.clear()
    assert _update(tmp_path) == (True, []) and custody._read_ledger(tmp_path) == []


def _met(root, door):
    """One pass over the older row, through each door that can meet its leader. True: that door is done with the row."""
    if door == "update":
        return _update(root)[0]
    if door == "sweep":
        return bool(custody.reap_orphaned_processes(root))
    [record] = owned_shutdown.owned_records(root, strict=True)
    return owned_shutdown._stop_ledgered(root, record, time.monotonic() + 0.3, set())


@posix_only
@pytest.mark.parametrize("door", ["update", "sweep", "server stop"])
@pytest.mark.parametrize("why", ["identity unread", "birth unread"])
def test_whoever_met_an_older_leader_leaves_that_on_its_record_for_every_retry(tmp_path, monkeypatch, door, why):
    """An older row names no marker. A leader nobody could identify is let be and then exits by itself; one identified
    without a birth is signalled with its group and leaves a member behind. Either way the next look finds only a
    number, exactly the waived case, so whoever met the leader has already said so: retry and restart keep blocking."""
    world = _world(tmp_path, monkeypatch, _row(_PID, birth=_OLD_BIRTH), _row(_CHILD))
    world.spawned(_maintenance(marker=""))
    if why == "identity unread":
        world.untold.add(_PID)
    else:
        monkeypatch.setattr(process_census, "birth_text", lambda _pid: "")
    assert _met(tmp_path, door) is False
    signalled = [_PID] if why == "birth unread" else []  # proven by its fingerprint, as before; the group call spared a member
    assert world.kills == signalled and world.signals == world.native == []

    world.rows.pop(_PID, None)
    monkeypatch.setattr(custody, "_SESSION_ID", "after-the-restart")
    for _attempt in range(2):
        ok, blockers = _update(tmp_path)
        assert not ok and blockers == [f"custody_service:{_PID} (maintenance): not proven ours, so not stopped"]
        assert custody.reap_orphaned_processes(tmp_path) == []
    [owing] = custody.without_superseded(custody._read_ledger(tmp_path))
    assert owing["exit_unmeasured"] is True and "scope_marker" not in owing and not owing.get("known_members")
    assert world.kills == signalled and world.signals == world.native == [], "the note is no right to signal"
    assert _CHILD in world.rows and _journal(tmp_path, "process_group_unproven") == []

    world.rows.clear()  # the group ended: nothing is left to ask, and the row does not block for ever
    assert _update(tmp_path) == (True, [])
    assert custody._read_ledger(tmp_path) == [] and owned_shutdown.owned_records(tmp_path, strict=True) == []


@posix_only
@pytest.mark.parametrize("door", ["update", "sweep", "server stop"])
@pytest.mark.parametrize("measured", [True, False])
def test_an_older_leader_nobody_could_record_is_not_signalled(tmp_path, monkeypatch, door, measured):
    """Its end would leave a number and no word of it: an unwritable record costs this attempt, never the memory."""
    world = _world(tmp_path, monkeypatch, _row(_PID, birth=_OLD_BIRTH), _row(_CHILD))
    world.spawned(_maintenance(marker=""))
    if not measured:
        monkeypatch.setattr(process_census, "birth_text", lambda _pid: "")
    with monkeypatch.context() as patch:
        patch.setattr(custody, "append_jsonl", lambda *_a, **_kw: False)
        patch.setattr(owned_shutdown, "record_ledgered_process", lambda *_a, **_kw: False)
        if door == "update":
            ok, blockers = _update(tmp_path)
            assert not ok and "could not be recorded first" in blockers[0], blockers
        else:
            assert _met(tmp_path, door) is False
    assert world.kills == world.signals == world.native == [] and set(world.rows) == {_PID, _CHILD}
    assert [row["pid"] for row in custody._read_ledger(tmp_path)] == [_PID]


@posix_only
@pytest.mark.parametrize("measured", [True, False])
def test_an_older_row_met_with_its_leader_keeps_its_debt_apart_from_the_pids_next_owner(tmp_path, monkeypatch, measured):
    """A row without a marker is keyed by PID. Once a stop met its leader, what it owes hangs on the row's own id: a new
    launch given that PID neither inherits the debt nor clears it."""
    world = _world(tmp_path, monkeypatch, _row(_PID, birth=_OLD_BIRTH), _row(_CHILD))
    world.denied.add(_CHILD)
    world.untold.update(set() if measured else {_PID})
    world.spawned(_maintenance(marker=""))
    assert _update(tmp_path)[0] is False
    [owing] = custody.without_superseded(custody._read_ledger(tmp_path))
    assert owing["instance"] and owing["exit_unmeasured"] is True and "scope_marker" not in owing, "no marker is made up"
    assert [member["pid"] for member in owing.get("known_members") or []] == ([_CHILD] if measured else [])
    assert custody._owned_service_row(owing) is measured, "only a measured birth makes it a launch a stop may end"

    later = {**_launch_row("t-b", marker="", purpose="helper", session="next"), "scope": "task"}
    assert custody.custody_key(later) != custody.custody_key(owing)
    world.spawned(later)
    rows = custody.without_superseded(custody._read_ledger(tmp_path))
    assert {row["purpose"] for row in rows} == {"maintenance", "helper"}


@posix_only
@pytest.mark.parametrize("door", ["update", "sweep", "server stop", "held child"])
def test_a_launch_without_a_birth_confirms_no_group_its_pass_could_not_judge(tmp_path, monkeypatch, door):
    """Its start was never read, so no pass can say whose the living group is; no door may take that for an end."""
    world = _world(tmp_path, monkeypatch, _row(_CHILD))
    row = {**_launch_row("", birth="", session=custody._SESSION_ID if door == "held child" else "previous-generation"), **KEPT}
    world.spawned(row)
    if door == "held child":
        monkeypatch.setattr(platform_layer, "retained_child_group", lambda *_a, **_kw: True)
        held_launches.settle_held_launch(tmp_path, SimpleNamespace(
            pid=_PID, _ouroboros_group_held=True, _ouroboros_custody=row, poll=lambda: 0))
    else:
        assert _met(tmp_path, door) is False
    assert world.signals == world.kills == world.native == [] and set(world.rows) == {_CHILD}
    assert [kept["pid"] for kept in custody._read_ledger(tmp_path)] == [_PID]
    ok, blockers = _update(tmp_path)
    assert not ok and process_scope.UNVERIFIED_GROUP in blockers[0], blockers
    world.rows.clear()
    assert _update(tmp_path) == (True, []) and custody._read_ledger(tmp_path) == []


# --- the maintenance child that ends by itself ---


@posix_only
@pytest.mark.parametrize("left", [False, True])
def test_a_finished_maintenance_child_retires_its_row_before_its_number_is_let_go(tmp_path, monkeypatch, left):
    """An empty group costs no process table. Whatever it left there is ended while the corpse still proves the group."""
    corpse = process_census._Row(_PID, 1, _PID, _OLD_BIRTH, 123.0, "zombie", set())
    world = _world(tmp_path, monkeypatch, *([corpse, _row(_CHILD)] if left else []))
    row, order = _maintenance(session=custody._SESSION_ID), []
    world.spawned(row)
    monkeypatch.setattr(platform_layer, "retained_child_group", lambda proc, **how: order.append(
        (how, [entry["pid"] for entry in custody._read_ledger(tmp_path)])))
    proc = SimpleNamespace(pid=_PID, _ouroboros_group_held=True, _ouroboros_custody=row, poll=lambda: 0)

    held_launches.settle_held_launch(tmp_path, proc)

    assert order == [({"release": True, "measured": True, "wait": 1.0}, [])], "the row first, then the number"
    assert _CHILD not in world.rows and world.kills == []
    assert bool(world.censuses) is left


@posix_only
@pytest.mark.parametrize("held", [True, False])
def test_a_running_child_and_one_nobody_held_are_left_to_their_records(tmp_path, monkeypatch, held):
    world = _world(tmp_path, monkeypatch, _row(_CHILD))
    world.spawned(_maintenance(session=custody._SESSION_ID))
    proc = SimpleNamespace(pid=_PID, _ouroboros_group_held=held, poll=lambda: None if held else 0)
    held_launches.settle_held_launch(tmp_path, proc)
    assert world.signals == world.kills == [] and len(custody._read_ledger(tmp_path)) == 1


@posix_only
@pytest.mark.parametrize("why", ["another pass is on it", "its doubt cannot be written"])
def test_a_child_whose_end_nobody_could_settle_keeps_its_number(tmp_path, monkeypatch, why):
    """Letting go would leave a number and no word of it, so the owner is told to ask again."""
    world, child = _running(tmp_path, monkeypatch)
    world.rows.clear()
    child.returncode = 0
    if why == "another pass is on it":
        with held_launches._PASS:
            assert held_launches.settle_held_launch(tmp_path, child, final=True) is False
        assert custody._read_ledger(tmp_path)[0]["exit_unmeasured"] is True, "what it doubts is said all the same"
    else:
        with monkeypatch.context() as patch:
            patch.setattr(custody, "_publish_owed", lambda _root, row, *_a, **_kw: (row, False))
            assert held_launches.settle_held_launch(tmp_path, child, interrupted=True) is False
    assert child._ouroboros_group_held is True and world.signals == world.kills == []

    assert held_launches.settle_held_launch(tmp_path, child, interrupted=True) is True
    assert child._ouroboros_group_held is False and custody._read_ledger(tmp_path)[0]["exit_unmeasured"] is True


# --- the maintenance child somebody interrupts ---


class _Held:
    """A held maintenance child over the substituted table: it runs while its row is there."""

    def __init__(self, world, row):
        self.world, self.pid, self.returncode, self.killed = world, _PID, None, 0
        self.stdout = io.BytesIO(b"")
        self._ouroboros_group_held, self._ouroboros_scope_marker, self._ouroboros_custody = True, row["scope_marker"], row

    def poll(self):
        if self.returncode is None and _PID not in self.world.rows:
            self.returncode = -9
        return self.returncode

    def wait(self, timeout=None):
        return self.poll()

    def kill(self):  # the direct request: its root alone, and the chain to whatever it started goes with it
        self.killed += 1
        self.world.rows.pop(_PID, None)


def _running(tmp_path, monkeypatch):
    """A running maintenance launch of this server whose command (Git on macOS) leads a session of its own and shows
    no marker: only the parent chain reaches it, and only while the root is there."""
    world = _world(tmp_path, monkeypatch, _row(_PID, birth=_OLD_BIRTH, markers=[_MARK_A]),
                   _row(_OTHER, group=_OTHER, parent=_PID))
    row = _maintenance(session=custody._SESSION_ID)
    world.spawned(row)
    world.trees = []
    monkeypatch.setattr(platform_layer, "request_process_tree_kill", world.trees.append)
    monkeypatch.setattr(platform_layer, "kill_process_tree", world.trees.append)

    def retained(proc, *, release=False, measured=False, **_how):
        if release:
            proc._ouroboros_group_held = None if measured else False
        return True

    monkeypatch.setattr(platform_layer, "retained_child_group", retained)
    return world, _Held(world, row)


@posix_only
def test_a_lane_that_sees_the_doors_word_first_still_ends_its_child_by_the_table(tmp_path, monkeypatch):
    """The door has said the child must not go on and has not read the table yet; the lane's thread gets there first."""
    world, child = _running(tmp_path, monkeypatch)
    lane, phases, readers = maintenance.MaintenanceChild("checkpoint"), [], []
    lane._process, lane._data_root = child, tmp_path
    assert lane._yield_child() == (tmp_path, child) and lane._ending() and child.killed == 0

    startup_historical_audit.finish_maintenance_job(
        lane, child, tmp_path, 0.0, maintenance._report_fields, lambda _root, phase, **_facts: phases.append(phase),
        lane._ending, lambda process, interrupt: readers.append(interrupt) or (b"", process.wait()))

    assert {pid for pid, _birth in world.signals} == {_PID, _OTHER} and world.rows == {}
    assert child.killed == 0 and world.trees == [] and phases == ["started", "yielded"]
    assert readers == [lane._interrupt], "a report past its bound ends the child the same measured way"
    assert not lane.unsettled() and custody._read_ledger(tmp_path) == []


@posix_only
def test_an_unread_table_leaves_the_child_running_and_the_door_declines(tmp_path, monkeypatch):
    world, child = _running(tmp_path, monkeypatch)
    lanes = maintenance.MaintenanceChildren()
    lanes.checkpoint._process, lanes.checkpoint._data_root = child, tmp_path
    world.unknown = True

    assert lanes.settle(0) == ["checkpoint"]
    assert child.killed == 0 and world.trees == world.signals == world.kills == [] and set(world.rows) == {_PID, _OTHER}
    [row] = custody._read_ledger(tmp_path)
    assert row["exit_unmeasured"] is True

    world.unknown = False  # a second later it answers
    assert lanes.settle(0) == [] and world.rows == {} and child.killed == 0 and world.trees == []


@posix_only
@pytest.mark.parametrize("interrupted, code, final", [(True, 0, False), (False, -9, False), (False, -9, True)])
def test_a_child_cut_short_before_a_measurement_keeps_its_row_although_its_group_is_empty(
        tmp_path, monkeypatch, interrupted, code, final):
    """An empty group says nothing of what led a session of its own: the row says the end was not measured, and stays
    for the next sweep. A server stopping for good reads no table for it."""
    world, child = _running(tmp_path, monkeypatch)
    world.rows.clear()
    child.returncode = code

    held_launches.settle_held_launch(tmp_path, child, interrupted=interrupted, final=final)

    [row] = custody._read_ledger(tmp_path)
    assert row["exit_unmeasured"] is True and child._ouroboros_group_held is False
    assert bool(world.censuses) is not final and world.signals == []
    monkeypatch.setattr(custody, "_SESSION_ID", "the-next-server")
    assert custody.reap_orphaned_processes(tmp_path) == [] and custody._read_ledger(tmp_path) == []


@posix_only
def test_a_final_stop_asks_the_child_at_once_and_a_hold_leaves_it_to_the_table(tmp_path, monkeypatch):
    world, child = _running(tmp_path, monkeypatch)
    lane = maintenance.MaintenanceChild("checkpoint")
    seen = []

    def spawn(_root, _repo, _purpose, *, on_spawn, **_kw):
        on_spawn(child)
        seen.append(child.killed)
        return child

    monkeypatch.setattr(maintenance, "spawn_maintenance_job", spawn)
    lane.bind_hold(lambda: True)
    assert lane._spawn(tmp_path, tmp_path) is child and lane._ending() and seen == [0], "its custody comes first"

    lane.stop()  # Stop, quit and Panic alike (``MaintenanceChildren.stop``)
    assert child.killed == 1
    lane._interrupt(child)
    lane._spawn(tmp_path, tmp_path)
    assert child.killed == 3 and seen == [0, 3] and world.censuses == world.signals == []


def test_a_stop_ends_the_lanes_wait_for_its_next_attempt_at_once(tmp_path, monkeypatch):
    """The waits between two attempts grow to half a minute; a server that is stopping has no such time."""
    lane, clock, asks = maintenance.MaintenanceChild("checkpoint"), [0.0], []
    child = SimpleNamespace(pid=_PID, stdout=io.BytesIO(b""), returncode=None)
    child.poll = lambda: child.returncode

    def wait(seconds):
        clock[0] += seconds
        if clock[0] >= 5.0:
            lane._stopped.set()
        return lane._stopped.is_set()

    def interrupt(_process):
        asks.append(clock[0])
        child.returncode = -9 if lane._stopped.is_set() else None

    monkeypatch.setattr(maintenance, "time", SimpleNamespace(
        monotonic=lambda: clock[0], sleep=lambda seconds: clock.__setitem__(0, clock[0] + seconds)))
    monkeypatch.setattr(maintenance, "still_ending", lambda process: process.returncode is None)
    monkeypatch.setattr(maintenance, "settle_held_launch", lambda *_a, **_kw: True)
    lane._process, lane._data_root, lane._interrupt, lane._stopped.wait = child, tmp_path, interrupt, wait
    lane._release()
    assert asks == [0.0, 0.5, 1.5, 3.5, 5.0] and clock[0] == 5.0, "not at 7.5, when the next attempt was due"
    assert lane._process is None


# --- before the workers go ---


@posix_only
@pytest.mark.parametrize("markers", [(), None], ids=["no marker", "environment unreadable"])
def test_a_services_group_is_named_while_its_worker_still_proves_it(tmp_path, monkeypatch, markers):
    """The exited leader is a corpse only its worker holds. Named before that worker ends, the member proves the group
    after it, and the update ends it instead of being blocked by a number."""
    corpse = process_census._Row(_PID, 1, _PID, _OLD_BIRTH, 123.0, "zombie", set())
    world = _world(tmp_path, monkeypatch, corpse, _row(_CHILD, markers=markers))
    assert held_launches.remember_launch_members(tmp_path) == ("", ""), "no ledger yet: nothing to name, and no failure"
    world.spawned({**_launch_row("", purpose="service:web"), **KEPT})

    world.unknown = True
    assert "process table" in held_launches.remember_launch_members(tmp_path)[0], "what stays unnamed is told"
    world.unknown = False
    assert held_launches.remember_launch_members(tmp_path) == ("", "") and world.signals == []
    del world.rows[_PID]  # its worker ended: the corpse is reaped, the group lives on

    assert _update(tmp_path) == (True, [])
    assert [pid for pid, _birth in world.signals] == [_CHILD] and custody._read_ledger(tmp_path) == []


@posix_only
@pytest.mark.parametrize("written", [True, False])
def test_what_a_service_started_apart_is_named_before_its_worker_ends(tmp_path, monkeypatch, written):
    """It leads a session of its own and shows no marker: only the parent chain through the leader tells whose it is."""
    world = _world(tmp_path, monkeypatch, _row(_PID, birth=_OLD_BIRTH), _row(_OTHER, group=_OTHER, parent=_PID))
    world.spawned({**_launch_row("", purpose="service:web"), **KEPT})
    with monkeypatch.context() as patch:
        if not written:
            patch.setattr(custody, "append_jsonl", lambda *_a, **_kw: False)
            patch.setattr(owned_shutdown, "record_ledgered_process", lambda *_a, **_kw: False)
        failed, unproven = held_launches.remember_launch_members(tmp_path)
    assert (str(_OTHER) in failed) is not written and unproven == "" and world.signals == []
    if written:
        del world.rows[_PID]  # the worker and its service ended; the chain is broken
        world.rows[_OTHER].ppid = 1  # the same process, reparented: its kernel birth stays
        assert _update(tmp_path) == (True, []) and [pid for pid, _birth in world.signals] == [_OTHER]


@posix_only
@pytest.mark.parametrize("share, asked", [(None, {}), (1.5, {"timeout": 1.5}), (8.0, {"timeout": 5.0})])
def test_the_table_before_an_update_is_awaited_as_long_as_the_stop_itself_would(tmp_path, monkeypatch, share, asked):
    """Its answer may refuse the update, so it gives up no sooner; only a running shutdown's grace shortens it."""
    world = _world(tmp_path, monkeypatch, _row(_PID, birth=_OLD_BIRTH))
    world.spawned({**_launch_row("", purpose="service:web"), **KEPT})
    bounds = []
    monkeypatch.setattr(process_scope, "_grace_share", lambda: share)
    monkeypatch.setattr(process_scope, "census", lambda *_a, **how: bounds.append(
        {name: value for name, value in how.items() if name == "timeout"}) or dict(world.rows))
    assert held_launches.remember_launch_members(tmp_path) == ("", "") and bounds == [asked]


@posix_only
@pytest.mark.parametrize("runs", ["nobody", "leader", "marked child"])
@pytest.mark.parametrize("ledger", ["folder gone", "torn", "unreadable"])
def test_a_helpers_broken_folder_holds_up_an_update_only_while_something_of_it_runs(tmp_path, monkeypatch, ledger, runs):
    """Its launch is known from the installation's own copy. A folder that is gone or a torn line says nothing more
    and hides nothing; a ledger that cannot be read may hide who else is its, but not once all of it has ended."""
    live = {"nobody": [], "leader": [_row(_PID, birth=_OLD_BIRTH)], "marked child": [_row(_CHILD, markers=[_MARK_A])]}
    world = _world(tmp_path, monkeypatch, *live[runs])
    helper = tmp_path / "task_drives" / "helper"
    path, row = custody.ledger_path(helper), {**_launch_row("", purpose="service:web"), **KEPT}
    path.parent.mkdir(parents=True)
    assert owned_shutdown.record_ledgered_process(helper, row)
    if ledger == "folder gone":
        path.parent.rmdir()
        helper.rmdir()
    elif ledger == "torn":
        path.write_text("{torn\n", encoding="utf-8")
    else:
        path.mkdir()

    failed, unproven = held_launches.remember_launch_members(tmp_path)

    refused = ledger == "unreadable" and runs != "nobody"
    assert failed == (f"the own record of service:web pid={_PID} cannot be read" if refused else "")
    assert unproven == "" and world.signals == []


@pytest.mark.parametrize("goes_on", [False, True])
def test_an_update_ends_no_worker_while_its_services_cannot_be_named(monkeypatch, goes_on):
    windows, pool = _windows_worker(monkeypatch, {880060: (1, 10.0)})
    monkeypatch.setattr(pool, "remember_launch_groups", lambda *_a, **_kw: "the process table cannot be read")
    left = pool.kill_workers_for_update(result_reason="update", goes_on=goes_on)
    assert left == ([] if goes_on else ["services: the process table cannot be read"])
    assert windows.ended == ([880060] if goes_on else [])


@pytest.mark.parametrize("startup, panic, doomed, asked", [
    (False, False, [1], 1), (True, False, [1], 0), (False, True, [1], 0), (False, False, [], 0)])
def test_the_table_is_read_for_a_stop_only_never_at_start_or_under_panic(monkeypatch, startup, panic, doomed, asked):
    from supervisor import worker_pool_lifecycle

    calls = []
    monkeypatch.setattr("ouroboros.server_control.panic_termination_requested", lambda: panic)
    monkeypatch.setattr(held_launches, "remember_launch_members", lambda root: calls.append(root) or ("", ""))
    assert worker_pool_lifecycle.remember_launch_groups(doomed, startup=startup) == ""
    assert len(calls) == asked


@pytest.mark.parametrize("fails", [False, True])
def test_groups_nobody_could_name_are_journaled_and_the_stop_goes_on(monkeypatch, fails):
    from supervisor import worker_pool_lifecycle

    def remember(_root):
        if fails:
            raise OSError("unreadable")
        return "the process table cannot be read", "service:web pid=7"

    rows = []
    monkeypatch.setattr("ouroboros.server_control.panic_termination_requested", lambda: False)
    monkeypatch.setattr(held_launches, "remember_launch_members", remember)
    monkeypatch.setattr(worker_pool_lifecycle, "_supervisor_row", rows.append)
    failed = "OSError" if fails else "the process table cannot be read"
    assert worker_pool_lifecycle.remember_launch_groups([1]) == failed
    assert rows == [{"type": "service_groups_unnamed",
                     "reason": failed + ("" if fails else "; nothing proves the group of service:web pid=7")}]


def test_a_timed_out_workers_groups_are_named_before_its_end(monkeypatch):
    """The cancel path holds the same order in ``tests/test_ended_work_helpers.py``."""
    from supervisor import task_reaper, worker_pool_lifecycle

    order = []
    monkeypatch.setattr(worker_pool_lifecycle, "remember_launch_groups", lambda doomed, **_kw: order.append(("name", doomed)))
    monkeypatch.setattr(worker_pool_lifecycle, "kill_worker_tree", lambda pid, **_kw: order.append(("end", pid)))
    proc = SimpleNamespace(pid=880060, join=lambda timeout=None: None, is_alive=lambda: ("end", 880060) not in order)
    assert task_reaper._kill_and_confirm_worker_dead(proc, 1, "t-a") is True
    assert order == [("name", [proc]), ("end", 880060)]


@posix_only
@pytest.mark.parametrize("group, tree, asked", [(False, False, False), (False, True, True), (True, False, True)])
def test_a_refused_signal_is_not_reported_as_sent(monkeypatch, group, tree, asked):
    monkeypatch.setattr(custody, "_fingerprint_matches", lambda _row, **_kw: True)
    monkeypatch.setattr(custody, "process_start_time", lambda _pid: _OLD_BIRTH)
    monkeypatch.setattr(custody, "kill_process_group_id", lambda *_a, **_kw: group)
    births = []
    monkeypatch.setattr(platform_layer, "kill_pid_tree", lambda *_a, birth, **_kw: births.append(birth) or tree)
    assert custody.signal_recorded({"pid": _PID, "pgid": _PID}) is asked
    assert births == ([] if group else [_OLD_BIRTH]), "the tree's own kill is asked for that very process"


@pytest.mark.parametrize("why, sent, answer", [
    ("whole", ["group", _CHILD, _PID], True), ("spared in the group", [_CHILD, _PID], True),
    ("child's number passed on", ["group", _PID], True), ("root's number passed on", [], False), ("birth unread", [], False)])
def test_a_measured_tree_kill_asks_only_who_still_bears_the_birth_it_read(monkeypatch, why, sent, answer):
    births, walks, asked = {_PID: _OLD_BIRTH, _CHILD: _NEW_BIRTH}, [], []

    def walk(_pid, _exclude, unread):
        walks.append(unread)
        if len(walks) == 2:  # what changed hands between the two looks
            births.update({"child's number passed on": {_CHILD: "another"}, "root's number passed on": {_PID: "another"}}.get(why, {}))
        return [_CHILD, _PID], {_OTHER} if why == "spared in the group" else set()

    monkeypatch.setattr(platform_layer, "_tree_kill_targets", walk)
    monkeypatch.setattr(platform_layer, "process_start_time", births.get)
    monkeypatch.setattr(platform_layer, "process_group_id", lambda _pid, **_kw: _PID)
    monkeypatch.setattr(platform_layer, "current_process_group_id", lambda: 1)
    monkeypatch.setattr(platform_layer, "kill_process_group_id", lambda _group, **_kw: asked.append("group") or True)
    monkeypatch.setattr(platform_layer, "force_kill_pid", lambda pid: asked.append(pid) or True)
    monkeypatch.setattr(platform_process_target, "seen_ended", lambda *_a: pytest.fail("this caller awaits nobody's end"))
    birth = "" if why == "birth unread" else _OLD_BIRTH
    assert platform_process_target.kill_measured_tree(_PID, birth, group=True) is answer and asked == sent
    assert walks == [None] * (1 if why == "birth unread" else 2)


@posix_only
def test_a_recorded_stop_does_not_wait_for_whoever_got_its_childs_number(tmp_path, monkeypatch):
    births, ended = {_PID: _OLD_BIRTH, _CHILD: _NEW_BIRTH}, []

    def kill(pid, *, birth, **_kw):
        ended.append((pid, birth))
        births[_CHILD] = "another"

    for module in (custody, platform_layer):
        monkeypatch.setattr(module, "process_start_time", births.get)
    monkeypatch.setattr(custody, "_fingerprint_matches", lambda _row, **_kw: not ended)
    monkeypatch.setattr(custody, "pid_is_zombie", lambda _pid: False)
    monkeypatch.setattr(platform_layer, "collect_descendant_pids", lambda _pid: [_CHILD])
    monkeypatch.setattr(platform_layer, "kill_pid_tree", kill)
    custody.append_jsonl(custody.ledger_path(tmp_path), {"pid": _PID, "pgid": 0, "purpose": "daemon", "scope": "daemon"})
    assert custody.stop_ledgered_processes(tmp_path, {"daemon"}, timeout_sec=0) == [_PID]
    assert ended == [(_PID, _OLD_BIRTH)]


@posix_only
@pytest.mark.parametrize("target", ["a", "b"])
def test_a_member_proves_the_group_of_its_own_launch_only(tmp_path, monkeypatch, target):
    """One pass ends several launches; what it judged as one launch's own says nothing of another's group."""
    child = _row(_CHILD)
    _world(tmp_path, monkeypatch, child)
    view = process_scope.scope_members({_CHILD: child}, witnesses={(_CHILD, child.birth, target)}, groups=[
        {"pgid": _PID, "leader_birth": _OLD_BIRTH, "target": "a"}])
    assert set(view["members"]) == ({_CHILD} if target == "a" else set())
    assert [item["reason"] for item in view["captured_unverified"]] == ([] if target == "a" else [process_scope.UNVERIFIED_GROUP])


@posix_only
def test_a_finished_service_does_not_hold_its_task_although_its_corpse_is_kept(tmp_path, monkeypatch):
    from ouroboros import tool_custody

    folder = tmp_path / "state" / workspace_executor._PROCESS_STATE_DIR
    folder.mkdir(parents=True)
    (folder / "one.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(workspace_executor, "_load_process_record", lambda _path: {
        "id": "one", "task_id": "t-a", "host_pid": _PID, "executor_type": "local", "record_type": "service"})
    monkeypatch.setattr(workspace_executor, "_valid_process_record", lambda *_a, **_kw: True)
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda _pid: False)
    for corpse in (True, False):
        monkeypatch.setattr(process_containment, "pid_is_zombie", lambda _pid, corpse=corpse: corpse)
        assert bool(tool_custody.task_process_blockers(tmp_path, {"t-a"})) is not corpse


# --- Panic ---


@posix_only
def test_panic_still_ends_a_kept_member_whose_leader_is_gone(tmp_path, monkeypatch):
    """The recorded member proves its launch without a leader; a kept launch with neither is no target of Panic."""
    from ouroboros.tools import services

    world = _world(tmp_path, monkeypatch, _row(_CHILD))
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda _pid: None)
    world.spawned({**_launch_row("producer", purpose="service:web"), "scope": "session",
                   "kernel_birth": "darwin-start:1790000001.000001", "known_members": [{"pid": _CHILD, "birth": _NEW_BIRTH}]})
    for module in (services, workspace_executor):
        monkeypatch.setattr(module, "_SERVICES", {})
    monkeypatch.setattr(launch_custody, "_PANIC_RECORD_STOP_SEC", 30.0)  # a join returns once its pass is done

    outcome = launch_custody.panic_stop_kept(tmp_path)

    assert outcome["requested"] == [f"launch-{_HEX_A}"] and outcome["unconfirmed"] == [], outcome
    assert [pid for pid, _birth in world.signals] == [_CHILD] and world.kills == [] and world.rows == {}


# --- Linux without ps, Windows by handle ---


def test_linux_finds_the_children_without_ps(monkeypatch):
    table = {10: 1, 11: 10, 12: 11}

    def stat(pid):
        if pid == 13:
            raise ProcessLookupError(errno.ESRCH, "ended during the walk")
        return pid, [b"S", str(table[pid]).encode()]

    def no_ps(*_a, **_kw):
        raise FileNotFoundError("no ps in this image")

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(platform_layer, "IS_LINUX", True)
    monkeypatch.setattr(platform_layer.subprocess, "run", no_ps)
    monkeypatch.setattr(platform_process_target, "linux_process_stat", stat)
    monkeypatch.setattr(platform_process_target, "os", SimpleNamespace(listdir=lambda _path: ["10", "11", "12", "13", "self"]))
    assert platform_layer._process_children() == {1: [10], 10: [11], 11: [12]}
    assert platform_layer._tree_kill_targets(10, None)[0] == [12, 11, 10]

    def denied(_pid):
        raise PermissionError(errno.EACCES, "hidden")

    monkeypatch.setattr(platform_process_target, "linux_process_stat", denied)
    assert platform_process_target.linux_process_children() is None, "a hidden process makes the answer unknown"


def _born(start):
    """The birth text of a Windows process that started ``start`` seconds after 1970."""
    return "" if start is None else f"win-filetime:{round(start * 10_000_000) + 116_444_736_000_000_000}"


class _Windows:
    """Substituted Windows. ``table``: pid -> (parent, start) of what runs, shown as psutil shows it: every parent in one
    snapshot, each start asked on its own. While a handle on a process is open, the tree's (``handles``) or its
    starter's (``own``), its number stays its own, exited or not, and its birth readable unless ``blind``. Closing the
    starter's handle, or one twice, a stop that goes by a number and a question to a clock all fail the test."""

    def __init__(self, monkeypatch, table):
        self.table, self.ended, self.refused, self.handles, self.clock = dict(table), [], {}, {}, 0.0
        self.starters, self.blind, self.boot = {}, set(), 7
        self.unread, self.snapshots, self.starts = False, 0, []  # ``unread``: an empty snapshot, or what reading one raises
        self.before_read, self.before_start, self.before_open, self.before_end = [], [], [], []  # what happens just then
        self.witness, self.witnessed = None, []  # what it answers as each end is asked
        monkeypatch.setitem(sys.modules, "_winapi", SimpleNamespace(
            OpenProcess=self._open, TerminateProcess=self._end, WaitForSingleObject=self._wait,
            CloseHandle=lambda handle: self.handles.pop(handle)))
        monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
            _ppid_map=self._parents, Process=lambda pid: SimpleNamespace(create_time=lambda: self._start(pid)),
            boot_time=lambda: pytest.fail("a clock was asked")))
        monkeypatch.setattr(platform_layer, "_windows_handle_birth", lambda handle: self._shown(*self._named(handle)), raising=False)
        monkeypatch.setattr(platform_layer, "process_start_time", self.birth)
        monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda pid: pid not in self.table)
        monkeypatch.setattr(platform_process_target, "monotonic", lambda: self.clock)
        monkeypatch.setattr(platform_process_target, "sleep", lambda seconds: setattr(self, "clock", self.clock + seconds))
        for name in ("kill_process_tree", "kill_pid_tree", "request_process_tree_kill", "force_kill_pid", "_hidden_run"):
            monkeypatch.setattr(platform_layer, name, lambda *_a, _name=name, **_kw: pytest.fail(f"{_name} goes by a number"))

    def holder(self, pid):
        """The start of whoever the number names now: a running process, or an exited one a handle still holds."""
        if pid in self.table:
            return self.table[pid][1]
        return next((start for held, start in [*self.starters.values(), *self.handles.values()] if held == pid), None)

    def own(self, pid, start=10.0):
        """The handle whoever started ``pid`` has had since then."""
        self.starters[-pid] = (pid, start)
        return -pid

    def _named(self, handle):
        return self.starters[handle] if handle in self.starters else self.handles[handle]

    def _shown(self, pid, start):
        return "" if pid in self.blind else _born(start)

    def birth(self, pid):
        return self._shown(pid, self.holder(pid))

    def give(self, pid, start):
        """The system hands ``pid`` to another program's process, unless a handle still keeps it."""
        if self.holder(pid) is not None:
            return False
        self.table[pid] = (1, start)
        return True

    def _parents(self):
        self.snapshots += 1
        if self.before_read:
            self.before_read.pop(0)()
        if isinstance(self.unread, Exception):
            raise self.unread
        return {} if self.unread else {os.getpid(): 1, **{pid: parent for pid, (parent, _start) in self.table.items()}}

    def _start(self, pid):
        self.starts.append(pid)
        if self.before_start:
            self.before_start.pop(0)()
        if (start := self.table[pid][1]) is None:
            raise PermissionError(errno.EACCES, "hidden")
        return start

    def _open(self, _access, _inherit, pid):
        if self.before_open:
            self.before_open.pop(0)()
        code = self.refused.get(pid, 87 if self.holder(pid) is None else 0)
        if code:
            error = OSError(code, "refused")
            error.winerror = code
            raise error
        handle = max(self.handles, default=0) + 1
        self.handles[handle] = (pid, self.holder(pid))
        return handle

    def _wait(self, handle, _milliseconds):
        pid, start = self._named(handle)
        return 0x102 if self.table.get(pid, (0, None))[1] == start else 0

    def _end(self, handle, _code):
        if not self._wait(handle, 0):
            raise PermissionError(errno.EACCES, "an exited process refuses its end")
        if self.witness:
            self.witnessed.append(self.witness())
        if self.before_end:
            self.before_end.pop(0)()
        pid = self._named(handle)[0]
        self.ended.append(pid)
        del self.table[pid]


def test_windows_ends_the_process_it_measured_on_the_same_handle(monkeypatch):
    windows = _Windows(monkeypatch, {880050: (1, 5.0), 880051: (1, 6.0), 880052: (1, 7.0)})
    end = platform_process_target.windows_end_process
    assert end(880050, _born(4)) == platform_layer.SIGNAL_ABSENT, "another process bears the number now"
    assert end(880050, "") == platform_layer.SIGNAL_FAILED, "no recorded birth, no proof"
    windows.refused = {880051: 5, 880052: 31}
    assert end(880051, _born(6)) == platform_layer.SIGNAL_DENIED
    assert end(880052, _born(7)) == platform_layer.SIGNAL_FAILED, "an unexplained refusal is no exit"
    assert end(880099, _born(1)) == platform_layer.SIGNAL_ABSENT and windows.ended == []
    assert end(880050, _born(5)) == platform_layer.SIGNAL_SENT and windows.ended == [880050] and not windows.handles


def test_a_windows_tree_leaves_the_child_of_a_numbers_earlier_owner_alone(monkeypatch):
    windows = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0), 880062: (880061, 12.0), 880063: (880060, 3.0)})
    assert platform_process_target.windows_process_children()[880060] == [880061]
    assert platform_process_target.windows_end_tree(880060, _born(10)) is True
    assert set(windows.ended) == {880060, 880061, 880062} and windows.ended[-1] == 880060 and set(windows.table) == {880063}
    assert not windows.handles and not platform_process_target.windows_tree_owed(880060)


@pytest.mark.parametrize("why", ["another birth", "no birth", "branch refused", "start unreadable", "table empty",
                                 "table refused"])
def test_a_windows_tree_that_is_not_proven_whole_keeps_its_root(monkeypatch, why):
    windows = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, None if why == "start unreadable" else 11.0)})
    windows.refused = {880061: 5} if why == "branch refused" else {}
    windows.unread = {"table empty": True, "table refused": OSError("refused")}.get(why, False)
    birth = {"another birth": _born(9), "no birth": ""}.get(why, _born(10))
    assert platform_process_target.windows_end_tree(880060, birth) is False
    assert windows.ended == [] and 880060 in windows.table
    assert platform_process_target.windows_tree_owed(880060) is (birth == _born(10)), "a stranger's tree is not owed"


def test_a_windows_branch_nobody_could_hold_is_remembered_between_looks(monkeypatch):
    """880061 could not be opened and then exited: only the number it leaves says whose 880062, and after it 880063, is.
    Neither look proves them, so none is signalled and the root stays, until a table shows none of them."""
    windows = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0), 880062: (880061, 12.0)})
    windows.refused = {880061: 5}
    assert platform_process_target.windows_end_tree(880060, _born(10)) is False
    del windows.table[880061]
    windows.refused = {}
    assert platform_process_target.windows_end_owed() == [880060]
    del windows.table[880062]
    windows.table[880063] = (880062, 13.0)
    assert platform_process_target.windows_end_owed() == [880060]
    assert windows.ended == [] and set(windows.table) == {880060, 880063}
    del windows.table[880063]
    assert platform_process_target.windows_end_owed() == [] and windows.ended == [880060]


def test_a_windows_process_older_than_its_parents_number_by_the_exact_clock_is_not_its_child(monkeypatch):
    """The table rounds both starts together; the two handles tell them apart."""
    windows = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 9.999995)})
    assert platform_process_target.windows_end_tree(880060, _born(10)) is True
    assert windows.ended == [880060] and set(windows.table) == {880061}


def test_panics_step_still_looks_through_the_handle_of_a_child_its_request_ended(monkeypatch):
    windows = _Windows(monkeypatch, {880061: (880060, 11.0)})
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    child = _windows_child(windows)
    assert child.poll() == 1 and platform_process_target.end_held_now(child) is False
    assert windows.ended == [880061], "asked at once; its end is for the next look"
    assert platform_process_target.end_held_now(child) is True


def test_a_windows_root_that_exits_before_the_table_is_read_keeps_its_number_until_its_tree_ended(monkeypatch):
    """Without the open handle its number could name another program, whose children the table would then show as ours."""
    windows, given = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)}), []
    windows.before_read = [lambda: (windows.table.pop(880060), given.append(windows.give(880060, 20.0)))]
    assert platform_process_target.windows_end_tree(880060, _born(10)) is True
    assert windows.ended == [880061] and given == [False]
    assert windows.give(880060, 20.0), "the number is free only now"


@pytest.mark.parametrize("orphan", [False, True])
def test_a_windows_child_whose_number_passes_on_before_it_could_be_held_is_not_ended(monkeypatch, orphan):
    """Whoever bears that number now is a stranger. What the child itself started cannot be told from the stranger's
    unless it is older than the stranger: then it is ours, unproven, and keeps the root running."""
    table = {880060: (1, 10.0), 880061: (880060, 11.0), 880062: (880061, 12.0)}
    if not orphan:
        del table[880062]
    windows = _Windows(monkeypatch, table)
    windows.before_open = [lambda: None, lambda: (windows.table.pop(880061), windows.give(880061, 20.0))]
    assert platform_process_target.windows_end_tree(880060, _born(10)) is not orphan
    assert windows.ended == ([] if orphan else [880060]) and windows.table[880061] == (1, 20.0)


@pytest.mark.parametrize("force", [False, True])
def test_a_windows_child_that_refused_its_end_is_still_owed_after_its_root_exited(monkeypatch, force):
    windows = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
    windows.refused = {880061: 5}
    with platform_process_target.capture_tree_signals({880060}) as signals:
        assert platform_process_target.windows_end_tree(880060, _born(10), force=force) is False
    assert signals[880060] == ({880060: _born(10)} if force else {})
    assert windows.ended == ([880060] if force else []), "asked at once, or kept while its branch is in doubt"
    windows.table.pop(880060, None)
    assert platform_process_target.windows_tree_owed(880060)
    assert platform_process_target.windows_end_owed() == [880060] and 880061 in windows.table
    windows.refused = {}
    with platform_process_target.capture_tree_signals({880060}) as retry:
        assert platform_process_target.windows_end_owed() == [] and windows.table == {} and not windows.handles
    assert retry[880060] == {880061: _born(11)}
    assert not platform_process_target.windows_tree_owed(880060)


def test_a_job_that_ends_on_the_second_attempt_leaves_no_tree_owed(monkeypatch):
    windows = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
    windows.refused, answers = {880061: 5}, ["the Job refused", ""]
    monkeypatch.setattr(platform_layer, "terminate_job",
                        lambda _job, _code: answers.pop(0) if len(answers) > 1 else windows.table.clear() or answers.pop(0))
    proc = _windows_child(windows, _ouroboros_job="job")
    assert platform_process_target.windows_end_held(proc, force=False) is False
    assert platform_process_target.windows_tree_owed(880060) and windows.ended == []
    assert platform_process_target.windows_end_held(proc, force=False) is True
    assert not platform_process_target.windows_tree_owed(880060) and not windows.handles


def _windows_custody(monkeypatch, windows):
    """Custody over that table. Of the platform's own flag only the scope module's copy turns: file locks stay this host's."""
    for name, answer in {
            "IS_WINDOWS": True, "_REAP_CONFIRM_SEC": 0.0, "windows_boot_id": lambda: windows.boot,
            "pid_is_zombie": lambda _pid: False, "pid_is_alive": lambda pid: pid in windows.table,
            "pid_provably_gone": lambda pid: pid not in windows.table, "process_start_time": windows.birth,
            "process_group_has_live_members": lambda _group: False,
            "kill_process_group_id": lambda *_a, **_kw: pytest.fail("a group was asked"),
            "kill_process_tree": lambda *_a, **_kw: pytest.fail("a bare number was asked")}.items():
        monkeypatch.setattr(custody, name, answer)
    monkeypatch.setattr(process_containment, "pid_is_zombie", lambda _pid: False)
    monkeypatch.setattr(process_identity, "observe_process", lambda pid: (windows.birth(pid) or None, pid in windows.table))
    monkeypatch.setattr(workspace_executor, "process_group_id", lambda _pid, **_kw: 0)
    monkeypatch.setattr(process_scope, "_pl", SimpleNamespace(IS_WINDOWS=True, IS_LINUX=False))


def _windows_launch(tmp_path, monkeypatch, table, *, drive=None, **more):
    """A recorded service of an earlier server, PID 880060, in both stores; ``more`` is laid over its row."""
    windows = _Windows(monkeypatch, table)
    _windows_custody(monkeypatch, windows)
    row = {**_launch_row("", marker="", pid=880060), **KEPT, "pgid": 0, "fingerprint": {"start_time_boot": _born(10)}, **more}
    row = held_launches._as_launch(row) if "exit_unmeasured" in more else row
    root = drive or tmp_path
    assert custody.append_jsonl(custody.ledger_path(root), row) and owned_shutdown.record_ledgered_process(root, row)
    return windows, row


def _noted(root):
    """What custody says of each launch whose tree nobody has seen end whole."""
    return [row["exit_unmeasured"] for row in custody.trees_left(launch_custody.read_custody(root)).values()]


def _nothing_recorded(root):
    return custody._read_ledger(root) == [] == owned_shutdown.owned_records(root, strict=True)


def _another_process(monkeypatch, windows):
    """The process that made the stop is gone, and its handles with it: only what it wrote is left."""
    platform_process_target._OWED_TREES.clear()
    windows.starters.clear()
    windows.handles.clear()
    monkeypatch.setattr(custody, "_THIS_PROCESS", "another process")


def _asked_service(tmp_path, monkeypatch):
    """A worker's recorded service whose forced stop ended the root and was refused by what that had started."""
    windows, row = _windows_launch(tmp_path, monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
    windows.refused = {880061: 5}
    child = _windows_child(windows, _ouroboros_custody=row)
    assert platform_process_target.windows_end_held(child, force=True, wait=0.0) is False and windows.ended == [880060]
    return windows, child


@pytest.mark.parametrize("lock_busy", [False, True])
def test_a_windows_tree_its_worker_could_not_end_blocks_the_update_after_that_worker_is_gone(
        tmp_path, monkeypatch, lock_busy):
    """The handles go with the worker, the word does not, also where only a waiting ownership copy holds it. Nobody is
    signalled by it, and a restart of the computer closes it."""
    windows, child = _asked_service(tmp_path, monkeypatch)
    with monkeypatch.context() as patch:
        if lock_busy:
            patch.setattr(platform_layer, "acquire_exclusive_file_lock", lambda *_a, **_kw: None)
        held_launches.note_asked_trees([(tmp_path, child)])
    assert bool(custody._read_ledger(tmp_path)[0].get("exit_unmeasured")) is not lock_busy
    _another_process(monkeypatch, windows)
    windows.refused = {}

    for _attempt in range(2):
        ok, blockers = _update(tmp_path)
        assert not ok and "restart the computer" in blockers[0], blockers
        assert custody.reap_orphaned_processes(tmp_path) == [] and len(launch_custody.read_custody(tmp_path).rows) == 1
    assert windows.ended == [880060] and 880061 in windows.table

    windows.table.clear()
    windows.boot = 8
    assert _update(tmp_path) == (True, []) and _nothing_recorded(tmp_path)


@pytest.mark.parametrize("by", ["the child's stop", "the owed trees"])
def test_a_noted_windows_tree_the_same_process_sees_end_owes_nothing(tmp_path, monkeypatch, by):
    windows, child = _asked_service(tmp_path, monkeypatch)
    held_launches.note_asked_trees([(tmp_path, child)])
    assert _noted(tmp_path) == [{"boot": 7, "by": custody._THIS_PROCESS}]
    windows.refused = {}
    if by == "the child's stop":
        assert held_launches.end_windows_child(tmp_path, child, force=True) is True and _nothing_recorded(tmp_path)
    else:
        assert platform_process_target.windows_end_owed() == []
    assert _update(tmp_path) == (True, []) and windows.table == {} and custody._read_ledger(tmp_path) == []


def test_a_windows_tree_that_ended_within_panics_short_look_leaves_no_word(tmp_path, monkeypatch):
    windows, child = _asked_service(tmp_path, monkeypatch)
    windows.refused = {}
    held_launches.note_asked_trees([(tmp_path, child)])
    assert windows.table == {} and "exit_unmeasured" not in custody._read_ledger(tmp_path)[0]


def test_panics_step_asks_every_service_before_it_looks_at_any_end(tmp_path, monkeypatch):
    from ouroboros.tools import services

    order = []
    monkeypatch.setattr(services, "_SERVICES", {name: SimpleNamespace(
        service_id=name, keep_alive=False, drive_root=tmp_path, proc=name) for name in ("a", "b")})
    monkeypatch.setattr(services, "_request_stop", lambda record: order.append(record.service_id))
    monkeypatch.setattr(services, "_status_payload", lambda record: {})
    monkeypatch.setattr(services, "executor_kill_all_services", lambda *_a, **_kw: order.append("executor") or [])
    monkeypatch.setattr(held_launches, "note_asked_trees", lambda held: order.append([proc for _root, proc in held]))
    services.kill_all_services(tmp_path, wait=False)
    assert order == ["a", "b", "executor", ["a", "b"]]


@pytest.mark.parametrize("fails", [False, True])
def test_the_executors_panic_step_looks_after_the_last_request_also_of_a_saved_record(tmp_path, monkeypatch, fails):
    from ouroboros import workspace_executor as executor

    def saved(_root, *, wait):
        order.append(("saved records", wait))
        if fails:
            raise OSError("synthetic")
        return [{"service_id": "saved"}]

    order = []
    held = [SimpleNamespace(service_id=name, drive_root=tmp_path, local_proc=name) for name in ("a", "b")]
    monkeypatch.setattr(executor, "_services_snapshot", lambda: held)
    monkeypatch.setattr(executor, "_stop_service_record", lambda record, *, wait: order.append(record.service_id) or {
        "service_id": record.service_id})
    monkeypatch.setattr(executor, "_kill_durable_service_records", saved)
    monkeypatch.setattr(held_launches, "note_asked_trees", lambda asked: order.append([proc for _root, proc in asked]))
    if fails:
        with pytest.raises(OSError, match="synthetic"):
            executor.kill_all_services(tmp_path, wait=False, durable=True)
    else:
        stopped = executor.kill_all_services(tmp_path, wait=False, durable=True)
        assert [item["service_id"] for item in stopped] == ["a", "b", "saved"]
    assert order == ["a", "b", ("saved records", False), ["a", "b"]]


def test_a_recorded_windows_row_stays_alive_until_what_its_exited_process_started_ended(tmp_path, monkeypatch):
    """Every door reads a row through these: an exit of the process it names is no end while its tree is owed."""
    windows = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
    row = {"pid": 880060, "purpose": "daemon", "scope": "daemon", "fingerprint": {"start_time_boot": _born(10)}}
    _windows_custody(monkeypatch, windows)
    custody.append_jsonl(custody.ledger_path(tmp_path), row)
    windows.refused = {880061: 5}
    assert custody.signal_recorded(row, at_once=True) is False and windows.ended == [880060]
    assert custody.recorded_alive(row) and not owned_shutdown._exit_proven(880060)
    assert custody.process_stop_snapshot(tmp_path, {"daemon"}) == [row], "a stop that starts now has it to settle"
    assert custody.pending_process_stops(tmp_path, {"daemon"}) == ["process 880060 remains alive or unconfirmed"]
    assert not custody.recorded_alive({**row, "fingerprint": {"start_time_boot": _born(4)}}), "an earlier owner's row"
    windows.refused = {}
    assert custody.signal_recorded(row) is True and windows.table == {}
    assert not custody.recorded_alive(row) and owned_shutdown._exit_proven(880060)
    assert custody.process_stop_snapshot(tmp_path, {"daemon"}) == [] == custody.pending_process_stops(tmp_path, {"daemon"})


@pytest.mark.parametrize("asked, ended, said", [
    (False, False, "process 880060 signal failed"), (True, False, "process 880060 tree exit unconfirmed"), (True, True, "")])
@pytest.mark.parametrize("window", [0, 0.05])
def test_a_recorded_stop_on_windows_keeps_its_callers_window_and_tells_a_refusal_from_a_slow_exit(
        monkeypatch, tmp_path, window, asked, ended, said):
    calls, failures = [], []
    monkeypatch.setattr(custody, "IS_WINDOWS", True)
    monkeypatch.setattr(custody, "signal_recorded", lambda _row, **how: calls.append(how) or ended)
    monkeypatch.setattr(custody, "windows_tree_asked", lambda _pid: asked)
    monkeypatch.setattr(custody, "recorded_tree_owed", lambda _row: False)
    monkeypatch.setattr(custody, "_fingerprint_matches", lambda _row, **_kw: not (calls and ended))
    custody.append_jsonl(custody.ledger_path(tmp_path), {"pid": 880060, "purpose": "daemon", "scope": "daemon", "fingerprint": {}})
    stopped = custody.stop_ledgered_processes(tmp_path, {"daemon"}, timeout_sec=window, unconfirmed=failures)
    assert calls == [{"at_once": window == 0, "wait": window}]
    assert (stopped, failures) == (([], [said]) if said else ([880060], []))
    assert [row["pid"] for row in custody._read_ledger(tmp_path)] == ([880060] if said else [])


def _windows_child(windows, **more):
    """A child of this process, PID 880060: its Popen holds a handle, so its number outlives its exit."""
    return SimpleNamespace(pid=880060, _handle=windows.own(880060), returncode=None, poll=lambda: None if 880060 in windows.table else 1,
                           wait=lambda timeout=None: 1, **more)


def _windows_lane(monkeypatch, tmp_path, table):
    """The update door over a Windows table: its child is started as Windows starts it, with no Job, marker or group
    witness; its PID is 880060. ``asked`` takes every stop that would go by a number or by the root alone."""
    windows, asked = _Windows(monkeypatch, table), []
    monkeypatch.setattr(custody, "IS_WINDOWS", True)
    for name in ("kill_process_tree", "kill_pid_tree", "request_process_tree_kill", "_hidden_run"):
        monkeypatch.setattr(platform_layer, name, lambda *args, _name=name, **_kw: asked.append((_name, args)))
    child = _windows_child(windows, kill=lambda: asked.append(("kill", ())))
    lanes = maintenance.MaintenanceChildren()
    lanes.body_git._process, lanes.body_git._data_root = child, tmp_path
    return windows, lanes, asked


def test_an_update_on_windows_ends_its_child_by_birth_and_spares_an_earlier_owners(monkeypatch, tmp_path):
    """880063 was started by whoever bore 880060 before; ``taskkill /T`` would end it with our child."""
    windows, lanes, asked = _windows_lane(monkeypatch, tmp_path, {
        880060: (1, 10.0), 880061: (880060, 11.0), 880062: (880061, 12.0), 880063: (880060, 3.0)})
    assert lanes.settle(0) == []
    assert sorted(windows.ended) == [880060, 880061, 880062] and windows.ended[-1] == 880060, "the root last"
    assert set(windows.table) == {880063} and asked == []


@pytest.mark.parametrize("exited", [False, True])
def test_an_update_on_windows_declines_while_the_table_is_unread_and_ends_the_child_on_the_next_pass(
        monkeypatch, tmp_path, exited):
    """``exited``: the child ends by itself between the two passes; what it started still runs and is still its."""
    windows, lanes, asked = _windows_lane(monkeypatch, tmp_path, {880060: (1, 10.0), 880061: (880060, 11.0)})
    windows.unread = True
    assert lanes.settle(0) == ["body_git"]
    assert windows.ended == [] and set(windows.table) == {880060, 880061} and asked == []
    assert lanes.body_git._ending(), "the child is still owed an end"
    if exited:
        del windows.table[880060]
        assert lanes.settle(0) == ["body_git"], "its own exit is not the end of its tree"

    windows.unread = False
    assert lanes.settle(0) == [] and windows.table == {} and asked == []
    assert windows.ended == ([880061] if exited else [880061, 880060])


def test_one_pass_over_every_windows_lane_waits_once(monkeypatch, tmp_path):
    """The door's window is checked between passes, so a pass must not wait anew for each lane."""
    clock, waits = [100.0], []

    def end(_proc, *, force, wait, before):
        waits.append((force, round(wait, 3)))
        clock[0] += 1.5
        return False

    monkeypatch.setattr(custody, "IS_WINDOWS", True)
    monkeypatch.setattr(held_launches, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(platform_layer, "windows_end_held", end)
    held_launches.end_held_launches([(tmp_path, SimpleNamespace(pid=pid, poll=lambda: None)) for pid in (880060, 880070, 880080)])
    assert waits == [(False, 2.0), (False, 0.5), (False, 0.0)]


@pytest.mark.parametrize("whole", [True, False])
def test_a_windows_child_that_could_not_be_recorded_is_ended_by_birth(monkeypatch, tmp_path, whole):
    windows, _lanes, asked = _windows_lane(monkeypatch, tmp_path, {
        880060: (1, 10.0), 880061: (880060, 11.0), 880063: (880060, 3.0)})
    windows.refused = {} if whole else {880061: 5}

    def refuse(*_a, **_kw):
        raise OSError("ledger full")

    monkeypatch.setattr(custody.subprocess, "Popen", lambda *_a, **_kw: _windows_child(windows))
    monkeypatch.setattr(custody, "record_process", refuse)
    monkeypatch.setattr(custody, "kill_process_tree", lambda proc: asked.append(("kill_process_tree", (proc,))))
    with pytest.raises(RuntimeError, match="durable custody") as refused:
        custody.spawn_supervised(["unused"], drive_root=tmp_path, purpose="maintenance", scope="session")
    assert ("not confirmed" in str(refused.value)) is not whole, "an exited root is not the end of what it started"
    assert windows.ended == [880060, 880061][:1 + whole] and asked == []
    assert set(windows.table) == ({880063} if whole else {880061, 880063})


def test_a_held_windows_service_is_confirmed_only_once_what_it_started_ended(tmp_path, monkeypatch):
    windows, row = _windows_launch(tmp_path, monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
    windows.refused = {880061: 5}
    item = {"key": "web", "proc": _windows_child(windows, _ouroboros_custody=row), "birth": _born(10), "drive_root": tmp_path}

    def confirmed(graceful):
        return process_scope.end_held_processes([item], graceful=graceful)["web"]["facts"]["exit_confirmed"]

    assert confirmed(False) is False and windows.ended == [880060]
    assert confirmed(True) is False, "the exited leader alone confirms nothing on a retry"
    assert _noted(tmp_path) == [{"boot": 7, "by": custody._THIS_PROCESS}]
    windows.refused = {}
    assert confirmed(True) is True and windows.table == {} and _nothing_recorded(tmp_path)


def test_the_executors_settle_step_keeps_a_windows_service_while_what_it_started_runs(monkeypatch, tmp_path):
    """Emergency Stop's step asks at once and waits for nothing; the record stays until a later stop saw the end."""
    from ouroboros import workspace_executor as executor

    windows = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
    for module in (platform_layer, custody):
        monkeypatch.setattr(module, "IS_WINDOWS", True)
    windows.refused = {880061: 5}
    record = executor._ExecutorService(
        service_id="t:web", task_id="t", name="web", cmd=["web"], host_cwd=tmp_path, backend_cwd=str(tmp_path), cwd_root="",
        executor=executor.ExecutorRef(kind="local", executor_id="local", network="host", mappings=()), outputs=[],
        before_outputs={}, local_proc=_windows_child(windows), backend_pid="880060")
    monkeypatch.setattr(executor, "_SERVICES", {"t:web": record})
    for _attempt in range(2):
        assert executor._stop_service_record(record, wait=False)["stop_failed"] is True
        assert windows.ended == [880060] and executor._SERVICES == {"t:web": record}
    windows.refused = {}
    executor._stop_service_record(record, wait=False)
    assert windows.table == {} and executor._stop_service_record(record, wait=False)["state"] == "stopped"
    assert executor._SERVICES == {}


def test_a_windows_open_refused_for_no_known_reason_is_not_an_exit(monkeypatch):
    row = {"pid": 70, "fingerprint": {"start_time": "recorded"}}
    monkeypatch.setattr(custody, "IS_WINDOWS", True)
    monkeypatch.setattr(custody, "pid_is_zombie", lambda _pid: False)
    monkeypatch.setattr(custody, "pid_is_alive", lambda _pid: False)
    monkeypatch.setattr(custody, "_recorded_identity", lambda _row: (None, {}, []))
    for gone in (False, True):
        monkeypatch.setattr(custody, "pid_provably_gone", lambda _pid, gone=gone: gone)
        assert custody._fingerprint_matches(row) is not gone
        assert custody._fingerprint_matches(row, require_measured=True) is False, "unknown never grants a signal"


def _pool_of(monkeypatch, slot, *, windows):
    """The update's stop of this one worker, with no daemon to spare."""
    from supervisor import queue, worker_pool_lifecycle, workers

    def kill_workers(*, disable_reason, **_kw):
        monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", disable_reason)
        workers._tear_down_slots(list(workers.WORKERS.values()))
        workers.WORKERS.clear()  # as the real stop: the live ones too
        return True

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", windows)
    monkeypatch.setattr(queue, "_retained_daemon_pids", lambda: set())
    monkeypatch.setattr(worker_pool_lifecycle, "reconcile_confirmed_dead_review_owners", lambda *_a: None)
    monkeypatch.setattr(worker_pool_lifecycle, "remember_launch_groups", lambda *_a, **_kw: "")
    for name, value in (("IS_WINDOWS", windows), ("WORKERS", {1: slot}), ("kill_workers", kill_workers),
                        ("_WORKER_POOL_DISABLED_REASON", "")):
        monkeypatch.setattr(workers, name, value)
    return worker_pool_lifecycle


def _windows_worker(monkeypatch, table):
    """PID 880060 over a Windows table; its Process handle keeps that number. A worker whose stop channel is closed ends
    by itself, as its lifeline does."""
    windows = _Windows(monkeypatch, table)
    slot = SimpleNamespace(wid=1, proc=SimpleNamespace(
        pid=880060, sentinel=windows.own(880060), is_alive=lambda: 880060 in windows.table, join=lambda timeout=None: None,
        _ouroboros_stop_socket=SimpleNamespace(close=lambda: windows.table.pop(880060, None))))
    return windows, _pool_of(monkeypatch, slot, windows=True)


@pytest.mark.parametrize("dead", [False, True])
def test_an_update_ends_a_windows_workers_own_tree_and_spares_its_numbers_earlier_owners(monkeypatch, dead):
    """With no daemon alive too. A dead worker has left the table; its held number still tells when it started."""
    table = {880060: (1, 10.0), 880061: (880060, 11.0), 880062: (880061, 12.0), 880063: (880060, 3.0)}
    if dead:
        del table[880060]
    windows, pool = _windows_worker(monkeypatch, table)
    assert pool.kill_workers_for_update(result_reason="update") == []
    assert windows.ended == [880062, 880061, 880060][:3 - dead] and set(windows.table) == {880063}


@pytest.mark.parametrize("exited", [False, True])
@pytest.mark.parametrize("why", ["table unread", "child refused"])
def test_every_next_press_names_an_unproven_windows_worker_until_its_tree_is_read_and_ended(monkeypatch, exited, why):
    """The stopped pool forgets the worker, the update does not; ``exited``: it ends by itself between two presses."""
    windows, pool = _windows_worker(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0), 880063: (880060, 3.0)})
    windows.unread, windows.refused = why == "table unread", {880061: 5} if why == "child refused" else {}
    assert pool.kill_workers_for_update(result_reason="update") == ["worker:880060"]
    named = "worker:880060"
    if exited:
        del windows.table[880060]
        named += ": ended, but what it started is not proven ended"
    assert pool.kill_workers_for_update(result_reason="update") == [named]
    assert windows.ended == [] and {880061, 880063} <= set(windows.table)

    windows.unread, windows.refused = False, {}
    assert pool.kill_workers_for_update(result_reason="update") == []
    assert windows.ended == [880061, 880060][:2 - exited] and set(windows.table) == {880063}
    assert pool.kill_workers_for_update(result_reason="update") == [] and len(windows.ended) == 2 - exited


def test_a_door_that_goes_on_ends_the_windows_worker_and_still_names_what_it_could_not(monkeypatch):
    """It returns the files beside whatever is left (#2988), so it asks for more than an update does and hides nothing."""
    windows, pool = _windows_worker(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
    windows.unread = True
    named = ["worker:880060: ended, but what it started is not proven ended"]
    assert pool.kill_workers_for_update(result_reason="update", goes_on=True) == named
    assert windows.ended == [880060] and set(windows.table) == {880061}
    assert pool.kill_workers_for_update(result_reason="update") == named, "a later update is still refused"


@pytest.mark.parametrize("why", ["table unread", "birth unread"])
def test_what_an_ordinary_stop_left_of_a_windows_worker_is_named_by_the_next_update(monkeypatch, why):
    """A cancel or a timeout ends the worker at once, by the handle its slot holds, whatever cannot be read; the slot is
    gone, its tree is not forgotten, and what it started ends only once it is proven."""
    from supervisor import workers

    windows, pool = _windows_worker(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0), 880063: (880060, 3.0)})
    windows.unread, windows.blind = why == "table unread", {880060} if why == "birth unread" else set()
    slot = workers.WORKERS.pop(1)
    assert pool.kill_worker_tree(880060) is False and windows.ended == [], "a number alone ends nobody"
    assert pool.kill_worker_tree(880060, proc=slot.proc) is False and windows.ended == [880060]
    for _press in range(2):
        named = pool.kill_workers_for_update(result_reason="update")
        assert named == ["process:880060: what it started is not proven ended"] and windows.ended == [880060]
    windows.unread, windows.blind = False, set()
    assert pool.kill_workers_for_update(result_reason="update") == []
    assert windows.ended == [880060, 880061] and set(windows.table) == {880063} and not windows.handles


def test_a_windows_tree_owed_under_a_root_the_update_spares_is_neither_ended_nor_named_nor_forgotten(monkeypatch):
    from supervisor import queue

    windows, pool = _windows_worker(monkeypatch, {
        880060: (1, 10.0), 880070: (1, 20.0), 880071: (880070, 21.0)})
    windows.unread = True
    assert platform_process_target.windows_end_tree(880070, _born(20)) is False
    windows.unread = False
    monkeypatch.setattr(queue, "_retained_daemon_pids", lambda: {880070})
    assert pool.kill_workers_for_update(result_reason="update") == [] and windows.ended == [880060]
    assert platform_process_target.windows_tree_owed(880070) and set(windows.table) == {880070, 880071}
    monkeypatch.setattr(queue, "_retained_daemon_pids", lambda: set())
    assert pool.kill_workers_for_update(result_reason="update") == [] and windows.table == {}


# --- an ordinary Windows stop says first that it may stay unfinished ---

_WINDOWS_DOORS = ["update", "sweep", "server stop", "held child", "lane", "service", "executor's record"]


def _windows_stop(root, door, windows, row):
    """One stop of the recorded launch through ``door``. True: that door saw its whole tree end."""
    if door in ("update", "sweep"):
        return _met(root, door)
    if door == "server stop":
        return all(owned_shutdown._stop_ledgered(root, record, time.monotonic() + 0.3, set())
                   for record in owned_shutdown.owned_records(root, strict=True))
    if door == "executor's record":
        return workspace_executor._kill_host_pid({"host_pid": 880060, "fingerprint": row["fingerprint"],
                                                  "record_type": "service", "name": "web"}, drive_root=root)
    child = _windows_child(windows, _ouroboros_custody=row)
    if door == "held child":
        return held_launches.end_windows_child(root, child, force=False)
    if door == "service":  # the forced stop: its root is asked first
        item = {"key": "web", "proc": child, "birth": _born(10), "drive_root": root}
        return process_scope.end_held_processes([item], graceful=False)["web"]["facts"]["exit_confirmed"]
    held_launches.end_held_launches([(root, child)])
    return not held_launches.still_ending(child)


@pytest.mark.parametrize("lock_busy", [False, True])
@pytest.mark.parametrize("door", _WINDOWS_DOORS)
def test_every_ordinary_windows_stop_is_on_record_before_its_first_request_and_gone_after_the_last_exit(
        tmp_path, monkeypatch, door, lock_busy):
    """Whoever ended the server between the two would otherwise leave an exited root and a row with nothing left to ask."""
    windows, row = _windows_launch(tmp_path, monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0), 880070: (1, 5.0)})
    windows.witness, lock = lambda: _noted(tmp_path), platform_layer.acquire_exclusive_file_lock
    note = {"boot": 7, "by": custody._THIS_PROCESS}
    if lock_busy:  # another writer has the ledger until then: the word waits beside the ownership set
        monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock",
                            lambda *args, **how: lock(*args, **how) if windows.ended else None)
    assert _windows_stop(tmp_path, door, windows, row) is True
    assert windows.witnessed == [[note], [note]] and sorted(windows.ended) == [880060, 880061]
    assert set(windows.table) == {880070}
    _another_process(monkeypatch, windows)
    assert _update(tmp_path) == (True, []) and _nothing_recorded(tmp_path)


@pytest.mark.parametrize("door", _WINDOWS_DOORS)
def test_a_windows_stop_nobody_can_record_asks_nobody(tmp_path, monkeypatch, door):
    windows, row = _windows_launch(tmp_path, monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
    with monkeypatch.context() as patch:
        patch.setattr(custody, "append_jsonl", lambda *_a, **_kw: False)
        patch.setattr(owned_shutdown, "record_ledgered_process", lambda *_a, **_kw: False)
        assert _windows_stop(tmp_path, door, windows, row) is False
        assert door != "update" or "could not be recorded first" in _update(tmp_path)[1][0]
        assert windows.ended == [] and set(windows.table) == {880060, 880061}
    assert _windows_stop(tmp_path, door, windows, row) is True and windows.table == {}


@pytest.mark.parametrize("why", ["table unread", "branch refused"])
@pytest.mark.parametrize("door", [door for door in _WINDOWS_DOORS if door != "service"])
def test_a_windows_stop_that_asked_nobody_writes_only_once_its_root_has_exited_beside_a_doubt(
        tmp_path, monkeypatch, door, why):
    """A live root still answers for itself. Once it is gone, only the word says that what it started may run."""
    windows, row = _windows_launch(tmp_path, monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
    windows.unread, windows.refused = why == "table unread", {880061: 5} if why == "branch refused" else {}
    ledger = custody.ledger_path(tmp_path)
    stored = ledger.read_bytes()
    assert _windows_stop(tmp_path, door, windows, row) is False and windows.ended == []
    assert ledger.read_bytes() == stored and len(owned_shutdown.owned_records(tmp_path, strict=True)) == 1

    del windows.table[880060]
    assert _windows_stop(tmp_path, door, windows, row) is False and windows.ended == []
    assert _noted(tmp_path) == [{"boot": 7, "by": custody._THIS_PROCESS}]
    windows.unread = False
    _another_process(monkeypatch, windows)
    ok, blockers = _update(tmp_path)
    assert not ok and "restart the computer" in "".join(blockers) and windows.ended == [] and 880061 in windows.table
    windows.table.clear()
    windows.boot = 8
    assert _update(tmp_path) == (True, []) and _nothing_recorded(tmp_path)


@pytest.mark.parametrize("door", _WINDOWS_DOORS)
def test_a_windows_stop_cut_off_half_way_leaves_its_word_to_the_next_process(tmp_path, monkeypatch, door):
    """Its root is gone, a process started in between runs, and the handles went with whoever made the stop."""
    windows, row = _windows_launch(tmp_path, monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})

    def cut():
        if 880060 not in windows.table:
            raise SystemExit

    windows.before_end = [lambda: windows.table.update({880062: (880061, 12.0)}), cut, cut]
    with pytest.raises(SystemExit):
        _windows_stop(tmp_path, door, windows, row)
    [first] = _noted(tmp_path)
    _another_process(monkeypatch, windows)
    ok, blockers = _update(tmp_path)
    assert not ok and "restart the computer" in "".join(blockers) and _noted(tmp_path) == [first]
    assert windows.ended == ([880060] if door == "service" else [880061, 880060]) and 880062 in windows.table
    windows.table.clear()
    windows.boot = 8
    assert _update(tmp_path) == (True, []) and _nothing_recorded(tmp_path)


@pytest.mark.parametrize("noted, now, holds", [
    ({"boot": 7}, 7, True), ({"boot": 7}, 8, False), ({"boot": 7}, 0, True), ({"boot": 0}, 8, True), (True, 8, True)],
    ids=["the same start", "a later start", "not told now", "not told then", "noted before starts were counted"])
def test_only_another_start_of_the_computer_ends_another_processes_windows_note(tmp_path, monkeypatch, noted, now, holds):
    """By Windows' own count, for equality alone: a clock set a day forward, with no restart, changes nothing."""
    noted = {**noted, "by": "a process that is gone"} if isinstance(noted, dict) else noted
    windows, row = _windows_launch(tmp_path, monkeypatch, {}, fingerprint={}, exit_unmeasured=noted)
    windows.boot, clock = now, time.time
    monkeypatch.setattr(time, "time", lambda: clock() + 86_400)
    assert custody.tree_left_unended(row) is holds
    ok, blockers = _update(tmp_path)
    assert ok is not holds and ("restart the computer" in "".join(blockers)) is holds
    assert _nothing_recorded(tmp_path) is not holds and windows.ended == []


@pytest.mark.parametrize("force", [False, True])
def test_a_windows_branch_seen_while_its_roots_birth_was_unread_is_not_forgotten_once_a_link_of_it_exits(monkeypatch, force):
    """Nobody is asked by it: with no birth of the root, a child of its number's earlier owner (880063) looks the same."""
    windows = _Windows(monkeypatch, {
        880060: (1, 10.0), 880061: (880060, 11.0), 880062: (880061, 12.0), 880063: (880060, 3.0)})
    windows.blind, child = {880060}, _windows_child(windows)
    assert platform_process_target.windows_end_held(child, force=force) is False
    asked = [880060] if force else []
    assert windows.ended == asked, "the held child itself at most"
    del windows.table[880061]
    windows.blind = set()
    for _look in range(2):
        assert platform_process_target.windows_end_owed() == [880060] and windows.ended == asked
    assert {880062, 880063} <= set(windows.table)
    del windows.table[880062]
    assert platform_process_target.windows_end_owed() == [] and windows.ended == [880060]
    assert windows.table == {880063: (880060, 3.0)} and not windows.handles


def test_one_look_at_a_windows_tree_reads_two_snapshots_and_the_starts_of_that_tree_alone(monkeypatch):
    tree = {880060: (1, 10.0), 880061: (880060, 11.0), 880062: (880061, 12.0)}
    windows = _Windows(monkeypatch, {**tree, **{pid: (1, 1.0) for pid in range(880100, 880400)}})
    assert platform_process_target.windows_process_table({880060}) == tree
    assert windows.snapshots == 2 and sorted(windows.starts) == sorted(tree)


@pytest.mark.parametrize("passed_on", [False, True])
def test_a_windows_number_that_changes_hands_before_its_start_is_read_proves_nothing(monkeypatch, passed_on):
    def world():
        windows = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)})
        windows.before_start = [
            lambda: windows.table.update({880061: (1, 20.0)}) if passed_on else windows.table.pop(880061)]
        return windows

    world()
    assert platform_process_target.windows_process_table({880060}) == {880060: (1, 10.0), 880061: (880060, None)}
    windows = world()
    assert platform_process_target.windows_end_tree(880060, _born(10)) is True
    assert windows.ended == [880060] and set(windows.table) == ({880061} if passed_on else set())


def test_a_windows_tree_remembers_what_must_be_on_record_first_for_whichever_attempt_asks(monkeypatch):
    windows, answers, calls = _Windows(monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)}), [False, True], []
    windows.refused = {880061: 5}
    assert platform_process_target.windows_end_tree(
        880060, _born(10), before=lambda: calls.append(1) or answers.pop(0)) is False
    assert calls == [], "nobody was to be asked yet"
    windows.refused = {}
    assert platform_process_target.windows_end_owed() == [880060] and windows.ended == [] and len(calls) == 1
    assert platform_process_target.windows_end_owed() == [] and windows.table == {} and len(calls) == 2


@pytest.mark.parametrize("refused", [False, True])
def test_panic_asks_a_recorded_windows_tree_before_it_writes_and_waits_for_no_lock(tmp_path, monkeypatch, refused):
    """880070 is an installation daemon the launch started: it and its own stay."""
    windows, row = _windows_launch(tmp_path, monkeypatch, {
        880060: (1, 10.0), 880061: (880060, 11.0), 880070: (880060, 12.0), 880071: (880070, 13.0)})
    windows.refused, windows.witness = {880061: 5} if refused else {}, lambda: _noted(tmp_path)
    waits, lock = [], platform_layer.acquire_exclusive_file_lock
    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", lambda *args, **how: (
        waits.append((how["timeout_sec"], len(windows.ended))) or lock(*args, **how)))
    assert held_launches.end_recorded(tmp_path, row, retained={880070}, at_once=True) is not refused
    assert windows.ended == [880060, 880061][:2 - refused] and {880070, 880071} <= set(windows.table)
    assert windows.witnessed == [[]] * len(windows.ended), "nothing is written before a request"
    assert waits and all(wait == 0.0 and after == len(windows.ended) for wait, after in waits)
    assert _noted(tmp_path) == ([{"boot": 7, "by": custody._THIS_PROCESS}] if refused else [])


@pytest.mark.parametrize("refused", [False, True])
def test_panics_stop_of_a_kept_windows_service_asks_first_and_names_what_it_did_not_see_end(tmp_path, monkeypatch, refused):
    windows, _ = _windows_launch(tmp_path, monkeypatch, {880060: (1, 10.0), 880061: (880060, 11.0)},
                                 owner_task="t-a", purpose="service:web", kernel_birth=_born(10))
    windows.refused, windows.witness = {880061: 5} if refused else {}, lambda: _noted(tmp_path)
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda pid: windows.birth(pid) or None)
    monkeypatch.setattr(launch_custody, "_PANIC_RECORD_STOP_SEC", 30.0)  # the answer, whatever this machine's speed
    assert launch_custody.panic_stop_kept(tmp_path) == {
        "state": "unconfirmed" if refused else "completed", "requested": ["pid-880060"],
        "unconfirmed": ["pid-880060"] if refused else []}
    assert windows.ended[0] == 880060 and windows.witnessed[0] == [] and len(_noted(tmp_path)) == refused


@pytest.mark.parametrize("where", ["ledger", "waiting copy", "a helper's drive"])
@pytest.mark.parametrize("scope, purpose", [("session", "service:web"), ("task", "helper")])
def test_every_reader_keeps_a_windows_launch_that_only_a_note_holds(tmp_path, monkeypatch, where, scope, purpose):
    """Its process is gone, so nobody is asked: its folder waits, its writers are unknown, Panic names it and an update
    is refused, until the computer has started again."""
    launch = {"scope": scope, "purpose": purpose, "owner_task": "t-a"}
    if where == "waiting copy":
        windows, row = _windows_launch(tmp_path, monkeypatch, {}, **launch)
        with monkeypatch.context() as patch:
            patch.setattr(platform_layer, "acquire_exclusive_file_lock", lambda *_a, **_kw: None)
            assert held_launches.note_met_leader(tmp_path, row, 0.0) == (None, True)
        _another_process(monkeypatch, windows)
    else:
        drive = tmp_path / "task_drives" / "helper" if where == "a helper's drive" else None
        windows, row = _windows_launch(tmp_path, monkeypatch, {}, drive=drive, **launch,
                                       exit_unmeasured={"boot": 7, "by": "a process that is gone"})
    record = custody.custody_record_id(held_launches._as_launch(row))

    def answers():
        return (launch_custody.retained_processes(tmp_path, launch_custody.read_custody(tmp_path),
                                                  matches=lambda owner, _root: owner == "t-a"),
                [state for _entry, state in launch_custody.unsettled_rows(tmp_path, {"t-a"})],
                [item["state"] for item in launch_custody.kept_services(tmp_path)["services"]],
                launch_custody.panic_stop_kept(tmp_path), _update(tmp_path)[0])

    assert answers() == ([("t-a", 880060, "pending")], ["unknown"], ["unknown"] if scope == "session" else [],
                         {"state": "unconfirmed", "requested": [], "unconfirmed": [record]}, False)
    windows.boot = 8
    assert answers() == ([], [], [], {"state": "completed", "requested": [], "unconfirmed": []}, True)
    assert windows.ended == []


@pytest.mark.parametrize("wait", [False, True])
def test_panic_asks_every_saved_record_before_it_looks_at_any_of_their_trees(tmp_path, monkeypatch, wait):
    order, folder = [], tmp_path / "state" / "executor_processes"
    records = [(folder / f"{pid}.json", {"host_pid": pid, "executor_type": "local", "record_type": "service",
                                         "name": str(pid)}) for pid in (880060, 880070)]
    monkeypatch.setattr(workspace_executor, "_kill_host_pid",
                        lambda record, **how: order.append((record["host_pid"], how["at_once"])))
    monkeypatch.setattr(workspace_executor, "_settle_durable_record", lambda *_a, **_kw: {})
    monkeypatch.setattr(held_launches, "note_asked_trees",
                        lambda asked: order.append([(root, row["pid"]) for root, row in asked]))
    workspace_executor._settle_records(records, wait=wait)
    asked = [(880060, not wait), (880070, not wait)]
    assert order == (asked if wait else [*asked, [(tmp_path, 880060), (tmp_path, 880070)]])


# --- a worker's own tree, a group nobody led, an odd byte: any host ---


_NEWBORN = 880204


class _Posix:
    """The processes around one worker, by number, starter and birth. What ``after`` holds for a look happens right behind
    it, before a birth is read; a look in ``failed`` reads nothing. Whoever ends leaves what it started to process 1."""

    def __init__(self, monkeypatch, table):
        from supervisor import worker_pool_lifecycle

        self.table, self.born = dict(table), {pid: f"darwin-start:{pid}.000000" for pid in (*table, _NEWBORN)}
        self.unread, self.refused, self.slow, self.after, self.looks, self.asked = set(), set(), set(), {}, 0, []
        self.failed = ()
        monkeypatch.setattr(worker_pool_lifecycle, "_LEFT_SETTLE_SEC", 0.0)
        for name, answer in {
                "IS_WINDOWS": False, "IS_LINUX": False,  # Darwin births below. Linux pidfds have their own witness.
                "_process_children": self.look, "force_kill_pid": self.kill,
                "_collect_descendants": lambda _pid, _found: None,  # the fallback finds nobody either
                "process_start_time": lambda pid: "" if pid in self.unread or pid not in self.table else self.born[pid],
                "pid_provably_gone": lambda pid: pid not in self.table}.items():
            monkeypatch.setattr(platform_layer, name, answer)
        monkeypatch.setattr(process_containment, "pid_is_zombie", lambda _pid: False)

    def look(self):
        self.looks, shown = self.looks + 1, {}
        for pid, parent in self.table.items():
            shown.setdefault(parent, []).append(pid)
        self.after.pop(self.looks, lambda: None)()
        return None if self.looks in self.failed else shown

    def leave(self, pid):
        self.table = {other: 1 if parent == pid else parent for other, parent in self.table.items() if other != pid}

    def pass_on(self, pid):
        self.table[pid], self.born[pid] = 1, "darwin-start:9.000009"

    def kill(self, pid):
        self.asked.append(pid)
        if pid in self.refused:
            return False
        if pid not in self.slow:
            self.leave(pid)
        return True


@pytest.mark.parametrize("why, sent, alone, left", [
    ("whole", [_CHILD, _PID], 0, set()), ("child exits after look 1", [_PID], 0, set()),
    ("number passed on after look 1", [_PID], 0, {_CHILD}), ("number passed on after look 2", [_PID], 0, {_CHILD}),
    ("birth unread", [], 1, {_CHILD}), ("signal refused", [_CHILD, _PID], 1, {_CHILD}),
    ("exited", [], 0, set()), ("spared", [], 0, set()),
    ("new child in look 2", [_CHILD, _NEWBORN, _PID], 0, set()), ("child's birth unread", [_PID], 0, {_CHILD}),
    ("new child in look 2, then the worker ends", [], 1, {_CHILD, _NEWBORN}),
    ("a starter ends after look 1", [_PID], 0, {_NEWBORN}), ("look 1 fails", [_CHILD, _PID], 0, set()),
    ("look 2 fails", [_PID], 0, {_CHILD, _PID})])
def test_a_posix_workers_tree_is_ended_by_births_and_never_by_a_number_that_passed_on(monkeypatch, why, sent, alone, left):
    """An ordinary stop. 880299 is an installation daemon the worker started: it and what it started stay. Whoever was
    seen and is not seen to end is remembered, the worker's own number stands for a table that was not read, and the
    answer says so. Nobody left, no record. A number that passes on between a look and the reading of its birth shows only
    the stranger's, and it could as well be the child's own, its starter gone: kept until it is free, never asked."""
    from supervisor import queue, worker_pool_lifecycle, workers

    world, direct = _Posix(monkeypatch, {_PID: 1, _CHILD: _PID, _OTHER: _PID, _CARRIER: _OTHER}), []
    if why.startswith("number passed on"):
        world.after[int(why[-1])] = lambda: world.pass_on(_CHILD)
    elif why.startswith("child exits"):
        world.after[1] = lambda: world.leave(_CHILD)
    elif why.startswith("new child"):
        world.after[1] = lambda: world.table.update({_NEWBORN: _PID})
        if why.endswith("ends"):
            world.after[2] = lambda: world.leave(_PID)
    elif why.startswith("a starter"):
        world.table[_NEWBORN], world.after[1] = _CHILD, lambda: world.leave(_CHILD)
    world.unread = {"birth unread": {_PID}, "child's birth unread": {_CHILD}}.get(why, set())
    world.refused = {_CHILD, _PID} if why == "signal refused" else set()
    world.failed = {int(why.split()[1])} if why.endswith("fails") else ()
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(queue, "_retained_daemon_pids", lambda: {_OTHER, *([_PID] if why == "spared" else [])})
    proc = SimpleNamespace(is_alive=lambda: why != "exited", kill=lambda: direct.append(why))
    assert worker_pool_lifecycle.kill_worker_tree(_PID, proc=proc) is (False if left else None)
    assert world.asked == sent and len(direct) == alone
    assert {pid: set(who) for pid, who in worker_pool_lifecycle._LEFT_RUNNING.items()} == ({_PID: left} if left else {})


def _posix_worker(monkeypatch, table):
    world = _Posix(monkeypatch, table)
    slot = SimpleNamespace(wid=1, proc=SimpleNamespace(
        pid=_PID, is_alive=lambda: _PID in world.table, join=lambda timeout=None: None, kill=lambda: world.leave(_PID),
        _ouroboros_stop_socket=SimpleNamespace(close=lambda: world.leave(_PID))))
    return world, _pool_of(monkeypatch, slot, windows=False)


@pytest.mark.parametrize("exited", [False, True])
@pytest.mark.parametrize("why", ["birth unread", "signal refused"])
def test_every_next_press_names_a_posix_worker_until_what_it_started_is_proven_or_gone(monkeypatch, exited, why):
    """The worker runs on, its stop channel open, as the proof of its child. ``exited``: it ends by itself between two
    presses; its child is then asked by nobody and blocks the update until it ends."""
    world, pool = _posix_worker(monkeypatch, {_PID: 1, _CHILD: _PID})
    world.unread, world.refused = ({_CHILD}, set()) if why == "birth unread" else (set(), {_CHILD})
    assert pool.kill_workers_for_update(result_reason="update") == [f"worker:{_PID}"]
    named = f"worker:{_PID}"
    if exited:
        world.leave(_PID)
        named += ": ended, but what it started is not proven ended"
    assert pool.kill_workers_for_update(result_reason="update") == [named] and _PID not in world.asked
    assert (_CHILD in world.asked) is (why == "signal refused")

    world.unread, world.refused, world.asked = set(), set(), []
    if exited:
        assert pool.kill_workers_for_update(result_reason="update") == [named] and world.asked == []
        world.leave(_CHILD)
    assert pool.kill_workers_for_update(result_reason="update") == []
    assert world.asked == ([] if exited else [_CHILD, _PID]) and world.table == {}


def test_a_door_that_goes_on_ends_the_posix_worker_and_still_names_what_it_could_not(monkeypatch):
    world, pool = _posix_worker(monkeypatch, {_PID: 1, _CHILD: _PID})
    world.unread = {_CHILD}
    named = [f"worker:{_PID}: ended, but what it started is not proven ended"]
    assert pool.kill_workers_for_update(result_reason="update", goes_on=True) == named
    assert world.asked == [_PID] and set(world.table) == {_CHILD}
    assert pool.kill_workers_for_update(result_reason="update") == named, "a later update is still refused"


def test_what_an_ordinary_stop_left_of_a_posix_worker_is_named_by_the_next_update_and_never_asked(monkeypatch):
    """Its slot is gone. A child that turns out to be an installation daemon is not named while it is spared."""
    from supervisor import queue, workers

    world, pool = _posix_worker(monkeypatch, {_PID: 1, _CHILD: _PID})
    world.unread = {_CHILD}
    assert pool.kill_worker_tree(_PID, proc=workers.WORKERS.pop(1).proc) is False and world.asked == [_PID]
    world.unread, owed = set(), [f"process:{_PID}: what it started is not proven ended"]
    for spared, named in ((set(), owed), ({_CHILD}, []), (set(), owed)):
        monkeypatch.setattr(queue, "_retained_daemon_pids", lambda spared=spared: set(spared))
        assert pool.kill_workers_for_update(result_reason="update") == named
    world.leave(_CHILD)
    assert pool.kill_workers_for_update(result_reason="update") == [] and world.asked == [_PID]


def test_what_only_the_second_kill_of_a_posix_worker_sees_blocks_the_update(monkeypatch):
    """The first signal was slow to act; the worker starts a child meanwhile and ends behind the look that shows it."""
    world, pool = _posix_worker(monkeypatch, {_PID: 1})
    world.slow = {_PID}
    world.after = {2: lambda: world.table.update({_NEWBORN: _PID}), 4: lambda: world.leave(_PID)}
    owed = [f"process:{_PID}: what it started is not proven ended"]
    assert pool.kill_workers_for_update(result_reason="update") == owed
    assert world.asked == [_PID] and set(world.table) == {_NEWBORN}


def test_the_only_child_seen_of_a_worker_that_is_a_zombie_by_the_next_look_blocks_the_update(monkeypatch):
    """Look 1 shows the worker alone and look 2 its new child. Then the worker exits: its number and birth stay until it
    is reaped, its child belongs to process 1, and look 3 is whole and shows the worker alone again."""
    world, pool = _posix_worker(monkeypatch, {_PID: 1})
    world.after = {1: lambda: world.table.update({_NEWBORN: _PID}), 2: lambda: world.table.update({_NEWBORN: 1})}
    owed = [f"worker:{_PID}: ended, but what it started is not proven ended"]
    for _press in range(2):
        assert pool.kill_workers_for_update(result_reason="update") == owed
        assert world.asked == [_PID] and set(world.table) == {_NEWBORN}
    world.leave(_NEWBORN)
    assert pool.kill_workers_for_update(result_reason="update") == [] and pool._LEFT_RUNNING == {}


@pytest.mark.parametrize("how", ["the update waits", "the update gives up", "ordinary stop"])
def test_a_child_that_took_the_signal_is_forgotten_only_when_it_is_seen_to_end(monkeypatch, how):
    from supervisor import workers

    world, pool = _posix_worker(monkeypatch, {_PID: 1, _CHILD: _PID})
    world.slow, naps = {_CHILD}, []
    monkeypatch.setattr(pool, "_LEFT_SETTLE_SEC", 0.0 if how == "the update gives up" else 60.0)
    monkeypatch.setattr(pool, "time", SimpleNamespace(
        monotonic=time.monotonic, sleep=lambda sec: naps.append(sec) or world.leave(_CHILD)))
    if how == "ordinary stop":  # it waits for nobody; the next update does
        assert pool.kill_worker_tree(_PID, proc=workers.WORKERS.pop(1).proc) is False and naps == []
    named = [f"worker:{_PID}: ended, but what it started is not proven ended"] if how == "the update gives up" else []
    assert pool.kill_workers_for_update(result_reason="update") == named and len(naps) == (not named)
    world.leave(_CHILD)
    assert pool.kill_workers_for_update(result_reason="update") == [] and pool._LEFT_RUNNING == {}
    assert world.asked == [_CHILD, _PID]


def test_a_table_that_cannot_be_read_is_not_an_empty_one(monkeypatch):
    """The only child shows in look 2 alone. The worker runs on as its proof, and a later press that can read ends both."""
    world, pool = _posix_worker(monkeypatch, {_PID: 1})
    world.after, world.failed = {1: lambda: world.table.update({_NEWBORN: _PID})}, range(3, 1000)
    for _press in range(2):
        assert pool.kill_workers_for_update(result_reason="update") == [f"worker:{_PID}"] and world.asked == []
        assert set(pool._LEFT_RUNNING[_PID]) == {_NEWBORN, _PID}
    world.failed = ()
    assert pool.kill_workers_for_update(result_reason="update") == [] and pool._LEFT_RUNNING == {}
    assert world.asked == [_NEWBORN, _PID] and world.table == {}


@pytest.mark.parametrize("first", ["birth read", "birth unread"])
@pytest.mark.parametrize("later", ["reads whole", "fails first"])
def test_an_unread_table_of_an_ended_worker_is_not_cleared_by_whoever_gets_its_number(monkeypatch, first, later):
    """Nor by a later worker's own failure and the whole look at that one that follows it."""
    from supervisor import workers

    world, pool = _posix_worker(monkeypatch, {_PID: 1})
    world.failed, proc = {2}, workers.WORKERS.pop(1).proc
    world.unread = {_PID} if first == "birth unread" else set()
    owed = [f"process:{_PID}: what it started is not proven ended"]
    assert pool.kill_worker_tree(_PID, proc=proc) is False and world.table == {}
    assert pool.kill_workers_for_update(result_reason="update") == owed
    world.unread, world.asked = set(), []
    world.pass_on(_PID)  # a later worker
    if later == "fails first":
        world.failed = range(world.looks + 1, 1000)
        assert pool.kill_worker_tree(_PID, proc=proc, force=False) is False and world.asked == [] and _PID in world.table
    world.failed = ()  # its own tree is read whole
    assert pool.kill_worker_tree(_PID, proc=proc, force=True) is False and world.table == {} and world.asked == [_PID]
    assert pool.kill_workers_for_update(result_reason="update") == owed


@pytest.mark.parametrize("force", [True, False])
def test_a_worker_its_launch_could_not_prove_blocks_every_update_whoever_has_its_number_later(monkeypatch, force):
    """``force``: an ordinary stop, whose slot is gone after it. The worker obeys and leaves a child nobody has looked
    at, for a look at its number could show a stranger's. Neither its end nor a later worker read whole clears that."""
    from supervisor import workers

    world, pool = _posix_worker(monkeypatch, {_PID: 1, _CHILD: _PID})
    proc, asked = workers.WORKERS.pop(1).proc, []

    def kill():
        asked.append(_PID)
        raise OSError("it was only asked, on its channel, to end")

    with monkeypatch.context() as launch:
        launch.setattr(platform_layer, "child_runs", lambda _proc: None)
        launch.setattr(proc, "kill", kill)
        assert pool.kill_worker_tree(_PID, proc=proc, force=force) is False
    assert asked == [_PID] * force and world.asked == [] and world.looks == 0
    owed = [f"process:{_PID}: what it started is not proven ended"]
    world.leave(_PID)
    assert pool.kill_workers_for_update(result_reason="update") == owed and set(world.table) == {_CHILD}
    world.pass_on(_PID)
    assert pool.kill_worker_tree(_PID, proc=proc, force=True) is False and world.asked == [_PID]
    assert pool.kill_workers_for_update(result_reason="update") == owed


def test_an_end_only_the_update_itself_sees_is_owed_to_the_tasks_own_store_too(monkeypatch):
    """The stop before it has let the task's row go, and that row alone names the store."""
    from supervisor import worker_health, workers

    world, pool = _posix_worker(monkeypatch, {_PID: 1})
    slot, stop, owed = workers.WORKERS[1], workers.kill_workers, []
    running = {"t": {"task": {"id": "t", "budget_drive_root": "/its/own/store"}}}

    def kill_workers(**how):
        stopped = stop(**how)  # both kills of this stop are slow to act
        running.clear()
        world.slow = set()
        return stopped

    slot.busy_task_id, world.slow = "t", {_PID}
    monkeypatch.setattr(workers, "RUNNING", running)
    monkeypatch.setattr(workers, "kill_workers", kill_workers)
    monkeypatch.setattr(worker_health, "owe_worker_exit", lambda worker, root=None: owed.append((worker is slot, root)))
    assert pool.kill_workers_for_update(result_reason="update") == [] and world.table == {}
    assert owed == [(True, None), (True, "/its/own/store")]


def test_a_number_whose_unproven_bearer_ended_is_not_asked_for_whoever_has_it_next(monkeypatch):
    world, pool = _posix_worker(monkeypatch, {_PID: 1, _CHILD: _PID})
    world.unread = {_CHILD}
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda pid: pid == _CHILD or pid not in world.table)
    assert pool.kill_workers_for_update(result_reason="update") == []
    assert world.asked == [_PID] and set(world.table) == {_CHILD}


@posix_only
@pytest.mark.parametrize("group, said", [(_OTHER, "settled"), (_PID, "unknown")])
def test_only_a_group_the_launch_led_keeps_an_exited_launch_unsettled(tmp_path, monkeypatch, group, said):
    """A row may name the group its process was born into: that one living on says nothing of this launch."""
    world = _world(tmp_path, monkeypatch)
    world.liveness = [True]
    row = _maintenance(pgid=group)
    assert process_scope.observe_owned_processes([custody._launch_target(row)]) == {id(row): said}


def test_the_count_of_computer_starts_is_told_on_windows_alone_and_stays_within_one():
    first = platform_layer.windows_boot_id()
    assert platform_layer.windows_boot_id() == first and (first > 0) is (os.name == "nt")


def test_one_odd_byte_in_somebodys_command_line_does_not_void_the_marker_table(monkeypatch):
    def ps(_command, **how):
        shown = f"{_PID} {_PID} tool ".encode() + b"\xff " + _MARK_A.encode() + b"\n"
        return SimpleNamespace(returncode=0, stdout=shown.decode("utf-8", how.get("errors", "strict")))

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(process_containment, "os", SimpleNamespace(path=SimpleNamespace(isdir=lambda _path: False)))
    monkeypatch.setattr(process_containment, "subprocess", SimpleNamespace(run=ps))
    assert process_containment.pids_with_env_marker(_MARK_A) == [_PID]


# --- a Linux worker held since its launch: a forkserver gives its number away before it tells the end ---

_BOOT = "ab" * 16
_LAUNCH = (f"4242.{_BOOT}",) * 2  # the births of the child launched below


class _Launched:
    """One child of a multiprocessing start method with nobody behind it: the library's own Process and Popen, of which
    ``_launch`` alone is replaced. ``bearer`` is who has its number (start ticks, starter), None: nobody; ``hidden``:
    ``/proc`` does not show who (hidepid). A forkserver tells the exit on a pipe of this test. Another child's end
    closes that pipe, and ``status`` is what ``waitpid`` reads, None: another thread has read it and not stored it yet.
    ``lives`` stand in for the child and one process below it: a pipe each, readable from that process's end on, as its
    descriptor (pidfd) is. ``why``: what is wrong with the launch, or what happens while its number is being looked at.
    ``descriptor``: "libc" is a Python without the two wrappers, "missing" a kernel without the two calls. ``asked``
    tells whose descriptor took which signal, ``numbered`` what a direct child took by its number while nobody had read
    its status (to ask any other number fails the test; ``meanwhile`` happens inside that call), ``shut`` what was done
    to the child's channel, ``looks`` which numbers were looked at. ``held`` False: a system where nobody holds it."""

    def __init__(self, monkeypatch, method="forkserver", *, descriptor="open", why="", held=True, manager=None):
        from multiprocessing import forkserver, process

        self.told, self.teller = os.pipe()
        self.lives = {pid: os.pipe() for pid in (_PID, _CHILD)}
        self.bearer = {"another starter": (4242, 1), "nobody has the number": None}.get(why, (4242, 880001))
        self.corpse, self.hidden, self.status, self.children, self.looks = False, False, 0, set(), []
        self.numbered, self.meanwhile, self.freed = [], lambda: None, False
        self.method = method
        self.unopened = {_PID} if descriptor == "refused" else set()  # numbers of which no descriptor can be had
        self.held, self.opened, self.asked, self.shut = {}, [], [], []  # ``held``: those still open here, by whose
        library = importlib.import_module("multiprocessing.popen_" + ("spawn_posix" if method == "spawn" else method))
        close = os.close

        def launch(popen, starting):
            assert "_Popen" not in vars(starting), "the child is sent this whole object from here on"
            popen.pid, popen.sentinel = _PID, self.told

        def stat(pid):
            self.looks.append(pid)
            shown = self.bearer if pid == _PID else (1, 1)  # this process's own is never hidden from it
            if shown is None or why == "no /proc" or self.hidden and pid == _PID:
                raise FileNotFoundError(errno.ENOENT, "nobody has the number, or nobody here may see who does")
            return shown[0], [b"Z" if self.corpse else b"S", str(shown[1]).encode(), *[b"0"] * 15, b"1"]

        def gone(pid):
            self.looks.append(pid)
            return pid == _PID and self.bearer is None

        def waitpid(pid, _flag):
            if self.status is None:
                raise ChildProcessError(errno.ECHILD, "its status was read")
            self.freed = bool(self.status)
            return pid if self.status else 0, self.status

        def waitid(_kind, pid, _flags):  # the same look, with the status left in place
            if self.status is None:
                raise ChildProcessError(errno.ECHILD, "its status was read")
            return SimpleNamespace(si_pid=pid) if self.status else None

        def number(pid, sig):
            if method == "forkserver" or pid != _PID or self.freed or self.status is None:
                pytest.fail("a number was asked that may be anybody's by now")
            self.numbered.append((pid, sig))
            self.meanwhile()

        def pidfd_open(pid):
            if pid in self.unopened or pid == _PID and self.bearer is None:
                raise OSError(errno.ENOSYS, "an old kernel, too many open files, or nobody has the number")
            fd = os.dup(self.lives[pid][0])
            self.held[fd] = pid
            self.opened.append(pid)
            return fd

        def closing(fd):
            self.held.pop(fd, None)
            close(fd)

        def send(fd, sig):
            if descriptor == "takes no signal":
                raise OSError(errno.ENOSYS, "a container that refuses it")
            if platform_process_target._ready(fd):
                raise ProcessLookupError(errno.ESRCH, "it is over, whoever has its number now")
            self.asked.append((self.held[fd], sig))

        def call(which, *args):
            if descriptor == "missing":
                raise OSError(errno.ENOSYS, "an old kernel")
            assert descriptor == "libc", "this Python has the wrappers"
            return pidfd_open(args[0]) if which == platform_linux_abi._PIDFD_OPEN else send(*args[:2])

        def has_open(_pid, _link):
            if why == "it ends during the look":
                self.end()
            elif why == "its number passes on during the look":
                self.bearer = (5000, 880001)
            return why != "no private channel"

        for owner, name, value in (
                (library.Popen, "_launch", launch), (process, "_children", self.children),
                (forkserver._forkserver, "_forkserver_pid", 880001), (platform_layer, "IS_LINUX", held),
                (platform_process_target, "linux_process_stat", stat), (platform_process_target, "_has_open", has_open),
                (platform_layer, "pid_provably_gone", gone), (platform_layer, "_proc_boot_id", lambda: _BOOT),
                (os, "waitpid", waitpid), (os, "waitid", waitid), (os, "kill", number),
                *((os, name, getattr(os, name, 1)) for name in ("P_PID", "WEXITED", "WNOWAIT")),  # macOS may lack them
                (os, "pidfd_open", pidfd_open), (os, "close", closing), (signal, "pidfd_send_signal", send),
                (platform_linux_abi, "_call", call),
                *((os, name, lambda *_a: pytest.fail("a group was asked")) for name in ("killpg", "getpgid"))):
            monkeypatch.setattr(owner, name, value, raising=False)
        if descriptor in ("libc", "missing"):
            monkeypatch.delattr(os, "pidfd_open")
            monkeypatch.delattr(signal, "pidfd_send_signal")
        if why == "no forkserver known":
            monkeypatch.delattr(forkserver._forkserver, "_forkserver_pid")
        if manager is None:
            self.process = multiprocessing.get_context(method).Process(target=print, daemon=True)
            platform_layer.hold_child(self.process, SimpleNamespace(fileno=lambda: self.teller),
                                      SimpleNamespace(shutdown=self.shut.append))
        else:
            self.process = manager._process = manager._ctx.Process(target=print)
        self.process.start()

    def end(self, heir=(5000, 1), *, corpse=False):
        """The child is over and its number is the heir's; nobody has told of it yet."""
        os.write(self.lives[_PID][1], b"!")
        self.bearer, self.corpse = self.bearer if corpse else heir, corpse
        if self.method != "forkserver":
            self.close_pipe()  # the child itself had the other end

    def tell(self, code):
        from multiprocessing import forkserver

        forkserver.write_signed(self.teller, code)

    def close_pipe(self):
        """Nobody is left who could write there: also what a lost forkserver leaves behind."""
        os.close(self.teller)
        self.teller = None

    def forget(self):
        """Drop the Process, as a pool does. Its finalizer closes the descriptor through ``closing`` above."""
        self.process = None
        self.children.clear()

    def release(self):
        self.forget()
        for fd in filter(None, (self.told, self.teller, *itertools.chain(*self.lives.values()))):
            os.close(fd)


@pytest.fixture
def launched(monkeypatch):
    worlds = []
    yield lambda *args, **how: worlds.append(_Launched(monkeypatch, *args, **how)) or worlds[-1]
    for world in worlds:
        world.release()


def _asks(world, *, reached):
    """``kill`` of a child that a signal can reach is quiet; of any other it says that the child was only asked. Panic
    ends with this very call: whatever was lost by then, it looks at no number."""
    world.looks.clear()
    with contextlib.nullcontext() if reached else pytest.raises(OSError):
        world.process.kill()
    assert world.looks == []


def test_the_pool_holds_its_worker_from_the_launch_by_the_workers_own_end_of_the_channel(monkeypatch):
    from supervisor import worker_process

    done = []

    class Process(SimpleNamespace):
        def start(self):
            done.append("started")

        def __setattr__(self, name, value):
            super().__setattr__(name, value)  # Panic can list this started child between any two of these
            assert "_ouroboros_stop_socket" not in vars(self) or callable(self._ouroboros_stop_request)

    monkeypatch.setattr(platform_layer, "hold_child", lambda process, witness, channel: done.append(
        (witness is process.args[6], witness.fileno() >= 0, channel)))
    proc = worker_process.spawn_worker_process(SimpleNamespace(Process=Process), 0, None, None, "/repo", "/data")
    assert done == [(True, True, proc._ouroboros_stop_socket), "started"]
    worker_process.close_worker_stop_channel(proc)


@posix_only
@pytest.mark.parametrize("why, descriptor, runs", [
    ("", "open", True), ("", "libc", True), ("", "missing", True), ("", "refused", True), ("", "takes no signal", True),
    ("another starter", "open", None), ("no private channel", "open", None), ("it ends during the look", "open", None),
    ("its number passes on during the look", "missing", None), ("no forkserver known", "open", None),
    ("no /proc", "open", None), ("nobody has the number", "open", None)])
def test_a_forkservers_child_is_asked_only_once_its_number_is_proven_its_own(launched, why, descriptor, runs):
    """The number may have passed on before it is first read here, and nobody is asked by it even when it is proven. A
    child without that proof, or without a descriptor that takes signals, is asked over its channel to end itself, and
    without that proof no birth is told for it either."""
    world, reached = launched(descriptor=descriptor, why=why), bool(runs) and descriptor in ("open", "libc")
    assert platform_layer.child_runs(world.process) is runs
    world.process.terminate()  # quiet whatever it could do
    _asks(world, reached=reached)
    assert world.asked == ([(_PID, signal.SIGTERM), (_PID, signal.SIGKILL)] if reached else [])
    assert world.shut == ([] if reached else [socket.SHUT_WR] * 2)
    assert len(world.held) == (reached or descriptor == "takes no signal"), "none of an unproven child"
    assert platform_layer.child_births(world.process) == (_LAUNCH if runs else ("", "")) and world.looks == []


@posix_only
@pytest.mark.parametrize("why, descriptor, admitted", [
    ("", "open", True), ("no private channel", "open", False), ("", "refused", False),
    ("", "takes no signal", False)])
def test_forkserver_entry_waits_for_its_own_hold(launched, why, descriptor, admitted):
    world = launched(descriptor=descriptor, why=why)
    entered = []
    with contextlib.ExitStack() as sockets:
        parent, child = map(sockets.enter_context, socket.socketpair())
        launch = platform_layer.held_child(world.process)
        launch.channel = parent
        assert launch.admit() is admitted
        parent.close()
        platform_process_target._admitted(child, entered.append, "ready")
    assert entered == ["ready"] * admitted and world.numbered == []


@posix_only
@pytest.mark.parametrize("method", ["fork", "spawn"])
@pytest.mark.parametrize("descriptor", ["open", "libc", "missing", "takes no signal"])
def test_a_child_this_process_reaps_itself_needs_no_such_proof(launched, method, descriptor):
    """Its number stays its own until its status is read here, whatever a look at that number would say. Where no
    descriptor takes a signal the number does, so a child that hangs, or never came to read its channel, still ends."""
    world, held = launched(method, descriptor=descriptor, why="another starter"), descriptor in ("open", "libc")
    assert platform_layer.child_runs(world.process) is True
    _asks(world, reached=True)
    once = [(_PID, signal.SIGKILL)]
    assert (world.asked, world.numbered, world.shut) == ((once, [], []) if held else ([], once, []))
    world.end()
    world.status = int(signal.SIGKILL)
    assert platform_layer.child_runs(world.process) is False and not world.process.is_alive()
    _asks(world, reached=True)
    assert world.asked + world.numbered == once and world.process.exitcode == -signal.SIGKILL


@posix_only
@pytest.mark.parametrize("observed", [(_LAUNCH[0], False), (_LAUNCH[0], None), ("another", True), (None, None)])
def test_direct_child_delivery_needs_live_launch_evidence_for_interruption(launched, monkeypatch, observed):
    world = launched("spawn", descriptor="missing")
    looks = []
    monkeypatch.setattr(process_identity, "observe_process", lambda pid: looks.append(pid) or observed)
    with platform_layer.capture_tree_signals({_CHILD}) as unrelated:
        world.process.kill()
    assert not looks and unrelated == {_CHILD: {}}
    with platform_layer.capture_tree_signals({_PID}) as delivered:
        world.process.kill()
    assert looks == [_PID] and delivered == {_PID: {}}
    assert world.numbered == [(_PID, signal.SIGKILL)] * 2


@posix_only
@pytest.mark.parametrize("error", [errno.ESRCH, errno.EPERM, errno.EIO])
def test_direct_child_stop_preserves_refusal_and_absence(launched, monkeypatch, error):
    world = launched("spawn", descriptor="missing")

    def refused(pid, sig):
        assert pid == _PID and sig == signal.SIGKILL
        raise OSError(error, "refused")

    monkeypatch.setattr(os, "kill", refused)
    expected = PermissionError if error == errno.EPERM else OSError
    monkeypatch.setattr(process_identity, "observe_process", lambda pid: (_LAUNCH[0], True))
    with platform_layer.capture_tree_signals({_PID}) as delivered:
        with contextlib.nullcontext() if error == errno.ESRCH else pytest.raises(expected):
            world.process.kill()
    assert delivered == {_PID: {}} and not world.process._popen.sending


@posix_only
@pytest.mark.parametrize("method", ["fork", "spawn"])
@pytest.mark.parametrize("descriptor", ["open", "missing"])
def test_an_end_whose_status_another_thread_has_read_is_seen_before_that_thread_stores_it(launched, method, descriptor):
    """``waitpid`` has freed the number by then, and ``is_alive`` still says yes. The births stay those of the launch,
    whoever has the number now."""
    world = launched(method, descriptor=descriptor)
    world.end()
    world.status = None
    assert world.process.is_alive() and platform_layer.child_runs(world.process) is False
    _asks(world, reached=True)
    assert platform_layer.child_births(world.process) == _LAUNCH
    assert world.asked == world.numbered == world.shut == world.looks == []


@posix_only
@pytest.mark.parametrize("method, waitid", [("fork", True), ("spawn", True), ("spawn", False)])
def test_a_signal_to_a_direct_childs_number_and_the_reading_of_its_status_never_cross(launched, monkeypatch, method, waitid):
    """That reading frees the number, and any thread does it: whoever lists this process's children. The child ends while
    a signal to its number is on the way and another thread looks: the end is seen and the status left for the next look.
    That look reads it while another stop comes: nobody asks the number any more."""
    world, looked, read = launched(method, descriptor="missing"), [], os.waitpid
    if not waitid:
        def denied(*args):
            raise PermissionError("container refuses waitid")

        monkeypatch.setattr(os, "waitid", denied)
        assert world.process.is_alive() and not world.freed

    def another_thread_looks():
        world.end()
        world.status = int(signal.SIGKILL)
        looked.append((world.process.is_alive(), world.freed))

    def waitpid(*asked):
        answer = read(*asked)
        _asks(world, reached=True)  # the number is free by now, and nothing has stored the status yet
        return answer

    monkeypatch.setattr(os, "waitpid", waitpid)
    world.meanwhile = another_thread_looks
    _asks(world, reached=True)
    assert looked == [(True, False)] and not world.process.is_alive() and world.process.exitcode == -signal.SIGKILL
    assert world.freed and world.numbered == [(_PID, signal.SIGKILL)]


@posix_only
@pytest.mark.parametrize("panic", [True, False], ids=["active children", "manager teardown"])
def test_event_manager_is_held_even_when_reaped_during_the_stop(launched, monkeypatch, panic):
    from supervisor import workers
    from supervisor.event_observation import EventQueueManager

    manager = EventQueueManager(ctx=multiprocessing.get_context("spawn"))
    world = launched("spawn", descriptor="missing", manager=manager)
    assert multiprocessing.active_children() == [world.process]
    assert platform_layer.held_child(world.process) is not None
    monkeypatch.setattr(workers, "append_jsonl", lambda *_: None)
    monkeypatch.setattr(manager, "shutdown", lambda: None, raising=False)
    read = os.waitpid

    def exit_during_delivery():
        world.end()
        world.status = int(signal.SIGKILL)
        assert multiprocessing.active_children() == [world.process] and not world.freed

    def reap(*args):
        result = read(*args)
        assert world.freed
        platform_layer.request_process_tree_kill(world.process)  # status not yet stored, number already free
        return result

    monkeypatch.setattr(os, "waitpid", reap)
    world.meanwhile = exit_during_delivery
    if panic:
        assert platform_layer.request_process_tree_kill(world.process)["requested"]
        assert not multiprocessing.active_children()
    else:
        assert workers._end_manager(manager, "test")
    assert world.freed and world.numbered == [(_PID, signal.SIGKILL)]


@posix_only
@pytest.mark.parametrize("method", ["fork", "spawn"])
def test_an_older_look_takes_back_no_end_that_another_has_seen(launched, monkeypatch, method):
    """Of two threads that look at once, the one that was told first that the child runs goes on last."""
    world, look, told = launched(method, descriptor="missing"), os.waitid, []

    def waitid(*asked):
        answer = look(*asked)
        if not told:
            told.append(answer)
            world.end()
            world.status = None
            assert world.process.is_alive()  # the other look: its status was read, and is not stored yet
        return answer

    monkeypatch.setattr(os, "waitid", waitid)
    assert world.process.is_alive()
    _asks(world, reached=True)
    assert told == [None] and world.numbered == [] and platform_layer.child_runs(world.process) is False


@posix_only
@pytest.mark.parametrize("descriptor", ["open", "missing"])
@pytest.mark.parametrize("method", ["fork", "spawn", "forkserver"])
def test_listing_the_children_imports_nothing_and_looks_at_no_number(launched, monkeypatch, method, descriptor):
    """Panic lists them, whatever the other threads are at: an import can wait for one of them."""
    world, imported = launched(method, descriptor=descriptor), []
    real, here = builtins.__import__, threading.get_ident()

    def importing(name, *how, **more):
        if threading.get_ident() == here:
            imported.append(name)
        return real(name, *how, **more)

    world.looks.clear()
    with monkeypatch.context() as listing:
        listing.setattr(builtins, "__import__", importing)
        listed = multiprocessing.active_children()
    assert listed == [world.process] and imported == world.looks == []


@posix_only
@pytest.mark.parametrize("opens, signals, shown", [
    (False, True, True), (True, False, True), (True, True, False), (True, True, True)])
def test_a_linux_shows_on_this_very_process_whether_a_forkservers_child_can_be_held(monkeypatch, opens, signals, shown):
    """Asked before a launch. The descriptor, the signal through it and ``/proc`` are each refused somewhere."""
    asked = []

    def pidfd_open(pid):
        asked.append(pid)
        if not opens:
            raise OSError(errno.ENOSYS, "an old kernel")
        return os.open(os.devnull, os.O_RDONLY)

    def send(_held, sig):
        asked.append(sig)
        if not signals:
            raise OSError(errno.EPERM, "a container that refuses it")

    for owner, name, value in (
            (platform_layer, "IS_LINUX", True), (os, "pidfd_open", pidfd_open), (signal, "pidfd_send_signal", send),
            (platform_process_target, "proc_start_ticks", lambda _pid: 4242 * shown)):
        monkeypatch.setattr(owner, name, value, raising=False)
    assert platform_layer.can_hold_children() is (opens and signals and shown)
    assert asked == [os.getpid(), 0][:1 + opens]


@posix_only
@pytest.mark.parametrize("method, ends, told", [
    ("fork", "", True), ("spawn", "", True), ("spawn", "before", False), ("spawn", "meanwhile", False),
    ("forkserver", "", False)])
def test_a_child_nobody_holds_is_measured_only_while_its_own_end_of_the_pipe_is_open(
        launched, monkeypatch, method, ends, told):
    """macOS has no descriptor for a process. ``is_alive`` says yes throughout, for another thread has read the status
    and not stored it, and what is read by then is a stranger's birth. A forkserver frees the number unseen."""
    world, measured = launched(method, held=False), []

    def end():
        world.end()
        world.status = None

    def birth(pid):
        measured.append(pid)
        if ends == "meanwhile":
            end()
        return "whoever's birth"

    monkeypatch.setattr(platform_layer, "process_start_time", birth)
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda _pid: "whoever's kernel birth")
    if ends == "before":
        end()
    births = platform_layer.child_births(world.process)
    assert births == (("whoever's birth", "whoever's kernel birth") if told else ("", "")) and world.process.is_alive()
    assert measured == [_PID] * (told or ends == "meanwhile")


@posix_only
@pytest.mark.parametrize("descriptor", ["open", "missing"])
@pytest.mark.parametrize("bearer", [{}, {"heir": None}, {"corpse": True}], ids=["a stranger", "nobody", "its corpse"])
def test_nobody_is_asked_for_a_child_whose_end_the_forkserver_has_not_told_yet(launched, descriptor, bearer):
    """Its own descriptor shows the end. Without one its channel is shut, which reaches nobody any more, and a number
    that ``/proc`` does not show may be a hidden process's: that answer is open until the forkserver tells."""
    world, held = launched(descriptor=descriptor), descriptor == "open"
    world.end(**bearer)
    unseen = not held and bearer == {"heir": None}
    assert world.process.is_alive() and platform_layer.child_runs(world.process) is (None if unseen else False)
    _asks(world, reached=held)
    world.process.terminate()
    assert world.asked == world.looks == [] and world.shut == ([] if held else [socket.SHUT_WR] * 2)
    world.tell(-9)
    world.process.join(timeout=60)
    assert not world.process.is_alive() and world.process.exitcode == -9 and multiprocessing.active_children() == []


@posix_only
def test_an_exit_with_255_that_was_told_is_an_exit(launched):
    world = launched()
    world.tell(255)
    assert not world.process.is_alive() and world.process.exitcode == 255
    assert platform_layer.child_runs(world.process) is False


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="macOS shows a pipe without writers as readable")
@pytest.mark.parametrize("descriptor, why, hidden", [
    ("open", "", False), ("open", "", True), ("missing", "", False), ("missing", "", True),
    ("open", "no private channel", False), ("open", "no private channel", True)])
def test_a_lost_forkserver_ends_no_child(launched, descriptor, why, hidden):
    """multiprocessing takes its closed pipe for an exit with 255. Slot, work and custody hang on that answer: the child
    counts as alive while it runs, and an unproven or ``hidden`` one while anybody has its number; that ``/proc`` shows
    this process and not the child says nothing. After that 255 is all there is."""
    world, reached = launched(descriptor=descriptor, why=why), descriptor == "open" and not why
    world.hidden = hidden
    world.close_pipe()
    started = time.monotonic()
    world.process.join(timeout=0.1)
    assert time.monotonic() - started >= 0.1 and world.process.is_alive() and world.process.exitcode is None
    _asks(world, reached=reached)
    assert (world.asked, world.shut) == (([(_PID, signal.SIGKILL)], []) if reached else ([], [socket.SHUT_WR]))
    assert multiprocessing.active_children() == [world.process]
    if not reached:
        world.end(heir=None)
        assert not world.process.is_alive() and world.process.exitcode == 255  # health polls without joining
        return
    ending = threading.Timer(0.1, world.end, kwargs={"heir": None})
    ending.start()
    world.process.join(timeout=60)
    ending.join(timeout=60)
    assert not world.process.is_alive() and world.process.exitcode == 255 and multiprocessing.active_children() == []


@posix_only
def test_a_child_that_can_only_be_asked_holds_up_neither_the_next_nor_this_exit(launched, monkeypatch):
    """The library's own exit asks each daemon child to end, with nothing around it that would catch a refusal, and then
    awaits each without a limit. This child hangs: it is given up a few seconds after it was asked."""
    from multiprocessing import util

    world, after, clock = launched(descriptor="refused"), [], itertools.count(100, 10)
    other = SimpleNamespace(name="the next", daemon=True, join=lambda: after.append("awaited"),
                            _popen=SimpleNamespace(terminate=lambda: after.append("asked")))
    monkeypatch.setattr(util, "_exiting", False)
    monkeypatch.setattr(platform_process_target, "monotonic", lambda: next(clock))
    util._exit_function(_run_finalizers=lambda *_a: None, active_children=lambda: [world.process, other])
    assert after == ["asked", "awaited"] and world.asked == [] and world.shut == [socket.SHUT_WR]
    assert world.process.is_alive()


@posix_only
@pytest.mark.parametrize("state", ["runs", "ended", "unproven", "without a descriptor", "by its number"])
def test_the_delayed_stop_keeps_to_the_child_it_was_armed_for(launched, monkeypatch, state):
    """Panic's backstop fires 750 ms after its request, whoever has the number by then and whatever the pool forgot. A
    direct child's status is read by nobody once it is forgotten, so its number stays its own."""
    from supervisor import worker_process

    held, reached, armed = state in ("runs", "ended"), state in ("runs", "ended", "by its number"), []
    world = launched("spawn" if state == "by its number" else "forkserver", descriptor="missing" if state in (
        "without a descriptor", "by its number") else "open", why="no private channel" if state == "unproven" else "")
    monkeypatch.setattr(threading, "Timer", lambda *timer: SimpleNamespace(start=lambda: armed.append(timer)))
    world.process._ouroboros_stop_socket = SimpleNamespace(send=lambda _word: None)
    answer, forgotten = worker_process.request_worker_stop(world.process), weakref.ref(world.process)
    world.forget()
    gc.collect()
    assert forgotten() is None and world.asked == world.shut == world.numbered == [] and len(world.held) == held
    if state == "ended":
        world.end()
    (delay, stop), = armed
    world.looks.clear()
    stop()
    once = [(_PID, signal.SIGKILL)]
    assert delay == 0.75 and world.asked == once * (state == "runs") and world.looks == []
    assert world.numbered == once * (state == "by its number") and world.shut == [socket.SHUT_WR] * (not reached)
    native = answer["native_request"]
    assert answer["confirmation"] == "unconfirmed" and native["requested"] is reached
    assert bool(native.get("error")) is (not reached)


@posix_only
@pytest.mark.parametrize("method, descriptor, by", [
    ("forkserver", "open", "asked"), ("forkserver", "missing", ""), ("spawn", "missing", "numbered")])
def test_panic_reaches_a_worker_whose_stop_channel_is_not_attached_yet(launched, method, descriptor, by):
    """multiprocessing lists a child from its start on, and the pool attaches the channel a moment later. No number is
    looked at, and only a direct child's is asked."""
    world, once = launched(method, descriptor=descriptor), [(_PID, signal.SIGKILL)]
    world.looks.clear()
    answer = platform_layer.request_process_tree_kill(world.process)
    assert (world.asked, world.numbered, world.looks) == (once * (by == "asked"), once * (by == "numbered"), [])
    assert answer["requested"] is bool(by) and bool(answer.get("error")) is (not by)


@posix_only
@pytest.mark.parametrize("reused", [False, True])
def test_a_recorded_linux_worker_is_held_before_the_birth_and_tree_are_checked(launched, monkeypatch, reused):
    """After restart there is no Process. The recorded worker and each descendant still need a descriptor."""
    world = launched()
    walks = []

    def walk(*args):
        walks.append(True)
        if reused and len(walks) == 2:
            world.end()
        return [_CHILD, _PID], set()

    monkeypatch.setattr(platform_layer, "_tree_kill_targets", walk)
    monkeypatch.setattr(platform_layer, "process_start_time", lambda pid: _OLD_BIRTH)
    monkeypatch.setattr(platform_layer, "force_kill_pid", lambda pid: pytest.fail("raw PID"))
    monkeypatch.setattr(custody, "IS_LINUX", True)
    monkeypatch.setattr(custody, "kill_process_group_id", lambda *_: pytest.fail("a saved group was asked"))
    monkeypatch.setattr(custody, "_fingerprint_matches", lambda *_a, **_kw: True)
    monkeypatch.setattr(custody, "process_start_time", lambda pid: _OLD_BIRTH)
    assert custody.signal_recorded({"pid": _PID, "pgid": _PID, "purpose": "worker:3"}) is not reused
    assert [pid for pid, _ in world.asked] == ([] if reused else [_CHILD, _PID])
    assert world.opened == [_PID, _PID, _CHILD] and len(world.held) == 1


@posix_only
@pytest.mark.parametrize("force", [True, False])
@pytest.mark.parametrize("why, stopping, updating", [
    ("", [_CHILD, _PID], [_CHILD, _PID]), ("the root ends", [], []), ("the child ends", [_PID], []),
    ("the child cannot be opened", [_PID], []), ("the root could not be opened", [], []), ("takes no signal", [], [])])
def test_the_tree_of_a_held_child_is_asked_through_descriptors_alone(
        launched, monkeypatch, why, stopping, updating, force):
    """Whoever ends does so during the last look, and its number passes on within the same clock tick: the birth shown
    for it stays. The root is asked through the descriptor of its launch and its number is not opened again, even where
    that failed only once. ``force`` False: an update, in which one doubt spares everybody."""
    world = launched(descriptor={"the root could not be opened": "refused", "takes no signal": why}.get(why, "open"))
    world.unopened = {_CHILD} if why == "the child cannot be opened" else set()
    births, looks, left = {_PID: _OLD_BIRTH, _CHILD: _NEW_BIRTH}, [], {}

    def look(*_a):
        looks.append(why)
        if len(looks) == 2 and why.endswith("ends"):
            os.write(world.lives[_PID if why == "the root ends" else _CHILD][1], b"!")
        return [_CHILD, _PID], set()

    for name, value in {"_tree_kill_targets": look, "process_start_time": births.get, **dict.fromkeys(
            ("kill_process_group_id", "force_kill_pid"), lambda *_a, **_kw: pytest.fail("a number was asked"))}.items():
        monkeypatch.setattr(platform_layer, name, value)
    monkeypatch.setattr(platform_process_target, "seen_ended", lambda *_a: False)
    monkeypatch.setattr(platform_process_target, "_live_target", lambda *_: True)
    with platform_layer.capture_tree_signals({_PID}) as delivered:
        answer = platform_layer.kill_pid_tree(
            _PID, birth=_OLD_BIRTH, include_process_group=True, left=left, force=force,
            child=platform_layer.held_child(world.process))
    asked, launch = stopping if force else updating, [_PID] * (why != "the root could not be opened")
    assert [pid for pid, _sig in world.asked] == asked and answer is (_PID in asked)
    assert delivered[_PID] == {pid: births[pid] for pid in asked}
    assert len(looks) == 2 and left == {_CHILD: _NEW_BIRTH}
    assert world.opened == launch + [_CHILD] * (why != "the child cannot be opened")
    assert list(world.held.values()) == launch, "whatever this kill opened is closed again"


@posix_only
@pytest.mark.parametrize("below", [False, True])
def test_an_update_ends_a_worker_no_signal_can_reach_only_while_nobody_is_below_it(monkeypatch, below):
    """Its shut channel makes it end itself, beside whatever it started: with a child it runs on and is named."""
    from supervisor import workers

    world, pool = _posix_worker(monkeypatch, {_PID: 1, **({_CHILD: _PID} if below else {})})
    proc = workers.WORKERS[1].proc

    def refuse(*_a):
        raise OSError(errno.ENOSYS, "no descriptors here")

    def kill():
        world.leave(_PID)
        refuse()

    monkeypatch.setattr(os, "pidfd_open", refuse, raising=False)
    monkeypatch.setattr(platform_layer, "child_births", lambda _proc: (world.born[_PID],) * 2)
    proc._popen = type("Popen", (platform_process_target.HeldChild,), {"runs": lambda _self: _PID in world.table})()
    proc.kill = kill
    assert pool.kill_workers_for_update(result_reason="update") == ([f"worker:{_PID}"] if below else [])
    assert world.asked == [] and set(world.table) == ({_PID, _CHILD} if below else set())


@posix_only
@pytest.mark.parametrize("below", [False, True])
def test_a_stop_ends_a_hung_worker_where_no_descriptor_can_be_had_and_names_what_it_started(
        launched, monkeypatch, below):
    """Such a system gets a direct child (``spawn_worker_process``): the stop goes to its number, still its own then. A
    process below it has nothing that would name it for sure, so it is not asked and blocks the next update."""
    from supervisor import queue, worker_pool_lifecycle

    child = launched("spawn", descriptor="missing")
    world = _Posix(monkeypatch, {_PID: 1, **({_CHILD: _PID} if below else {})})
    world.born[_PID] = _LAUNCH[0]
    monkeypatch.setattr(platform_layer, "IS_LINUX", True)

    def ends():
        child.end()
        child.status = int(signal.SIGKILL)
        world.leave(_PID)

    child.meanwhile = ends
    monkeypatch.setattr(queue, "_retained_daemon_pids", lambda: set())
    monkeypatch.setattr(process_identity, "observe_process", lambda pid: (world.born.get(pid), True))
    with platform_layer.capture_tree_signals({_PID}) as delivered:
        answer = worker_pool_lifecycle.kill_worker_tree(_PID, proc=child.process, force=True)
    assert delivered == {_PID: {_PID: _LAUNCH[0]}}
    assert answer is (False if below else None) and child.numbered == [(_PID, signal.SIGKILL)] and world.asked == []
    assert worker_pool_lifecycle._LEFT_RUNNING == ({_PID: {_CHILD: world.born[_CHILD]}} if below else {})
    assert not child.process.is_alive() and child.process.exitcode == -signal.SIGKILL


@posix_only
@pytest.mark.parametrize("door", ["the scope's pass", "a set of births"])
@pytest.mark.parametrize("why, said", [
    ("", "accepted"), ("nothing holds it", "signal_failed"), ("the signal is refused", "signal_failed"),
    ("another account's", "signal_denied"), ("it ends behind the look", "gone"), ("another has the number", "gone")])
def test_on_linux_a_number_is_read_only_while_held_and_asked_only_through_that_hold(monkeypatch, door, why, said):
    """Panic's own pass is one of these doors. Whoever ends right behind the look gives its number away, within the same
    clock tick too: the signal stays with the process that was read. Where nothing holds one it is not asked, and the
    scope says so."""
    order, outcome = [], {"unverified": [], "already_gone": []}

    def pidfd_open(pid):
        if pid == os.getpid():
            return os.open(os.devnull, os.O_RDONLY)
        order.append(("held", pid))
        if why == "nothing holds it":
            raise OSError(errno.ENOSYS, "an old kernel")
        return os.open(os.devnull, os.O_RDONLY)

    def look(pid):
        order.append(("read", pid))
        return _NEW_BIRTH if why == "another has the number" else _OLD_BIRTH

    def send(held, sig):
        os.fstat(held)  # still open
        if sig == 0:  # self probe distinguishes a refusal for this target alone
            return
        order.append(("asked", sig))
        if code := {"the signal is refused": errno.ENOSYS, "another account's": errno.EPERM,
                    "it ends behind the look": errno.ESRCH}.get(why):
            raise OSError(code, why)

    for owner, name, value in (
            (platform_layer, "IS_LINUX", True), (platform_layer, "IS_WINDOWS", False),
            (platform_layer, "process_start_time", look),
            (process_scope, "_read_identities", lambda pids: {
                pid: process_scope._Identity(process_scope.IDENTITY_ALIVE, look(pid)) for pid in pids}),
            (os, "pidfd_open", pidfd_open), (signal, "pidfd_send_signal", send),
            (os, "kill", lambda *_a: pytest.fail("a number was asked"))):
        monkeypatch.setattr(owner, name, value, raising=False)
    if door == "a set of births":
        platform_layer.end_measured({_PID: _OLD_BIRTH}, force=True)
    else:
        accepted = process_scope._signal_pass({_PID: _OLD_BIRTH}, outcome, set(), graceful=False,
                                              gone_bucket="already_gone")
        assert accepted == ({_PID: _OLD_BIRTH} if said == "accepted" else {})
        assert outcome["already_gone"] == [_PID] * (said == "gone")
        assert [item["reason"] for item in outcome["unverified"]] == [said] * said.startswith("signal")
    unasked = why in ("nothing holds it", "another has the number")
    assert order == [("held", _PID), ("read", _PID), ("asked", signal.SIGKILL)][:3 - unasked]
