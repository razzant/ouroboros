"""#6479: a Continue must not be admitted beside a process the system did not let us stop.

When a task ends, Ouroboros stops the processes its commands left behind. The system can refuse
the signal (e.g. the process runs as another user). The task then counts as settled, and its saved
outcome names the process with reason ``signal_denied``. A Continue of the same work must not be
admitted while that process is alive and can still write to the same folder.
"""
from __future__ import annotations

import os
import pytest

from tests._budget_pause_exact_helpers import _install_queue
from tests._owner_continue_helpers import NONCE, _interrupted

PRED = "pred-1"
CHILD = "helper-1"


def test_denied_signal_process_blocks_the_continue(tmp_path, monkeypatch):
    """A task whose scope settled over a denied signal must hold the Continue while the process lives."""
    from ouroboros import process_census
    from ouroboros.task_results import write_task_result
    from supervisor.tree_census import conflicting_writers, CONTINUE_PURPOSE

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)

    # Write a task result with a process_scope outcome that names a denied-signal process.
    denied_pid = 42000
    denied_birth = "Mon Jan  1 00:00:00 2024"
    write_task_result(tmp_path, PRED, "cancelled", result="interrupted",
                      process_scope={
                          "marker_role": "task",
                          "settled": True,
                          "coverage": "marker+groups",
                          "unverified": [{"pid": denied_pid, "birth": denied_birth, "reason": "signal_denied"}],
                          "survivors": [],
                          "ended": [],
                          "already_gone": [],
                      })

    # Patch read_identities to report the denied process as still alive with the same birth.
    def alive_identity(pids, **_kw):
        return {pid: process_census._Identity(process_census.IDENTITY_ALIVE, denied_birth, pid) for pid in pids}

    monkeypatch.setattr(process_census, "read_identities", alive_identity)

    # The Continue census must now hold because of the denied-signal process.
    from supervisor import queue as queue_mod
    blockers = conflicting_writers(queue_mod, PRED, drive_root=tmp_path, purpose=CONTINUE_PURPOSE)
    denied_blockers = [b for b in blockers if b.get("kind") == "owned_process" and b.get("pid") == denied_pid]
    assert denied_blockers, f"expected a denied-process blocker, got: {blockers}"
    assert denied_blockers[0]["task_id"] == PRED


def test_denied_signal_process_gone_does_not_block(tmp_path, monkeypatch):
    """Once the denied process is gone (or its pid belongs to another), the Continue is not held by it."""
    from ouroboros import process_census
    from ouroboros.task_results import write_task_result
    from supervisor.tree_census import conflicting_writers, CONTINUE_PURPOSE

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)

    denied_pid = 42001
    denied_birth = "Mon Jan  1 00:00:00 2024"
    write_task_result(tmp_path, PRED, "cancelled", result="interrupted",
                      process_scope={
                          "marker_role": "task",
                          "settled": True,
                          "coverage": "marker+groups",
                          "unverified": [{"pid": denied_pid, "birth": denied_birth, "reason": "signal_denied"}],
                          "survivors": [],
                          "ended": [],
                          "already_gone": [],
                      })

    # Patch read_identities to report the denied process as absent (gone).
    def absent_identity(pids, **_kw):
        return {pid: process_census._Identity(process_census.IDENTITY_ABSENT, "", pid) for pid in pids}

    monkeypatch.setattr(process_census, "read_identities", absent_identity)

    from supervisor import queue as queue_mod
    blockers = conflicting_writers(queue_mod, PRED, drive_root=tmp_path, purpose=CONTINUE_PURPOSE)
    denied_blockers = [b for b in blockers if b.get("kind") == "owned_process" and b.get("pid") == denied_pid]
    assert not denied_blockers, f"expected no denied-process blocker, got: {denied_blockers}"


def test_denied_signal_pid_reused_does_not_block(tmp_path, monkeypatch):
    """If the pid now belongs to a different process (different birth), it is not held."""
    from ouroboros import process_census
    from ouroboros.task_results import write_task_result
    from supervisor.tree_census import conflicting_writers, CONTINUE_PURPOSE

    _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)

    denied_pid = 42002
    denied_birth = "Mon Jan  1 00:00:00 2024"
    different_birth = "Tue Feb  2 00:00:00 2025"
    write_task_result(tmp_path, PRED, "cancelled", result="interrupted",
                      process_scope={
                          "marker_role": "task",
                          "settled": True,
                          "coverage": "marker+groups",
                          "unverified": [{"pid": denied_pid, "birth": denied_birth, "reason": "signal_denied"}],
                          "survivors": [],
                          "ended": [],
                          "already_gone": [],
                      })

    # Patch read_identities to report a different process at the same pid.
    def reused_identity(pids, **_kw):
        return {pid: process_census._Identity(process_census.IDENTITY_ALIVE, different_birth, pid) for pid in pids}

    monkeypatch.setattr(process_census, "read_identities", reused_identity)

    from supervisor import queue as queue_mod
    blockers = conflicting_writers(queue_mod, PRED, drive_root=tmp_path, purpose=CONTINUE_PURPOSE)
    denied_blockers = [b for b in blockers if b.get("kind") == "owned_process" and b.get("pid") == denied_pid]
    assert not denied_blockers, f"expected no denied-process blocker for reused pid, got: {denied_blockers}"
