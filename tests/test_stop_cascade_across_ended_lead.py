"""#6726: a Stop of a lead must reach a live helper whose own lead has already ended.

Task R has a working subagent A; A's own subagent B has ended (failed, stopped by a deadline, or
answered early) while B's subagent C still runs. The queue found descendants by walking
``parent_task_id`` through the LIVE rows alone, and only R is known by ``root_task_id``: B is no
longer a live row, so the walk from C ended at B and never reached A. C went on working and
spending while the Stop reported success. The stored parent edges — the same edges the custody
cascade follows, "including bridges whose tasks have finished" — now bridge the ended lead for
the sweep and for its completion check.
"""

from __future__ import annotations

from ouroboros.task_results import write_task_result
from tests.test_ended_work_helpers import env as _env

env = _env  # the fixture by its own name: an import that reappears as a parameter is a redefinition to the linter


def _row(task_id, parent, depth):
    return {"id": task_id, "type": "task", "chat_id": 7, "root_task_id": "R",
            "parent_task_id": parent, "delegation_role": "subagent", "depth": depth}


def test_a_stop_of_the_lead_reaches_the_helper_below_an_ended_lead(env, monkeypatch):
    """R → A (live) → B (ended; its stored row and edge stay) → C (live under B). Stopping A must
    name C in the sweep and leave nothing live for the completion check: C is cancelled."""
    from supervisor.owner_stop import _settle_descendants_hard

    write_task_result(env.root, "R", "running", root_task_id="R", chat_id=7)
    write_task_result(env.root, "A", "running", root_task_id="R", parent_task_id="R", chat_id=7,
                      delegation_role="subagent")
    write_task_result(env.root, "B", "failed", reason_code="provider_failure", root_task_id="R",
                      parent_task_id="A", chat_id=7, delegation_role="subagent")
    write_task_result(env.root, "C", "running", root_task_id="R", parent_task_id="B", chat_id=7,
                      delegation_role="subagent")
    # The live maps: A runs, B has ended and left them, C runs under the ended lead B.
    env.workers.RUNNING.update({"A": {"task": _row("A", "R", 1)}, "C": {"task": _row("C", "B", 3)}})
    order = []

    def stopped(task_id, **_kwargs):  # the real custody ends the row: it leaves the live maps
        order.append(task_id)
        env.workers.RUNNING.pop(task_id, None)
        return env.q.CANCEL_CANCELLED

    monkeypatch.setattr(env.q, "cancel_task_custody", stopped)
    assert _settle_descendants_hard(env.q, "A", exclude_task_ids={"A"}) is True
    assert order == ["C"], order  # the walk through the live rows alone ends at the ended B: C is missed