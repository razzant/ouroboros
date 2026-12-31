"""What a place's start lists stays fresh while it runs, and a work a place started says what it is doing.

A turn that answers people and a long work alike read the running works (``live_roots``) and hear their changes; other
works' retained focus and review sources, a helper and a place nothing confirms stay as they were.
"""
from __future__ import annotations

import json

import pytest

from ouroboros.peer_roster import maybe_append_roster_note
from ouroboros.task_results import load_task_result
from ouroboros.tools.project_journal import _update_focus, may_publish_focus
from tests import _note_writers as door
from tests._note_writers import KATE, MINE
from tests._swarm_host import host  # noqa: F401 -- the real queue, pool and admission of one supervisor
from tests.test_sent_acts import desk  # noqa: F401 -- one supervisor, its late bus and its mailboxes


@pytest.fixture(autouse=True)
def _doors(monkeypatch):
    door.quiet(monkeypatch)


def _publish():
    from supervisor.queue_snapshot import persist_queue_snapshot

    persist_queue_snapshot(reason="test")


def _roots(ctx):
    from ouroboros.tools.recent_tasks import _handle_live_roots

    return json.loads(_handle_live_roots(ctx))


def test_a_confirmed_place_reads_the_running_works_and_hears_their_changes(desk):  # noqa: F811
    from ouroboros.tools.control_task_results import _get_task_result

    door.place(desk.root)
    turn = door.place_turn(desk, KATE)
    work = door.started(desk, turn)
    private = door.started(desk, door.owner_turn(desk), "Sell the moth collection")
    child = door.helper(desk, work)
    _publish()
    heard = {ctx.task_id: [] for ctx in (work, turn)}
    for ctx in (work, turn):
        assert private.task_id in {row["task_id"] for row in _roots(ctx)["roots"]}
        assert maybe_append_roster_note(ctx, heard[ctx.task_id], desk.root) is True and "Sell the moth collection" in str(heard[ctx.task_id])
        assert maybe_append_roster_note(ctx, heard[ctx.task_id], desk.root) is False, "nothing changed, nothing is said"
        refused = _get_task_result(ctx, private.task_id, include_focus_source=True)
        assert "TOOL_FORBIDDEN" in refused and "focus/review source" in refused
    fresh = door.started(desk, door.owner_turn(desk), "Watch the shared stand")
    _publish()
    for ctx in (work, turn):
        assert maybe_append_roster_note(ctx, heard[ctx.task_id], desk.root) is True
        assert fresh.task_id in str(heard[ctx.task_id][-1]) and "Watch the shared stand" in str(heard[ctx.task_id][-1])
    unproven = desk.teller("torn", presence_binding_authority={}, delegation_role="root", root_task_id="torn")
    for ctx in (child, unproven):
        assert _roots(ctx)["host_code"] == "TOOL_FORBIDDEN" and maybe_append_roster_note(ctx, [], desk.root) is False


def test_a_works_focus_line_is_its_own_wherever_it_began_and_an_answering_turn_has_none(desk):  # noqa: F811
    door.place(desk.root)
    turn = door.place_turn(desk, MINE)
    work = door.started(desk, turn)
    assert may_publish_focus(work) and _update_focus(work, "Waiting for the shared stand").startswith(f"OK: focus[{work.task_id}]")
    assert load_task_result(desk.root, work.task_id)["focus"]["text"] == "Waiting for the shared stand"
    torn = desk.teller("torn", presence_binding_authority={}, delegation_role="root", root_task_id="torn")
    for ctx in (turn, door.helper(desk, work), torn):
        assert not may_publish_focus(ctx) and "TOOL_FORBIDDEN" in _update_focus(ctx, "Answering a visitor")
