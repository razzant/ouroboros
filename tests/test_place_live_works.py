"""What a place's start lists stays fresh while it runs, and a work a place started says what it is doing.

A turn that answers people and a long work alike read the running works (``live_roots``) and hear their changes; other
works' retained focus and review sources, a helper and a place nothing confirms stay as they were.
"""
from __future__ import annotations

import json

from ouroboros.task_results import load_task_result
from tests._swarm_host import host  # noqa: F401 -- the real queue, pool and admission of one supervisor
from tests.test_note_signature import MINE, KATE, _place, _publish, _work
from tests.test_sent_acts import desk  # noqa: F401 -- one supervisor, its late bus and its mailboxes


def _roots(ctx):
    from ouroboros.tools.recent_tasks import _handle_live_roots

    return json.loads(_handle_live_roots(ctx))


def test_a_confirmed_place_reads_the_running_works_and_hears_their_changes(desk):  # noqa: F811
    """What a place's start lists stays fresh while it runs, for a turn that answers people and for a long work alike. A
    helper and a place nothing confirms get no list, and other works' retained focus and review sources stay closed."""
    from ouroboros.peer_roster import maybe_append_roster_note
    from ouroboros.tools.control_task_results import _get_task_result

    room, metadata = _place(KATE)
    work = _work(desk, "place-work", "Homepage", metadata, chat=room)
    turn = _work(desk, "place-turn", "", _place(KATE, answering=True)[1], chat=room)
    _work(desk, "private", "Sell the moth collection")
    _publish(desk)
    for ctx in (work, turn):
        assert "private" in {row["task_id"] for row in _roots(ctx)["roots"]}
        messages = []
        assert maybe_append_roster_note(ctx, messages, desk.root) is True and "Sell the moth collection" in str(messages)
        refused = _get_task_result(ctx, "private", include_focus_source=True)
        assert "TOOL_FORBIDDEN" in refused and "focus/review source" in refused
    helper = desk.teller("helper", presence_binding_authority={"binding_id": "telegram-admin"}, delegation_role="subagent", parent_task_id="place-work")
    unproven = desk.teller("torn", presence_binding_authority={}, delegation_role="root", root_task_id="torn")
    for ctx in (helper, unproven):
        assert _roots(ctx)["host_code"] == "TOOL_FORBIDDEN" and maybe_append_roster_note(ctx, [], desk.root) is False


def test_a_works_focus_line_is_its_own_wherever_it_began_and_an_answering_turn_has_none(desk):  # noqa: F811
    from ouroboros.tools.project_journal import _update_focus, may_publish_focus

    room, metadata = _place(MINE)
    metadata = {key: value for key, value in metadata.items() if key != "presence_event_identity"}  # a promoted root's record
    work = _work(desk, "place-work", "Homepage", metadata, chat=room)
    assert may_publish_focus(work) and _update_focus(work, "Waiting for the shared stand").startswith("OK: focus[place-work]")
    assert load_task_result(desk.root, "place-work")["focus"]["text"] == "Waiting for the shared stand"
    turn = _work(desk, "place-turn", "", _place(MINE, answering=True)[1], chat=room)
    torn = desk.teller("torn", presence_binding_authority={}, delegation_role="root", root_task_id="torn")
    for ctx in (turn, torn):
        assert not may_publish_focus(ctx) and "TOOL_FORBIDDEN" in _update_focus(ctx, "Answering a visitor")
