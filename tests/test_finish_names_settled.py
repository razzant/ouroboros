"""A finish names my human's messages it settled (``finish_task(told=…)``), and whoever later tells that work takes them.

Both directions of each rule: what a name closes and what stays open, at the finish that records it and at the records
that read it. No test calls a model or the network.
"""
from __future__ import annotations

import pytest

from ouroboros import memory_reading as reading, memory_view as mv
from ouroboros.chat_chain import format_address, row_address
from ouroboros.delivery_facts import settled
from ouroboros.task_results import STATUS_COMPLETED, write_task_result
from tests import test_finish_silent_wake as quiet
from tests.test_chronicle_telling import CHILD, ctx_for, read_rows, say, sha, tag, tell
from tests.test_memory_reading_follows_delivery import _append, _ctx, _finish
from tests.test_memory_view_room import MAIN_TASK, _install, _view
from tests.test_memory_view_telling import span
from tests.test_owner_words_stand import fact, open_in, over, write

wake = quiet.wake
_no_post_task_model = quiet._no_post_task_model
ADDRESS = "row:1@2026-11-17T10:0{}:00+00:00#" + "{}" * 12


def held(*digits):
    return {ADDRESS.format(n, *str(n) * 12): {"text": f"ask {n}"} for n in digits}


# --- the finish ----------------------------------------------------------------------------------------------------

def finished(wake, **args):
    wake.ctx.is_direct_chat, wake.ctx._held_owner_messages = False, held(1, 2)
    text, usage, trace, bus = wake.run([quiet.finish("Full answer.", **args)])
    return quiet.emit(wake, text, usage, trace, bus=bus)[1]


@pytest.mark.parametrize("name", ["#" + "1" * 12, ADDRESS.format(1, *"1" * 12)], ids=["code", "address"])
def test_a_finish_keeps_what_it_named_and_what_it_left(wake, name):
    stored = finished(wake, summary="Shipped it.", told=[name, "#" + "9" * 12])  # the last names nothing this run held
    assert (stored["read_spans"]["told"], stored["read_spans"]["left"]) == (["#" + "1" * 12], ["#" + "2" * 12])
    assert stored["result"] == "Full answer."


@pytest.mark.parametrize("args,left", [
    ({"summary": "Shipped it."}, ["#" + "1" * 12, "#" + "2" * 12]),  # named nothing: an ordinary finish, never held for it
    ({"summary": "Shipped it.", "told": "everything"}, ["#" + "1" * 12, "#" + "2" * 12]),  # no list names nothing
    ({"told": ["#" + "1" * 12]}, None),  # without a gist nothing says what became of it
])
def test_an_empty_or_unreadable_name_closes_nothing_and_holds_no_answer(wake, args, left):
    stored = finished(wake, **args)
    assert stored["result"] == "Full answer." and not stored["read_spans"].get("told")
    assert stored["read_spans"].get("left") == left


def test_only_a_held_message_can_be_named():
    assert settled(None, ["#" + "1" * 12]) == {"told": [], "left": []}
    assert settled(held(3), None) == {"told": [], "left": ["#" + "3" * 12]}


# --- the records that tell the work -----------------------------------------------------------------------------------

def _ended(root, task, minute, *, told=(), left=(), gist="Two things were asked; the first is done."):
    write_task_result(root, task, STATUS_COMPLETED, result="Done.",
                      read_spans={**reading.NOTHING, "told": tag(*told), "left": tag(*left)})
    row = _finish(minute, 1, task, wake_summary=gist, wake_summary_own=True,
                  terminal_time={"attempt": {"task_id": task, "task_attempt": 1}})
    _append(root, row)
    return row


@pytest.mark.parametrize("kind", ["telling", "page"])
@pytest.mark.parametrize("author", ["mind", "helper"])
def test_whoever_tells_a_finished_work_takes_the_messages_it_named(tmp_path, kind, author):
    _install(tmp_path)
    done, asked = say(tmp_path, 30, "ship it"), say(tmp_path, 31, "and paint it blue")
    finish = _ended(tmp_path, "done0001", 40, told=[done], left=[asked])
    ctx = ctx_for(tmp_path, "tell0001", meta=CHILD if author == "helper" else None)
    read_rows(ctx, 1, done, finish)
    saved = write(ctx, kind, **over(kind, done, finish))
    assert saved["ok"] and sha(asked) in open_in(tmp_path)
    assert fact(tmp_path, saved)["named"] == [format_address(row_address(done))]
    if not (kind == "telling" and author == "helper"):  # a helper's telling is an offer or a draft that acts by its own rule
        assert sha(done) not in open_in(tmp_path)


def test_a_work_that_named_nothing_leaves_every_message_open(tmp_path):
    _install(tmp_path)
    asked = say(tmp_path, 30, "ship it")
    finish = _ended(tmp_path, "done0001", 40, left=[asked])
    ctx = ctx_for(tmp_path, "tell0001")
    read_rows(ctx, 1, asked, finish)
    assert tell(ctx, text="The day.", over=[span(asked, finish)])["ok"] and sha(asked) in open_in(tmp_path)


@pytest.mark.parametrize("later,closes", [("left", False), ("told", True), ("not held", True)])
def test_the_later_ending_that_held_a_message_decides(tmp_path, later, closes):
    """A first finish called it done; the work that went on held the same message: unnamed there, it is open again."""
    _install(tmp_path)
    asked = say(tmp_path, 30, "ship it")
    _ended(tmp_path, "done0001", 40, told=[asked])
    last = _ended(tmp_path, "more0001", 45, **{"left": [asked]} if later == "left" else {"told": [asked]} if later == "told" else {})
    ctx = ctx_for(tmp_path, "tell0001")
    read_rows(ctx, 1, asked, last)
    assert tell(ctx, text="The day.", over=[span(asked, last)])["ok"]
    assert (sha(asked) not in open_in(tmp_path)) is closes


@pytest.mark.parametrize("named", [True, False])
def test_a_writer_shown_only_the_gist_takes_what_that_finish_named(tmp_path, named):
    """The message itself was never shown whole: the gist that says what became of it carries it, as it carries a reply."""
    _install(tmp_path)
    asked = say(tmp_path, 30, "ship it")
    gist = "Shipped, as they asked."
    reply = say(tmp_path, 31, "Shipped: " + "every crate by row and by shelf, " * 12, direction="out",
                task_id="done0001", root_task_id="done0001", reply_attempt=1)
    finish = _ended(tmp_path, "done0001", 40, gist=gist, **{"told" if named else "left": [asked]})
    snapshot, _whole = _view(tmp_path, MAIN_TASK)
    form = ("F2", ("work:done0001:final",)), ("F7", (format_address(row_address(asked)),))  # the work's line, his address
    drawn = mv.render_room(snapshot, mv.FloorLevel(form))
    assert gist in drawn and "ship it" not in drawn
    ctx = ctx_for(tmp_path, "gist0001")
    ctx.context_fit_plan, ctx.active_context_mode = _ctx(snapshot, list(form)).context_fit_plan, "max"
    reading.note_view(ctx, None, [{"role": "system", "content": drawn}])
    saved = tell(ctx, text="It is shipped.", over=[span(asked, finish)], room_id="1")
    assert saved["ok"] and sha(reply) not in open_in(tmp_path)
    assert (sha(asked) not in open_in(tmp_path)) is named
    assert saved["through_gist"]["count"] == (3 if named else 2)
