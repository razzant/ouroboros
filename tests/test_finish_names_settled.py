"""A finish names my human's messages it settled (``finish_task(told=…)``), and any record that reaches one takes it.

Both directions of each rule: what a name closes and what stays open, at the finish that records it and at the records
that read it. No test calls a model or the network.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from ouroboros import memory_inventory as mi, memory_reading as reading
from ouroboros.chat_chain import format_address, row_address
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.delivery_facts import SETTLED, note_settled, settled
from tests import test_finish_silent_wake as quiet
from tests.test_chronicle_telling import CHILD, ctx_for, read_rows, say, sha, tag, tell
from tests.test_memory_fallback import _Light, _consciousness, _run, light_route
from tests.test_memory_reading_follows_delivery import _append, _finish, read
from tests.test_memory_view_room import MAIN_TASK, _install
from tests.test_memory_view_telling import span
from tests.test_owner_words_stand import fact, open_in, over, start, whole, write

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
    ({"told": ["#" + "1" * 12]}, ["#" + "1" * 12, "#" + "2" * 12]),  # without a gist nothing says what became of it
])
def test_an_empty_or_unreadable_name_closes_nothing_and_holds_no_answer(wake, args, left):
    stored = finished(wake, **args)
    assert stored["result"] == "Full answer." and not stored["read_spans"].get("told")
    assert stored["read_spans"].get("left") == left


@pytest.mark.parametrize("name,counts", [
    ("#" + "1" * 12, True), (ADDRESS.format(1, *"1" * 12), True), (" #" + "1" * 12 + "\n", True),
    ("leave #" + "1" * 12, False), ("1" * 12, False), ("row:9@2026-11-17T10:01:00+00:00#" + "1" * 12, False), ("", False), (None, False)])
def test_only_the_exact_code_or_address_of_a_held_message_names_it(name, counts):
    ctx = SimpleNamespace(_held_owner_messages=held(1, 2))
    assert settled(ctx, [name])["told"] == (["#" + "1" * 12] if counts else [])
    assert settled(ctx, None) == {"told": [], "left": ["#" + "1" * 12, "#" + "2" * 12]}
    assert settled(None, [name]) == {"told": [], "left": []}


def test_an_ending_in_plain_words_says_what_it_leaves_and_a_helpers_says_nothing(wake):
    wake.ctx.is_direct_chat, wake.ctx._held_owner_messages = False, held(1)
    text, usage, trace, bus = wake.run([{"role": "assistant", "content": "Still at it."}])
    assert quiet.emit(wake, text, usage, trace, bus=bus)[1]["read_spans"]["left"] == ["#" + "1" * 12]
    for parent, kept in (("", True), ("root0001", False)):
        ctx, usage = SimpleNamespace(_held_owner_messages=held(1), task_id="kid00001", parent_task_id=parent, task_metadata={}), {}
        note_settled(ctx, usage)
        assert (SETTLED in usage) is kept


def test_a_forced_ending_keeps_what_it_held_open(tmp_path):
    from ouroboros import loop_forced_finalization as forced
    from tests.test_delivery_forced_finalization import _forced_test_context

    _loop, registry, ctx, trace = _forced_test_context(tmp_path)
    registry._ctx._held_owner_messages = held(1)
    ctx.accumulated_usage[SETTLED] = {"told": ["#" + "1" * 12], "ended": "2026-11-17T10:00:00+00:00"}  # an earlier selection's
    forced._record_forced_finalization(ctx, trace, reason_code="round_limit", source="host_fallback", candidate=None)
    assert "told" not in ctx.accumulated_usage[SETTLED] and ctx.accumulated_usage[SETTLED]["left"] == ["#" + "1" * 12]


@pytest.mark.parametrize("fixed", [{"told"}, {"summary"}, set()], ids=["the name", "the gist", "nothing"])
def test_a_name_the_ceiling_fixed_is_not_mine(wake, monkeypatch, fixed):
    monkeypatch.setattr("ouroboros.loop_completion_schema.fixed_arguments", lambda ctx, source="", names=(): sorted(fixed & set(names)))
    stored = finished(wake, summary="Shipped it.", told=["#" + "1" * 12])
    assert stored["read_spans"].get("told") == (None if fixed else ["#" + "1" * 12])


def test_two_spellings_of_one_name_are_one_finish(wake):
    from ouroboros.tools.control_runtime import completion_request

    wake.ctx._held_owner_messages = held(1)
    asked = [completion_request(wake.ctx, {"action": "finish", "answer": "Done.", "summary": "Shipped.", "told": [name]})[0]
             for name in ("#" + "1" * 12, ADDRESS.format(1, *"1" * 12))]
    assert asked[0] == asked[1] and asked[0]["told"] == ["#" + "1" * 12]


# --- the records that reach a named message ---------------------------------------------------------------------------

def _ended(root, task, minute, *, told=(), left=(), ended=0):
    """A finish stored at ``minute`` whose work ended then, or at ``ended``."""
    row = _finish(minute, 1, task, {**reading.NOTHING, "told": tag(*told), "left": tag(*left),
                                    "ended": f"2026-11-17T10:{ended or minute}:00+00:00"},
                  wake_summary="Two things were asked; the first is done.", wake_summary_own=True)
    _append(root, row)
    return row


@pytest.mark.parametrize("kind", ["telling", "page"])
@pytest.mark.parametrize("author", ["mind", "helper"])
def test_whoever_reaches_a_named_message_takes_it(tmp_path, kind, author):
    _install(tmp_path)
    done, asked = say(tmp_path, 30, "ship it"), say(tmp_path, 31, "and paint it blue")
    finish = _ended(tmp_path, "done0001", 40, told=[done], left=[asked])
    ctx = ctx_for(tmp_path, "tell0001", meta=CHILD if author == "helper" else None)
    read_rows(ctx, 1, done, finish)
    saved = write(ctx, kind, **over(kind, done, finish))
    assert saved["ok"] and sha(done) not in open_in(tmp_path) and sha(asked) in open_in(tmp_path)
    assert fact(tmp_path, saved)["named"] == [format_address(row_address(done))]


def test_a_named_message_not_shown_to_the_writer_stays_open(tmp_path):
    _install(tmp_path)
    done, mine = say(tmp_path, 30, "ship it"), say(tmp_path, 31, "Shipping.", direction="out")
    _ended(tmp_path, "done0001", 40, told=[done])
    ctx = ctx_for(tmp_path, "tell0001")
    read_rows(ctx, 1, mine, mine)
    assert tell(ctx, text="The day.", over=[span(done, mine)])["left"]["unread"] and sha(done) in open_in(tmp_path)


def test_the_last_ending_that_held_a_message_decides_wherever_the_telling_stops(tmp_path):
    """Called done once; the work that went on held it and did not name it. A telling that ends before that second finish
    leaves it open all the same: what a writer reaches never decides what my human's message is."""
    _install(tmp_path)
    asked = say(tmp_path, 30, "ship it")
    first = _ended(tmp_path, "done0001", 40, told=[asked])
    _ended(tmp_path, "more0001", 45, left=[asked])
    ctx = ctx_for(tmp_path, "tell0001")
    read_rows(ctx, 1, asked, first)
    assert tell(ctx, text="The morning.", over=[span(asked, first)])["ok"] and sha(asked) in open_in(tmp_path)
    last = _ended(tmp_path, "last0001", 50, told=[asked])
    _ended(tmp_path, "else0001", 55)  # a later work that never held it changes nothing
    read_rows(ctx, 1, last, last, "last")
    assert tell(ctx, text="The evening.", over=[span(asked, last)])["ok"] and sha(asked) not in open_in(tmp_path)


def test_a_finish_stored_late_does_not_outweigh_a_later_ending(tmp_path):
    """Its answer was held up on the way: the work that called it done ended first, and its row stands last."""
    _install(tmp_path)
    asked = say(tmp_path, 30, "ship it")
    _ended(tmp_path, "more0001", 45, left=[asked])
    late = _ended(tmp_path, "done0001", 50, told=[asked], ended=40)
    ctx = ctx_for(tmp_path, "tell0001")
    read_rows(ctx, 1, asked, late)
    assert tell(ctx, text="The day.", over=[span(asked, late)])["ok"] and sha(asked) in open_in(tmp_path)


def test_accepting_a_helpers_offer_keeps_what_my_finish_named_closed(tmp_path):
    _install(tmp_path)
    ctx, kid = ctx_for(tmp_path, "close001"), ctx_for(tmp_path, "kid00001", meta=CHILD)
    old, mine = say(tmp_path, 29, "mind the oak"), say(tmp_path, 30, "The drawings are ready.", direction="out")
    read_rows(ctx, 1, old, mine)
    page = write(ctx, "page", covers=span(old, mine), quotes=whole(old))["node_id"]
    done = say(tmp_path, 31, "keep the north gate shut")
    finish = _ended(tmp_path, "done0001", 40, told=[done])
    read(kid, call_id="page", node_id=page)
    read_rows(kid, 1, done, finish)
    offer = tell(kid, text="More.", over=[page, span(done, finish)])["node_id"]
    read(ctx, call_id="offer", node_id=offer)
    taken = tell(ctx, text="Seen.", over=[offer], accept=[offer], reason="true")
    assert taken["ok"] and sha(done) not in open_in(tmp_path)
    assert ChronicleStore(tmp_path).get(taken["node_id"])["metadata"]["told"]["kept"]  # the page's whole quote still stands


def test_lights_page_takes_no_message_of_my_humans_named_or_not(tmp_path, monkeypatch):
    """Light is not shown the finish that names them, so its page would hold words without what became of them."""
    _install(tmp_path)
    done, mine = say(tmp_path, 30, "ship it"), say(tmp_path, 31, "Shipping " + "every crate, " * 40, direction="out")
    _ended(tmp_path, "done0001", 40, told=[done])
    _consciousness(monkeypatch, False)
    light_route(monkeypatch).window = 80_000
    _rows, _short, facts = start(tmp_path, MAIN_TASK)
    for _page in range(12):  # Light tells one stretch of one room at a time
        _run(tmp_path, _Light('{"text": "What the day held.", "quotes": []}'), trace={mi.VIEW_TRACE_KEY: facts})
        if sha(mine) not in open_in(tmp_path):
            break
    assert sha(mine) not in open_in(tmp_path) and sha(done) in open_in(tmp_path)
    assert not any((record.get("metadata") or {}).get("told", {}).get("named")
                   for record in ChronicleStore(tmp_path).records(kinds=("page",)))
