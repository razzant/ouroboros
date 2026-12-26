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
from ouroboros.delivery_facts import SETTLED, settled
from tests import test_finish_silent_wake as quiet
from tests.test_chronicle_telling import CHILD, ctx_for, read_rows, say, sha, tag, tell
from tests.test_forced_completion_request import at_limit, native  # noqa: F401 -- "at_limit" is a fixture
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
def test_a_finish_keeps_what_it_named(wake, name):
    stored = finished(wake, summary="Shipped it.", told=[name, "#" + "9" * 12])  # the last names nothing this run held
    assert stored["read_spans"]["told"] == ["#" + "1" * 12] and stored["result"] == "Full answer."


@pytest.mark.parametrize("args", [
    {"summary": "Shipped it."},  # named nothing: an ordinary finish, never held for it
    {"summary": "Shipped it.", "told": "everything"},  # no list names nothing
    {"told": ["#" + "1" * 12]},  # without a gist nothing says what became of it
    {"action": "stop", "rationale": "The budget ends.", "summary": "Half is done.", "told": ["#" + "1" * 12]},  # it can go on
], ids=["no name", "no list", "no gist", "a stop"])
def test_an_ending_that_names_nothing_closes_nothing_and_holds_no_answer(wake, args):
    stored = finished(wake, **args)
    assert stored["result"] == "Full answer." and "told" not in stored["read_spans"]


@pytest.mark.parametrize("name,counts", [
    ("#" + "1" * 12, True), (ADDRESS.format(1, *"1" * 12), True), (" #" + "1" * 12 + "\n", True),
    ("leave #" + "1" * 12, False), ("1" * 12, False), ("row:9@2026-11-17T10:01:00+00:00#" + "1" * 12, False), ("", False), (None, False)])
def test_only_the_exact_code_or_address_of_a_held_message_names_it(name, counts):
    assert settled(SimpleNamespace(_held_owner_messages=held(1, 2)), [name]) == (["#" + "1" * 12] if counts else [])
    assert settled(None, None) == []


def test_a_finish_forced_by_a_limit_names_nothing(at_limit):  # noqa: F811
    """Its answer and gist go out, but my human may continue it: what it calls done can still come back."""
    at_limit.ctx.is_direct_chat, at_limit.ctx._held_owner_messages = False, held(1)
    text, usage, _trace, _bus = at_limit.run([quiet.call("chat_history", {}), native({
        "action": "finish", "answer": "Full answer.", "summary": "Shipped it.", "told": ["#" + "1" * 12]})])
    assert text.startswith("Full answer.") and usage["wake_summary"] == "Shipped it." and SETTLED not in usage


def test_a_forced_ending_drops_the_names_of_an_earlier_selection(tmp_path):
    from ouroboros import loop_forced_finalization as forced
    from tests.test_delivery_forced_finalization import _forced_test_context

    _loop, _registry, ctx, trace = _forced_test_context(tmp_path)
    ctx.accumulated_usage[SETTLED] = ["#" + "1" * 12]
    forced._record_forced_finalization(ctx, trace, reason_code="round_limit", source="host_fallback", candidate=None)
    assert SETTLED not in ctx.accumulated_usage


@pytest.mark.parametrize("fixed", [{"told"}, {"summary"}, {"action"}, set()], ids=["the name", "the gist", "the finish", "nothing"])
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

def _ended(root, task, minute, *, told=(), status="completed"):
    row = _finish(minute, 1, task, {**reading.NOTHING, **({"told": tag(*told)} if told else {})},
                  wake_summary="Two things were asked; the first is done.", wake_summary_own=True)
    row["status"] = status
    _append(root, row)
    return row


@pytest.mark.parametrize("kind", ["telling", "page"])
@pytest.mark.parametrize("author", ["mind", "helper"])
def test_whoever_reaches_a_named_message_takes_it(tmp_path, kind, author):
    _install(tmp_path)
    done, asked = say(tmp_path, 30, "ship it"), say(tmp_path, 31, "and paint it blue")
    finish = _ended(tmp_path, "done0001", 40, told=[done])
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


def test_of_a_work_that_ended_twice_the_last_ending_counts_and_another_works_silence_changes_nothing(tmp_path):
    """A Retry may leave what the first attempt called done; a work that says nothing of a message says nothing about it."""
    _install(tmp_path)
    again, done, cut = (say(tmp_path, 30 + n, text) for n, text in enumerate(("ship it", "and paint it blue", "and call him")))
    _ended(tmp_path, "twice001", 40, told=[again])
    _ended(tmp_path, "done0001", 41, told=[done])
    _ended(tmp_path, "twice001", 45)
    _ended(tmp_path, "failed01", 46, told=[cut], status="failed")  # its forced finish named it, then the provider was lost
    last = _ended(tmp_path, "else0001", 50)
    ctx = ctx_for(tmp_path, "tell0001")
    read_rows(ctx, 1, again, last)
    assert tell(ctx, text="The day.", over=[span(again, last)])["ok"]
    assert {sha(again), sha(cut)} <= set(open_in(tmp_path)) and sha(done) not in open_in(tmp_path)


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
