"""Scope review R1 (Astra F1–F3, Opus C1–C3, Fable advisories) — fix batch 1, pinned in both
directions through the real ToolContext, the real plan record, the real ledger and the organ's
own delivery builders (the review substrate is the fake of ``tests/test_plan_task_tool.py``).
Pure record rules live in ``tests/test_plan_record.py``; the web panel in
``web/tests/review_plan_record.test.js``; the gateway projection in ``tests/test_plan_record_gateway.py``."""
from __future__ import annotations

import json
from dataclasses import replace
from functools import partial

import pytest

from ouroboros import owner_hurry as oh
from ouroboros import plan_record
from ouroboros.delegate_custody import custody_root
from ouroboros.review_checking import seat_dir
from ouroboros.review_records import ReviewActorRecord
from ouroboros.tools import plan_ask, plan_delivery
from tests._store_shared import seed_result
from tests.test_plan_gate import _v2
from tests.test_plan_task_tool import CLEAN, _call, _record, _reply, _slots, _user_text, _write
from tests.test_plan_task_tool import harness as _harness

harness = _harness  # noqa: F811 - pytest fixture re-export


def _content(sub, call, seat):
    return _user_text(sub.calls[call]["request"].slot_messages[seat][-1]["content"])


# ---------------------------------------------------------------- C1: a quoted object in a preamble is not the reply

def test_a_reply_behind_a_quoted_done_when_row_keeps_its_objection(harness):
    preamble = ('I re-read the bar:\n```json\n{"id": "c1", "claim": "exactly 5 slides", "support": "count them"}\n```\n'
                + _reply("Too thin.", objections=[("o1", "no story arc")]))
    harness.install({"s1": preamble, "s2": CLEAN, "s3": CLEAN})
    ctx = harness.make_ctx()
    text, result = _write(ctx, ask="council")
    assert result.meta["plan_open_objections"] == 1 and "s1 / o1" in text and "nothing holds it" in text
    s1 = next(p for p in _record(harness)["asks"][0]["participants"] if p["seat_id"] == "s1")
    assert s1["status"] == "answered" and s1["reply"]["prose"] == "Too thin." and s1["reply"]["objections"] == [{"id": "o1", "text": "no story arc"}]
    assert "📐 Plan: s1 (model not reported; requested m/a) answered — 1 objection." in harness.progress


# ---------------------------------------------------------------- F1: a $0 pre-dispatch refusal never counts as a reached reviewer


# ---------------------------------------------------------------- F2: each conversation of a seat is told every answer it lacks, once

PENDING = {"status": "pending", "raw_text": "", "operation_state": "pending_dispatch", "late_result_pending": True}
LATE = _reply("B on a1, late.", objections=[("o1", "no way back")])


def _settle(harness, ctx, request, seat, text, **usage):
    """The seat's reply to ``request`` arrives through the custody hook."""
    slot = next(s for s in harness.state["slots"] if s.slot_id == seat)
    actor = ReviewActorRecord(slot_id=seat, model=slot.model, status="ok", raw_text=text, operation_id=f"op-{seat}-late",
                              operation_state="late_settled", usage={"cost": 0.01, "resolved_model": slot.model, **usage})
    plan_ask.settle_released_reply(ctx, request=request, task_id="task-1", actor=actor, slot=slot, settled_wave={}, roster_size=3)


def _beside_next(harness, name, *, before=lambda: None, after=lambda: None):
    """The next ``plan_ask.<name>`` runs with ``before`` or ``after`` at its side: a race is placed, never waited for."""
    real = getattr(plan_ask, name)

    def once(*args, **kwargs):
        harness.monkeypatch.setattr(plan_ask, name, real)
        before()
        made = real(*args, **kwargs)
        after()
        return made

    harness.monkeypatch.setattr(plan_ask, name, once)


def _council(delivery):
    """What a delivery tells of the council, ask by ask."""
    return delivery.split("## THE COUNCIL SO FAR")[1].split("## YOUR OPEN OBJECTIONS")[0].split("### Ask ")[1:]


def _heads(council):
    return [told.split()[0] for told in council]


def _first_ask(harness, b=PENDING):
    """a1 goes to A, B and C: A and C answer at once, B as given. Returns the context and a1's request."""
    harness.state["slots"] = _slots(("A", "m/a"), ("B", "m/b"), ("C", "m/c"))
    sub = harness.install({"A": _reply("A on a1."), "B": b, "C": _reply("C on a1, in time.")})
    ctx = harness.make_ctx()
    _write(ctx, ask="council")
    return ctx, sub.calls[0]["request"]


def _ask_a(harness, ctx, answer=CLEAN):
    """The next ask goes to A alone. Returns what it is told of the council, and its request."""
    sub = harness.install({"A": answer})
    _call(ctx, ask=["A"], message="And now?")
    return _council(_content(sub, 0, "A")), sub.calls[0]["request"]


@pytest.mark.parametrize("lands", ["after_a2", "while_a2_is_prepared", "dated_before_a2", "after_a_continuation",
                                   "with_a_bare_quote", "before_rows_named_replies"])
def test_a_reply_an_answered_ask_lacked_is_told_by_the_next_one_alone(harness, lands):
    """B's reply to a1 misses the materials of a2, which A answers. a3 tells it to A, first and under its own ask; a4 does
    not again. C's, which a2 told, is never repeated, and A's own never are."""
    prose = 'B on a1, "late".' if lands == "with_a_bare_quote" else "B on a1, late."  # the bare quotes break its JSON
    ctx, first = _first_ask(harness, b="" if lands == "after_a_continuation" else PENDING)
    b_answers, told = partial(_settle, harness, ctx, first, "B", LATE.replace("B on a1, late.", prose)), []

    def ask_a(answer=CLEAN):
        told.append(_ask_a(harness, ctx, answer)[0])

    if lands == "while_a2_is_prepared":  # recorded after a2's materials were read, before a2 is stamped
        _beside_next(harness, "prepare_ask", after=b_answers)
        ask_a(_reply("A on a2."))
    elif lands == "dated_before_a2":  # B's reply has its date; its record waits for all of a2
        _beside_next(harness, "settle_ledger_seat", before=partial(ask_a, _reply("A on a2.")))
        b_answers()
    else:
        ask_a(_reply("A on a2."))
        if lands == "after_a_continuation":  # B had failed on a1 and is continued there
            stopped = _record(harness)["asks"][0]["participants"][1]
            plan_record.reopen_participant(harness.drive, "task-1", ask_id="a1", seat_id="B", supersedes=stopped["operation_id"],
                                           facts={"operation_id": "op-B-late", "operation_state": "pending_dispatch"})
        b_answers()
    a1, a2 = _record(harness)["asks"]
    if lands in ("while_a2_is_prepared", "dated_before_a2"):
        assert a1["participants"][1]["answered_at"] <= a2["ts"], "the race under test: by date, a2 had it"
    older = lands == "before_rows_named_replies"
    if older:  # an ask recorded without the names still compares dates
        def without_names(record):
            for ask in record["asks"]:
                del ask["new_replies"]
            return record

        plan_record._update_plan_record(harness.drive, "task-1", without_names)
    ask_a()
    ask_a()

    assert [_heads(council) for council in told] == [["a1"], ["a1", "a2"], ["a3"]]
    late, everything = told[1][0], "".join(section for council in told for section in council)
    assert everything.count(prose) == late.count(prose) == 1
    assert "\n- B (" in late and "o1: no way back" in late  # whole, and by its author
    assert ("withdrawn[all]" in late) == (lands == "with_a_bare_quote")  # what did not read is named
    assert everything.count("C on a1") == 1 and "A on a" not in everything
    assert [ask.get("new_replies") for ask in _record(harness)["asks"]] == [
        *([None, None, ["a1:A", "a1:B", "a1:C", "a2:A"]] if older else [[], ["a1:A", "a1:C"], ["a1:B", "a2:A"]]), ["a3:A"]]


def test_a_seat_silent_on_the_asks_between_goes_on_from_its_latest_answer(harness):
    """A is silent on a2 and on a3, which held B's late reply. Its own reply to a2 then lands: a4 goes on from a2's
    materials, which lacked B's, and a5 does not repeat it."""
    ctx, first = _first_ask(harness)
    _told, second = _ask_a(harness, ctx, PENDING)
    _settle(harness, ctx, first, "B", LATE)
    third, _request = _ask_a(harness, ctx, PENDING)
    _settle(harness, ctx, second, "A", _reply("A on a2."))
    fourth, _request = _ask_a(harness, ctx)
    fifth, _request = _ask_a(harness, ctx)
    assert [_heads(council) for council in (third, fourth, fifth)] == [["a1", "a2"], ["a1", "a2", "a3"], ["a4"]]
    assert [(council[0].count("B on a1"), council[0].count("C on a1")) for council in (third, fourth)] == [(1, 1), (1, 0)]


@pytest.mark.parametrize("late", [False, True], ids=["a2-answers-before-a3", "a2-answers-after-a3"])
def test_a_seat_back_in_its_earlier_thread_is_told_what_that_thread_lacks(harness, late):
    """A writes in T1 on a1, beside B; reads in T2 on a2, told all of a1; writes on a3, a4 and a5 in T1 again. a3 goes on
    from a1: the plan since then, B's reply and A's own words from T2. When those land after a3's answer, a4 tells them.
    Nothing is told twice."""
    writer, b = _slots(("A", "m/a", "session"), ("B", "m/b"))
    ctx, turns = harness.make_ctx(), []
    marker = seat_dir(custody_root(ctx), "task-1", "thread:plan_review:A") / "checking.json"
    for n, (access, thread, fields) in enumerate((
            ("workspace_write", "T1", {"ask": "council"}),
            ("readonly", "T2", {"ask": ["A"], "plan": "Outline first, add a title slide, then draft each slide."}),
            ("workspace_write", "T1", {"ask": ["A"]}),
            ("workspace_write", "T1", {"ask": ["A"]}),
            ("workspace_write", "T1", {"ask": ["A"]})), 1):
        harness.state["slots"] = [replace(writer, session_access=access), b]
        sub = harness.install({"B": _reply("B on a1."), "A": PENDING if late and n == 2 else {
            "raw_text": _reply(f"A on a{n}."), "usage": {
                "physical_attempt_state": "settled", "cost": 0.0, "review_thread_id": thread}}})
        (_write if n == 1 else _call)(ctx, **fields)
        request = sub.calls[0]["request"]
        turns.append((request.session_threads.get("A", ""), request.slot_session_tasks["A"]))
        if n == 1:  # the checking copy's marker alone names a writer's next thread
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"thread_id": thread}), encoding="utf-8")
        if n == 2:
            reading = request
        if late and n == 3:
            _settle(harness, ctx, reading, "A", _reply("A on a2."), review_thread_id="T2")
    said = ("A on a1.", "B on a1.", "A on a2.", "A on a3.", "A on a4.")
    assert [(thread, [words for words in said for _ in range(task.count(words))],
             "\n-Outline first, then draft each slide." in task) for thread, task in turns] == [
        ("", [], False), ("", ["A on a1.", "B on a1."], False), ("T1", ["B on a1.", *([] if late else ["A on a2."])], True),
        ("T1", ["A on a2."] if late else [], False), ("T1", [], False)]
    first, second = _council(turns[2][1])
    assert first.startswith("a1 ") and "\n- B (" in first
    own = _council(turns[3][1])[0] if late else second
    assert own.startswith("a2 ") and "\n- A, " in own and "A on a2." in own  # under its ask, told apart from a peer's


@pytest.mark.parametrize("last,goes_on_from", [
    ({"review_thread_id": "T2"}, "a1"),
    ({"slot": {"route": "api_chat"}}, "a1"),
    ({"review_thread_receipt": {"prior_thread_id": "T1"}}, "a2"),  # sent there; no receipt confirmed it
    ({}, "a2"),  # recorded before rows named where a turn went
], ids=["another-thread", "another-route", "unconfirmed", "older"])
def test_a_delivery_goes_on_from_the_last_answer_in_its_conversation(last, goes_on_from):
    """A answered a1 in T1 and a2 as given. The ask its next delivery goes on from: in T1, in a thread nobody names, and
    where no conversation is given. Were both to land only after a3's answer, a3's conversation would be told the one known
    to have gone elsewhere, and nothing where its own is not named."""
    record = {"asks": [{"ask_id": name, "participants": [{"seat_id": "A", "status": "answered", **row}]}
                       for name, row in (("a1", {"review_thread_id": "T1"}), ("a2", last))]}
    found = [plan_delivery.last_answer_row(record, "A", *conversation)[0] for conversation in (("T1",), ("",), ())]
    assert [(ask or {}).get("ask_id") for ask in found] == [goes_on_from, None if last else "a2", "a2"]
    for thread in ("T1", ""):
        a3 = {"ask_id": "a3", "new_replies": [], "participants": [
            {"seat_id": "A", "status": "answered", "review_thread_id": thread}]}
        told = plan_delivery.late_peer_replies({"asks": [*record["asks"], a3]}, "A", a3)
        assert [ask["ask_id"] for ask in told] == (["a2"] if thread and goes_on_from == "a1" else [])


def _answered(asks):
    return [f"{ask['ask_id']}:{seat['seat_id']}" for ask in asks for seat in ask["participants"] if seat["status"] == "answered"]


def test_a_long_council_tells_each_seat_all_it_lacked_and_names_each_reply_once():
    """Forty asks whose replies land one to seven asks later, out of order. The test keeps the whole materials of every ask,
    which the record never does: each seat is told what those of the ask it last answered in lacked, in the order of the
    asks. The rows name each reply once, so they grow with the replies, not with the replies times the asks."""
    record, materials = {"asks": []}, {}
    for n in range(1, 41):
        for ask in record["asks"]:
            for seat in ask["participants"]:
                if seat["lands"] == n:
                    seat["status"] = "answered"
        answered = _answered(record["asks"])
        for me in "ABC":
            anchor, _row = plan_delivery.last_answer_row(record, me)
            if anchor is not None:
                told = _answered([*plan_delivery.late_peer_replies(record, me, anchor),
                                  *plan_delivery.asks_since(record, me, anchor)])
                lacked = [reply for reply in answered if reply not in materials[anchor["ask_id"]]]
                assert [r for r in told if r.rsplit(":", 1)[1] in "ABC" and not r.endswith(me)] == [r for r in lacked if not r.endswith(me)], (n, me)
        materials[f"a{n}"] = answered
        record["asks"].append({"ask_id": f"a{n}", "new_replies": plan_delivery.new_replies(record), "participants": [
            {"seat_id": seat, "status": "pending", "lands": n + 1 + n * step % 7} for step, seat in enumerate("ABC", 2)]})
    named = [reply for ask in record["asks"] for reply in ask["new_replies"]]
    assert sorted(named) == sorted(answered)

# ---------------------------------------------------------------- Fable 8 / Grok: the delta diffs the retained text, not a blank

def test_a_repeat_participants_delta_diffs_the_retained_text_when_the_index_moved_the_prose_out(harness):
    harness.monkeypatch.setattr(plan_record, "_PLAN_RECORD_MAX_BYTES", 6_000)
    harness.state["slots"] = _slots(("s1", "m/a"))
    sub = harness.install({"s1": CLEAN})
    ctx = harness.make_ctx()
    big = "Slide five carries the argument. " * 150
    _write(ctx, plan=big + "\nEnd A.", ask="council")  # revision 1 and ask a1
    _write(ctx, plan=big + "\nEnd B.")                   # revision 2: the index is past its bound, revision 1's prose moves out
    first = _record(harness)["revisions"][0]
    assert first["plan_inline"] is False and first["plan"] == "" and first["text_ref"]["path"]
    _call(ctx, ask=["s1"], message="again")              # a2: s1 answered about revision 1, so the delta is against its retained text
    delta = _content(sub, 1, "s1").split("## THE PLAN")[1].split("The current text follows whole.")[0]
    assert "-End A." in delta and "+End B." in delta and "+Slide five carries the argument." not in delta
    # The other direction: an unreadable retained source is named, never diffed as a blank.
    _write(ctx, plan=big + "\nEnd C.")                   # revision 3: revision 2's prose moves out
    second = _record(harness)["revisions"][1]
    assert second["plan_inline"] is False

    def corrupt(record):
        record["revisions"][1]["text_ref"]["sha256"] = "0" * 64  # the retained source no longer verifies on read
        return record

    plan_record._update_plan_record(harness.drive, "task-1", corrupt)
    _call(ctx, ask=["s1"], message="once more")          # a3: s1 answered a2 about revision 2
    delta = _content(sub, 2, "s1").split("## THE PLAN")[1].split("The current text follows whole.")[0]
    assert "retained source could not be read" in delta and second["text_ref"]["path"] in delta and "```diff" not in delta


# ---------------------------------------------------------------- Fable 3 / D2: the tool's read and the gate agree on an unreadable earlier state

def test_the_tools_read_and_the_gate_agree_that_an_unreadable_earlier_state_holds(harness):
    seed_result(harness.drive, "task-1", {"task_id": "task-1", "status": "running", "plan_review_state": {"schema_version": 99}})
    harness.install({})
    ctx = harness.make_ctx()
    text, _result = _write(ctx)
    assert "HELD: this task's earlier plan-review state cannot be read" in text and "PLAN_REVIEW_STATE_INVALID" in text
    assert "Nothing holds your final answer." not in text
    assert oh.plan_gate_decision(ctx, {})["status"] == "unreadable"
    # The other direction: a readable, closed earlier state holds nothing, in the tool and at the gate alike.
    seed_result(harness.drive, "task-2", {"task_id": "task-2", "status": "running", "plan_review_state": _v2(closed=True)})
    other = harness.make_ctx(task_id="task-2")
    text, _result = _write(other)
    assert "Nothing holds your final answer." in text and oh.plan_gate_decision(other, {})["status"] == "clear"


# ---------------------------------------------------------------- A3 / Fable 9: the owner's progress line speaks typed facts
