"""A Mermaid repair's words kept across what can interrupt them (#4927, owner choice of 5 Dec 2026).

A kept answer's repair row read across a lost worker's retries on the supervisor's own crash and dispatch rails; the
identity of one emission's fields; the words an author writes while an earlier answer is held; and diagrams beside one
whose place cannot be proved. The parser and the repair's model are fakes where a test says so
(``tests.test_mermaid_delivery._World``); the task's rows, checkpoints, queue and loop are the real ones. Every
diagram and text here is invented.
"""
from __future__ import annotations

import contextlib
import copy
import json

import pytest

from ouroboros import mermaid_check, mermaid_repair, task_store
from ouroboros import working_checkpoint as wc
from ouroboros.task_results import write_task_result
from supervisor import queue, workers
from tests._silence_reaper_support import historical_successor
from tests.test_completion_hold_observation import (
    finish,
    hold_first_delivery,
    runner,
    sha,
    turn,  # noqa: F401  (the scripted loop fixture)
)
from tests.test_main_project_consistency import admit_main
from tests.test_mermaid_delivery import _FIXED, _MENDED, _REJECTED, _REPLY, _SPOILT, _done, _fence, _rows, _World
from tests.test_mermaid_delivery import runner as node  # noqa: F401  (the shipped parser under the PATH Node)
from tests.test_mermaid_loop import (  # noqa: F401  (its fixtures)
    _resume_cold,
    _task_frame,
    _WorkerGone,
    cold,
    paused,
    world,
)
from tests.test_project_hold_recovery import worker
from tests.test_restart_saved_work import _crash
from tests.test_swarm_host_admission import host  # noqa: F401


def _holds(root) -> list:
    """The typed holds the task's checkpoint rows published (``budget_pause._publish_hold``)."""
    path = root / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [(row["task_id"], row["hold_reason"]) for row in rows if row.get("checkpoint_kind") == "budget_pause_hold"]


def _dispatch(host, monkeypatch, target):  # noqa: F811
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    workers.assign_tasks()
    [row] = sent
    assert row["id"] == target
    return row


def _receive(host, monkeypatch, row):  # noqa: F811
    """The dispatched row's start through the loop's own restore (``tests.test_mermaid_loop`` explains the rebind)."""
    from ouroboros import owner_wait

    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    start = runner(host.root, monkeypatch, task_id=row["id"])
    start.registry._ctx.task_attempt, start.registry._ctx.working_recovery = row["_attempt"], row["_working_recovery"]
    return start


@pytest.mark.parametrize("origin", ["crash", "stored_new_id"])
def test_a_retry_that_cannot_read_the_repair_row_holds_and_the_next_one_shows_its_recorded_words(
        host, monkeypatch, origin):  # noqa: F811
    """The worker that wrote the answer and its repair's done row is lost; its retry (the live same-id crash retry, or
    a stored new-id successor, which no producer mints now) restores the answer and reads that row. The store cannot
    answer the restore's one read nor its first round's: that round holds as a typed hold, nothing shown or sent, its
    frozen source not retired; that worker
    is lost too. The crash rail carries the same frozen source to the next attempt, whose restore reads the producer's
    row and delivers its corrected words, with no author call and no second repair."""
    from ouroboros import budget_pause
    from ouroboros.store import StoreBusy

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    _World(monkeypatch)
    original = copy.deepcopy(admit_main(host, tid="held"))
    _dispatch(host, monkeypatch, "held")
    write_task_result(host.root, "held", "running", task_attempt=1, started_at="2026-12-07T00:00:00Z")
    author = runner(host.root, monkeypatch, task_id="held")
    author.registry._ctx.task_attempt = 1

    def ask(ctx, _rejected, claim):  # sent and answered, then the worker ends
        claim(None)
        _done(host.root, mermaid_repair.operation_id("held", "answer", mermaid_repair.authoring_step(ctx), _REJECTED),
              {"answer": _FIXED}, task_id="held")
        raise _WorkerGone()

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    with _task_frame(author, "held"), pytest.raises(_WorkerGone):
        author.run([{"content": _REJECTED}])
    monkeypatch.setattr(mermaid_repair, "_ask", lambda *_a: pytest.fail("a second repair"))
    monkeypatch.setattr(workers, "WORKERS", {})  # the process is gone; its queue rows and records stay real
    target = "held" if origin == "crash" else "held-retry"
    if origin == "crash":
        _crash(queue, workers, monkeypatch, "held")
    else:
        workers.RUNNING.clear()
        historical_successor(original, 1, target)
    receiver = _dispatch(host, monkeypatch, target)
    assert receiver["_attempt"] == 2 and receiver["_working_recovery"]["source_task_id"] == "held"

    source, readable, reads = wc.checkpoint_path(host.root, "held", 1), task_store.handoff_row, []

    def unreadable_then_lost(root, task_id, op_id):  # the store cannot answer the restore's one read nor the first
        if op_id.startswith("mermaid:"):  # round's first; the worker ends while that round holds
            reads.append((task_id, source.exists()))
            if len(reads) <= 2:
                raise StoreBusy("the task store stayed locked", reason="locked")
            if len(reads) == 3:
                raise _WorkerGone()
        return readable(root, task_id, op_id)

    monkeypatch.setattr(budget_pause, "_HOLD_POLL_SEC", 0.01)
    monkeypatch.setattr(task_store, "handoff_row", unreadable_then_lost)
    first = _receive(host, monkeypatch, receiver)
    with _task_frame(first, target), pytest.raises(_WorkerGone):
        first.run([])
    assert (reads, first.calls) == ([("held", True)] * 3, [])  # the producer's row; its source kept
    assert _holds(host.root) == [(target, mermaid_repair.HOLD_UNREADABLE)]
    monkeypatch.setattr(task_store, "handoff_row", readable)
    _crash(queue, workers, monkeypatch, target)
    relay = host.pending[-1]["_working_recovery"]
    assert (relay["target_task_id"], relay["target_attempt"], relay["source_ref"]) \
        == (target, 3, receiver["_working_recovery"]["source_ref"])
    second = _receive(host, monkeypatch, _dispatch(host, monkeypatch, target))
    with _task_frame(second, target):
        text, _usage, trace = second.run([])
    assert (text, second.calls, trace["delivery_candidate"]["content_sha256"]) == (_FIXED, [], sha(_FIXED))
    assert not source.exists()  # retired once a restore read its row


def test_one_emissions_fields_are_keyed_by_their_names_and_words_in_order(tmp_path, monkeypatch):
    """One field keeps its established key (``operation_id``); a question and its stake are one key over the JSON list
    of their ``[name, words digest]`` pairs in order, and their one row names the fields as that list."""
    import hashlib

    from tests.test_mermaid_delivery import _ctx, _rows, _words

    stake = "Если не ответить, отчёт уйдёт без схемы маршрута."
    pairs = [[name, hashlib.sha256(text.encode("utf-8")).hexdigest()] for name, text in
             (("question", _REJECTED), ("stake", stake))]
    key = "mermaid:" + hashlib.sha256(json.dumps(["t1", "quiz:q1", pairs]).encode("utf-8")).hexdigest()[:32]
    assert mermaid_repair.emission_id("t1", "quiz:q1", {"question": _REJECTED, "stake": stake}) == key
    assert mermaid_repair.emission_id("t1", "quiz:q1", {"question": _REJECTED}) \
        == mermaid_repair.operation_id("t1", "question", "quiz:q1", _REJECTED)
    write_task_result(tmp_path, "t1", "running", root_task_id="t1")
    fake = _World(monkeypatch)
    shown = mermaid_repair.delivered_fields(_ctx(tmp_path), {"question": _REJECTED, "stake": stake}, step="quiz:q1")
    assert (shown, fake.calls, fake.checks) == ({"question": _FIXED, "stake": stake}, [[0]], [_REJECTED])
    ((op_id, row),) = _rows(tmp_path).items()
    assert (op_id, row["field"]) == (key, ["question", "stake"]) and "texts" not in row
    assert _words(tmp_path, op_id, {"question": "unread", "stake": "unread"}) == shown


@pytest.mark.parametrize("met", ["pause", "pause_while_valid", "worker_lost", "lost_as_shown"])
def test_words_written_while_an_answer_is_held_outlive_what_their_repair_meets(turn, world, cold, monkeypatch,  # noqa: F811
                                                                               request, met):
    """A first answer is held for its review; the next prose carries a rejected diagram. Before its one repair is
    sent that prose is held as written beside the retained answer, offered by its digest and saved for the next
    round (``loop._held_display``); corrected words are saved so before they are shown. My human's Pause met at that
    send's admission parks cold (pressed while a diagram that parses is checked, it finds them held and saved so
    before its rail), or the worker is lost while it waits or as the corrected words are shown: the
    resumed round's request carries the words that state holds once with both digests, nothing asks their author or
    the repair again, and a finish by that digest delivers them (as written when no correction came back)."""
    import ouroboros.loop as loop
    from ouroboros import budget_pause

    seen, first, saved = hold_first_delivery(monkeypatch), "The first answer, held for its review.", []
    kept = _FIXED if met == "lost_as_shown" else _REJECTED
    if met.startswith("pause"):
        sends = request.getfixturevalue("paused").route.sends  # the Pause closes as the rejected diagram is read
        world.verdicts = ["valid"] if met == "pause_while_valid" else world.verdicts  # nothing to correct
        with _task_frame(turn), pytest.raises(budget_pause.BudgetPauseRequested) as parked:
            turn.run([{"content": first}, {"content": _REJECTED}])
        pause = parked.value.pause
    else:
        def lost(*_a):  # what stands as the repair is sent, or as its corrected words are shown; then the worker ends
            _data, state = wc.read_working(turn.root, "author-task", 1)
            saved.append((state["working"]["boundary"], state["messages"][-2]["content"],
                          state["delivery_candidate"]["full_text"]))
            raise _WorkerGone()

        if met == "worker_lost":
            monkeypatch.setattr(mermaid_repair, "_ask", lambda _ctx, _rejected, claim: claim(None) or lost())
        else:
            real = loop._emit_round_progress
            monkeypatch.setattr(loop, "_emit_round_progress",
                                lambda content, *rest: lost() if content == _FIXED else real(content, *rest))
        with _task_frame(turn), pytest.raises(_WorkerGone):
            turn.run([{"content": first}, {"content": _REJECTED}])
        assert saved == [("post_batch", kept, first)]
        seed = budget_pause.set_budget_pause(turn.root, "author-task", {
            "state": budget_pause.STATE_PAUSING, "pause_id": "after-crash", "pause_generation": 1, "reason": "owner",
            "rail": "owner_pause", "scope": "root", "root_task_id": "author-task"})
        pause, sends = wc.complete_pause_from_working(turn.root, "author-task", seed, 1), []
    point = pause["resume_point"]
    assert (point["round_idx"], point["budget_tail"], len(turn.calls), sends) == (3, "no_tool", 2, [])
    monkeypatch.setattr(mermaid_repair, "_ask", lambda *_a: pytest.fail("a second repair"))
    _resume_cold(turn, monkeypatch, pause)
    with _task_frame(turn):
        text, _usage, _trace = turn.run([finish(answer_sha256=sha(kept))])
    words = [row["content"] for row in turn.calls[2] if row.get("role") == "assistant"]
    assert words[-1:] == [kept] and [text for text in words if text in (_REJECTED, _FIXED)] == [kept]  # one copy
    assert (f"Retained answer_sha256={sha(first)}; latest whole held response answer_sha256={sha(kept)}"
            in json.dumps(turn.calls[2], ensure_ascii=False))
    assert (text, len(turn.calls), seen) == (kept, 3, [first, kept])


@pytest.mark.parametrize("control", ["stop", "wrap_up", "deadline"])
def test_a_stop_wrap_up_or_deadline_met_while_held_words_are_checked_keeps_its_own_rail(turn, world,  # noqa: F811
                                                                                        monkeypatch, control):
    """A first answer is held for its review; the next prose's diagram parses, and as it is checked my human presses
    Stop or Wrap up, or the task's deadline passes (``loop._held_display``). The control takes the rail it takes
    without a diagram: a Stop ends the task with nothing delivered, a Wrap up or the deadline delivers the kept answer
    with no further call. Nothing is shown, repaired or sent meanwhile; the new words stand saved as held."""
    import threading
    import types

    from ouroboros import cancel_intents, owner_mailbox
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id
    from tests.test_completion_hold_observation import _shown

    seen, shown, first = hold_first_delivery(monkeypatch), _shown(monkeypatch), "The first answer, held for its review."
    turn.registry._ctx.owner_message_admission_lock = threading.Lock()  # a live agent's admission
    turn.registry._ctx.owner_message_admission_agent = types.SimpleNamespace(
        _accepting_owner_messages=True, _busy=False, _current_task_id="")
    world.verdicts, check = ["valid"], world.check

    def press(text):  # the control lands as the new words' diagram is read
        if control == "stop":
            cancel_intents.request_cancel(turn.root, "author-task",
                                          requested_stop_policy=cancel_intents.STOP_POLICY_IMMEDIATE)
        elif control == "wrap_up":
            intent = cancel_intents.request_cancel(turn.root, "author-task",
                                                   requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
            assert owner_mailbox.write_owner_message(turn.root, REASON_OWNER_REQUESTED_FINALIZATION, "author-task",
                                                     msg_id=owner_stop_control_id(intent),
                                                     kind=owner_mailbox.KIND_FINALIZE_NOW)
        else:
            turn.registry._ctx.task_metadata = {**turn.registry._ctx.task_metadata,
                                                "deadline_at": "2026-12-01T00:00:00+00:00"}
        return check(text)

    monkeypatch.setattr(mermaid_check, "check", press)
    with _task_frame(turn), (pytest.raises(ModelWaitInterrupted) if control == "stop"
                             else contextlib.nullcontext()) as ended:
        result = turn.run([{"content": first}, {"content": _REJECTED}])
    if control == "stop":
        assert ended.value.control_reason == "cancelled"
    else:
        text, usage, _trace = result
        assert (text, usage["execution_status"], usage["reason_code"]) == (first, "failed", {
            "wrap_up": REASON_OWNER_REQUESTED_FINALIZATION, "deadline": "deadline_local"}[control])
    assert (shown, world.calls, len(turn.calls), seen) == ([], [], 2, [first])
    _data, saved = wc.read_working(turn.root, "author-task", 1)
    assert (saved["working"]["boundary"], saved["messages"][-2]["content"], saved["delivery_candidate"]["full_text"]) \
        == ("post_batch", _REJECTED, first)


@pytest.mark.parametrize("met", ["first_read", "after_a_pause"])
def test_a_first_answer_whose_repair_row_cannot_be_read_is_kept_before_the_stores_error(turn, world,  # noqa: F811
                                                                                        monkeypatch, request, met):
    """The row of a first answer's diagram repair cannot be read: as its words are first checked, or as a Pause that
    closed while their diagram (which parses) was checked reads what that row left (``loop._first_display``). The
    received answer is kept and saved at its ``candidate`` boundary first, naming that row for its resume
    (``mermaid_repair.pending_locator``). What was met first keeps its rail: the Pause holds before that error (my
    human resumes it, and the row is read again), then the store's error leaves the loop with its evidence. Nothing is
    shown, repaired or sent, and no rail but that Pause's own holds it."""
    from ouroboros import budget_pause, owner_pause
    from ouroboros.store import StoreBusy
    from tests.test_completion_hold_observation import _shown

    shown, readable, reads, held = _shown(monkeypatch), task_store.handoff_row, [], []
    after = met == "after_a_pause"
    sends = request.getfixturevalue("paused").route.sends if after else []
    world.verdicts = ["valid"] if after else world.verdicts

    def unreadable(root, task_id, op_id):  # the store cannot answer this row's reads (after a Pause: its replay)
        if op_id.startswith("mermaid:"):
            reads.append(op_id)
            if met == "first_read" or len(reads) > 1:
                raise StoreBusy("the task store stayed locked", reason="locked")
        return readable(root, task_id, op_id)

    def hold_control(_ctx):  # the Pause's hold, before the unreadable row's error: my human resumes it
        if not held:
            held.append(len(reads))
            owner_pause.release_fence(turn.root, "author-task", reason="owner_resume")
        return ""

    monkeypatch.setattr(task_store, "handoff_row", unreadable)
    monkeypatch.setattr(budget_pause, "_hold_control_reason", hold_control)
    with _task_frame(turn), pytest.raises(StoreBusy):
        turn.run([{"content": _REJECTED}])
    _data, saved = wc.read_working(turn.root, "author-task", 1)
    assert (saved["working"]["boundary"], saved["delivery_candidate"]["full_text"]) == ("candidate", _REJECTED)
    locator = saved["delivery"]["_delivery_repair"]  # the row its resume reads: the very one that could not be read
    assert {**locator, "step": None} == {"task_id": "author-task", "step": None, "sha256": sha(_REJECTED)}
    assert reads == [mermaid_repair.operation_id("author-task", "answer", locator["step"], _REJECTED)] * (
        3 if after else 2)
    assert (held, shown, world.calls, sends, len(turn.calls), _holds(turn.root)) == (
        [2] if after else [], [], [], [], 1, [("author-task", "owner_pause_warm_hold")] if after else [])


def _written(turn, step, response, model=""):  # noqa: F811
    """``response`` as the model call ``step`` wrote it (on ``model``, else the writer's ``author/model``) and the send
    that carried it (``llm_observability._remember_llm_call``): the step its diagram repair belongs to."""
    def answer():
        name = model or "author/model"
        turn.registry._ctx._accumulated_usage["_last_llm_call_meta"] = {
            "llm_call_id": step, "model": name, "use_local": False, "physical_provider": "openrouter",
            "physical_model": name, "dispatch_account": "api:openrouter#r1", "processing_preference": ""}
        return response() if callable(response) else response
    return answer


@pytest.mark.parametrize("chosen", ["retained", "offered"])
def test_equal_words_written_again_while_held_are_their_own_offer_and_a_restore_corrects_only_it(
        turn, world, cold, monkeypatch, chosen):  # noqa: F811
    """The first answer's one repair leaves it as written, and it is held; its author writes the same words again, so
    the retained answer and the held offer share one digest. The worker is lost once that second emission's repair is
    recorded. The restore corrects only the offer it belongs to: the retained answer keeps its bytes and version, the
    notice names both, and a finish by either digest delivers that one, with no second repair."""
    from ouroboros import budget_pause

    seen = hold_first_delivery(monkeypatch)
    world.reply = "No correction."  # the first emission's one repair leaves the words as written

    def again():
        def ask(ctx, _rejected, claim):  # sent and answered, then the worker ends
            claim(None)
            _done(turn.root, mermaid_repair.operation_id("author-task", "answer", mermaid_repair.authoring_step(ctx),
                                                         _REJECTED), {"answer": _FIXED}, task_id="author-task")
            raise _WorkerGone()
        monkeypatch.setattr(mermaid_repair, "_ask", ask)
        return {"content": _REJECTED}

    with _task_frame(turn), pytest.raises(_WorkerGone):
        turn.run([_written(turn, "llm-1", {"content": _REJECTED}), _written(turn, "llm-2", again)])
    _data, saved = wc.read_working(turn.root, "author-task", 1)
    kept = saved["delivery_candidate"]
    assert (world.calls, seen, kept["full_text"], saved["delivery"]["_completion_held_sha256"]) == (
        [[0]], [_REJECTED], _REJECTED, sha(_REJECTED))
    seed = budget_pause.set_budget_pause(turn.root, "author-task", {
        "state": budget_pause.STATE_PAUSING, "pause_id": "after-crash", "pause_generation": 1, "reason": "owner",
        "rail": "owner_pause", "scope": "root", "root_task_id": "author-task"})
    pause = wc.complete_pause_from_working(turn.root, "author-task", seed, 1)
    monkeypatch.setattr(mermaid_repair, "_ask", lambda *_a: pytest.fail("a second repair"))
    _resume_cold(turn, monkeypatch, pause)
    words = _REJECTED if chosen == "retained" else _FIXED
    with _task_frame(turn):
        text, _usage, trace = turn.run([_written(turn, "llm-3", finish(answer_sha256=sha(words)))])
    assert (f"Retained answer_sha256={sha(_REJECTED)}; latest whole held response answer_sha256={sha(_FIXED)}"
            in json.dumps(turn.calls[2], ensure_ascii=False))
    assert (text, len(turn.calls), trace["delivery_candidate"]["content_sha256"]) == (words, 3, sha(words))
    assert trace["delivery_candidate"]["revision"] == kept["revision"] + (chosen == "offered")


@pytest.mark.parametrize("chosen", ["by_digest", "written_anew", "refused_draft", "refused_draft_alone"])
def test_only_the_shown_offer_chosen_again_keeps_its_check_and_equal_words_of_another_emission_get_their_own(
        turn, world, monkeypatch, chosen):  # noqa: F811
    """The first answer's one repair leaves it as written; shown, it is held. Its digest chooses that very offer again:
    nothing is checked or asked. The same words written out in a finish, or a finish refused for my human's new words
    and then chosen by its digest (also with no shown answer beside it), are another emission: unchecked until chosen,
    then checked as first shown and corrected once."""
    from tests.test_completion_selection import _new_input

    before, alone = [], chosen == "refused_draft_alone"

    def subject():
        return {"owner_source_sha256": turn.registry._ctx._acceptance_observation["owner_source_sha256"]}

    def refused():  # my human writes as the finish is generated: the host keeps its words as an unselected draft
        source = subject()
        _new_input(turn.registry, turn.root, "owner")
        return finish(_REJECTED, acceptance_subject=source)

    def choose():
        before.append(list(world.checks))
        world.reply = _REPLY
        return finish(_REJECTED) if chosen == "written_anew" else finish(answer_sha256=sha(_REJECTED),
                                                                         acceptance_subject=subject())

    script = [_written(turn, "llm-2", refused)] if "draft" in chosen else []
    if not alone:
        hold_first_delivery(monkeypatch)
        world.reply, script = "No correction.", [_written(turn, "llm-1", {"content": _REJECTED}), *script]
    text, _usage, _trace = turn.run([*script, _written(turn, "llm-3", choose)])
    shown, again = [] if alone else [_REJECTED], [] if chosen == "by_digest" else [_REJECTED]
    assert (text, before, world.checks, world.calls) == (
        _FIXED if again else _REJECTED, [shown], shown + again, [[0]] * len(shown + again))


@pytest.mark.parametrize("route", ["its_own", "chosen_on_another_model", "writer_unknown", "stopped_on_another_model"])
def test_a_refused_draft_chosen_later_is_corrected_only_on_the_send_that_wrote_it(turn, world,  # noqa: F811
                                                                                  monkeypatch, route):
    """A finish refused for my human's new words keeps its words as an unselected draft with the send that wrote them
    (``mermaid_repair.authoring_route``: the facts that call settled with). Chosen later by its digest, on whatever
    call, it is first checked as any new words are, and its one correction is asked under that call's step as that
    send went, never on the chooser's (the transport refuses it if that send moved: ``test_mermaid_delivery``). With
    its writer unknown (an offer an earlier build saved, or a restore without that call's facts) it is checked and goes
    as written. A Stop pressed during that check takes its rail before any of it goes."""
    import threading
    import types

    from ouroboros import cancel_intents
    from ouroboros.model_wait import ModelWaitInterrupted
    from tests.test_completion_selection import _new_input

    check, stopped = world.check, route.startswith("stopped")
    if stopped:  # a running task's frame and a live agent's admission, as a Stop reaches them
        turn.registry._ctx.owner_message_admission_lock = threading.Lock()
        turn.registry._ctx.owner_message_admission_agent = types.SimpleNamespace(
            _accepting_owner_messages=True, _busy=False, _current_task_id="")

    def stop_while_checked(text):  # my human presses Stop as the chosen draft's diagram is read
        cancel_intents.request_cancel(turn.root, "author-task",
                                      requested_stop_policy=cancel_intents.STOP_POLICY_IMMEDIATE)
        return check(text)

    def refused_at_dispatch(ctx, rejected, claim, author=None):  # the repair's wait reads the Stop before its send
        if reason := mermaid_repair._control(ctx):  # leaves (``llm_attempt.require_physical_dispatch_window``)
            raise ModelWaitInterrupted(reason)
        return world.ask(ctx, rejected, claim, author)

    def subject():
        return {"owner_source_sha256": turn.registry._ctx._acceptance_observation["owner_source_sha256"]}

    def refused():  # my human writes as the finish is generated: the host keeps its words as an unselected draft
        source = subject()
        _new_input(turn.registry, turn.root, "owner")
        return finish(_REJECTED, acceptance_subject=source)

    def choose():
        if route == "writer_unknown":
            turn.registry._ctx._completion_offered.pop("author")
        elif route == "stopped_on_another_model":
            monkeypatch.setattr(mermaid_check, "check", stop_while_checked)
            monkeypatch.setattr(mermaid_repair, "_ask", refused_at_dispatch)
        world.reply = _REPLY
        return finish(answer_sha256=sha(_REJECTED), acceptance_subject=subject())

    writer = "author/model"
    chooser = _written(turn, "llm-3", choose, model="" if route in {"its_own", "writer_unknown"} else "other/model")
    with _task_frame(turn) if stopped else contextlib.nullcontext(), \
            pytest.raises(ModelWaitInterrupted) if stopped else contextlib.nullcontext() as ended:
        result = turn.run([_written(turn, "llm-2", refused), chooser])
    rows = _rows(turn.root, "author-task")
    if route in {"its_own", "chosen_on_another_model"}:  # asked as its writer's send went, under its writer's step
        assert (result[0], world.checks, world.calls) == (_FIXED, [_REJECTED], [[0]])
        assert list(rows) == [mermaid_repair.operation_id("author-task", "answer", "llm-2", _REJECTED)]
        assert [{key: author[key] for key in ("step", "model", "provider", "physical_model", "dispatch_account")}
                for author in world.authors] == [{"step": "llm-2", "model": writer, "provider": "openrouter",
                                                  "physical_model": writer, "dispatch_account": "api:openrouter#r1"}]
    elif stopped:  # checked, then the Stop's own rail: nothing delivered, bought or recorded
        assert (ended.value.control_reason, world.checks, world.calls, rows) == ("cancelled", [_REJECTED], [], {})
    else:  # checked as written, its diagram left for the chat to show as code
        assert (result[0], world.checks, world.calls, rows) == (_REJECTED, [_REJECTED], [], {})


@pytest.mark.parametrize("stands", ["after_the_notice", "in_its_place"])
def test_my_humans_words_naming_a_held_digest_stay_verbatim_when_its_correction_is_restored(tmp_path, stands):
    """Restored held prose takes its recorded correction only in the two rows the host wrote for it: the words and its
    own notice's digest fields. My human's words naming that digest stay as written; where they stand right after the
    words, the notice quoted in them, there is no host notice: nothing is rewritten and the offer stays as it was."""
    import ouroboros.loop as loop
    from ouroboros.delivery_facts import settle_repair
    from ouroboros.loop_delivery import hold_completion_response
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace, first = {"tool_calls": [], "reasoning_notes": []}, "The first answer, held for its review."
    registry, limit = _delivery_ctx(tmp_path, trace)
    ctx, messages = registry._ctx, limit.messages
    ctx.messages, ctx._execution_trace = messages, trace
    write_task_result(tmp_path, ctx.task_id, "running", root_task_id=ctx.task_id)
    kept = loop._replace_delivery_candidate(registry, limit, trace, first, control="candidate")
    hold_completion_response(_REJECTED, registry, limit, trace, response_start=len(messages))
    said = {"role": "user", "content": f"Почему ответ {sha(_REJECTED)} ещё не выбран?"}
    if stands == "in_its_place":
        said["content"] = messages.pop()["content"] + "\n\n" + said["content"]
    messages.append(said)
    as_held, as_said = copy.deepcopy(messages), copy.deepcopy(said)
    ctx._delivery_repair = mermaid_repair.pending_locator(ctx, "llm-2", sha(_REJECTED), held=True)
    _done(tmp_path, mermaid_repair.operation_id(ctx.task_id, "answer", "llm-2", _REJECTED), {"answer": _FIXED},
          task_id=ctx.task_id)
    settle_repair(registry)
    assert (messages[-1], kept.full_text, kept.revision, ctx._delivery_repair) == (as_said, first, 1, None)
    if stands == "in_its_place":
        assert (messages, ctx._completion_held_sha256) == (as_held, sha(_REJECTED))
        return
    assert messages[:-3] == as_held[:-3] and messages[-3] == {**as_held[-3], "content": _FIXED}
    assert messages[-2]["content"] == as_held[-2]["content"].replace(sha(_REJECTED), sha(_FIXED))
    assert (f"Retained answer_sha256={sha(first)}; latest whole held response answer_sha256={sha(_FIXED)}."
            in messages[-2]["content"]) and ctx._completion_held_sha256 == sha(_FIXED)


def test_a_row_a_returned_control_appended_stays_and_the_held_words_follow_it_once(turn, world,  # noqa: F811
                                                                                    monkeypatch):
    """The held prose's repair meets a control whose handler returns after appending its own row, as a warm Pause's
    resume notice is (``owner_wait.park_owner_pause_warm``; its handler is a stand-in here): the provisional pair
    leaves where it stood, that row stays, and the words are held once after it, as before; a finish by their digest
    delivers them as written, the repair asked once."""
    import ouroboros.loop as loop
    from ouroboros.model_wait import ModelWaitInterrupted

    seen, first, resumed, asked = hold_first_delivery(monkeypatch), "The first answer, held.", "[resumed]", []

    def ask(_ctx, _rejected, _claim):
        asked.append(True)
        raise ModelWaitInterrupted("owner_pause")

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    monkeypatch.setattr(loop, "_handle_model_wait_control",
                        lambda limit_ctx, _met, **_kw: limit_ctx.messages.append({"role": "user", "content": resumed}))
    text, _usage, _trace = turn.run([{"content": first}, {"content": _REJECTED}, finish(answer_sha256=sha(_REJECTED))])
    contents = [str(row.get("content")) for row in turn.calls[2]]
    at = next(index for index, content in enumerate(contents) if resumed in content)
    assert contents.count(_REJECTED) == 1 and contents.index(_REJECTED) > at
    assert (text, seen, asked) == (_REJECTED, [first, _REJECTED], [True])


def _around(body: str, middle: str = _SPOILT, twice: bool = False) -> str:
    """Three items of one list with a diagram each (``twice``: two in the middle one): the middle one in a quote whose
    lazy line marked folded into the list that quote read, rewriting that list and the quote's text; the first and
    last of ``body``."""
    inner = _fence(middle, "  > ") + ("\n  >\n" + _fence(middle, "  > ") if twice else "")
    return ("- Первый:\n\n" + _fence(body, "  ") + "\n\n- Второй:\n\n  > - пункт\n  ленивый\n  >\n"
            + inner + "\n\n- Третий:\n\n" + _fence(body, "  ") + "\n")


def test_diagrams_around_one_whose_place_cannot_be_proved_keep_their_places(node):  # noqa: F811
    """The middle item's quote does not spell its text: its diagram is placed only where its own rows fit the text's
    lines once, outside the lines proved for the others (``nestedCode`` with marked's trace). Two identical ones fit
    twice, so neither is placed and both stay as written; that item was read whole in the list's text, so the
    diagrams before and after it keep their places and each is corrected in its own lines."""
    text = _around(_SPOILT)
    assert [row["placed"] for row in mermaid_check.check(text)] == [True, True, True]
    result = mermaid_check.repair(text, {0: _MENDED, 1: _MENDED, 2: _MENDED})
    assert (result["applied"], result["rejected"], result["text"]) == ([0, 1, 2], {}, _around(_MENDED, _MENDED))
    text = _around(_SPOILT, twice=True)
    assert [row["placed"] for row in mermaid_check.check(text)] == [True, False, False, True]
    result = mermaid_check.repair(text, {0: _MENDED, 1: _MENDED, 2: _MENDED, 3: _MENDED})
    assert (result["applied"], result["rejected"], result["text"]) == (
        [0, 3], {"1": "unplaced", "2": "unplaced"}, _around(_MENDED, _SPOILT, twice=True))
