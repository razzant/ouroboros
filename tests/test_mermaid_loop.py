"""A model's words with a rejected Mermaid diagram, through the real loop (#4927, owner choice of 5 Dec 2026).

``run_llm_loop`` with a scripted model (``tests.test_completion_hold_observation``) meets the repair where words are
first shown: a prose answer before anything holds it and a tool round's narration; a forced final's return to my
human's Reply buys none. The parser and the repair's model are fakes (``tests.test_mermaid_delivery._World``); the
task's rows, the hold, the selection, the transcript and the control rails are the loop's own. Every diagram text here
is invented.
"""
from __future__ import annotations

import contextlib
import json
import queue

import pytest

from ouroboros import mermaid_repair
from ouroboros.task_results import write_task_result
from tests.test_completion_hold_observation import _shown, act, facts, finish, hold_first_delivery, holds, sha, tool_call
from tests.test_completion_hold_observation import turn  # noqa: F401  (the scripted loop fixture)
from tests.test_finish_silent_wake import wake  # noqa: F401  (a consciousness wake's scripted loop)
from tests.test_mermaid_delivery import _FIXED, _REJECTED, _World, _attempts, _done, _rows, real_route
from tests.test_place_focus import focus  # noqa: F401  (a place's own turn)

_REAL_HELD = mermaid_repair._held  # the task's controls as the repair reads them; ``_World`` stands it aside
_REAL_ASK = mermaid_repair._ask


@pytest.fixture
def world(turn, monkeypatch):  # noqa: F811
    write_task_result(turn.root, "author-task", "running", root_task_id="author-task")
    return _World(monkeypatch)


def test_a_held_prose_answer_is_held_and_selected_by_the_words_it_shows(turn, world, monkeypatch):  # noqa: F811
    seen = hold_first_delivery(monkeypatch)
    text, _usage, _trace = turn.run([{"content": _REJECTED}, finish(answer_sha256=sha(_FIXED))])
    assert text == _FIXED and world.calls == [[0]] and set(seen) == {_FIXED}  # one repair; review sees what is shown
    assert [facts(row) for row in holds(turn.root)] == [(1, "prose", "result_review", "debt", sha(_FIXED))]
    assert f"answer_sha256={sha(_FIXED)}" in json.dumps(turn.calls[1], ensure_ascii=False)  # the notice names it


def test_new_words_written_while_an_answer_is_held_are_shown_offered_and_selected_repaired(turn, world,  # noqa: F811
                                                                                          monkeypatch):
    """A first answer is held; the next prose, written while its selection is owed, is shown as progress and offered
    by its digest (``hold_completion_response``). Its diagram is corrected once before both, so the words shown, the
    digest offered and the answer a finish selects by that digest through the real consumer are one text."""
    shown, seen = _shown(monkeypatch), hold_first_delivery(monkeypatch)
    first = "The first answer, held for its review."
    text, _usage, _trace = turn.run([{"content": first}, {"content": _REJECTED}, finish(answer_sha256=sha(_FIXED))])
    assert (text, world.calls, seen[0]) == (_FIXED, [[0]], first)
    assert _REJECTED not in shown and _FIXED in shown, shown  # what was shown is what was offered and delivered
    assert f"answer_sha256={sha(_FIXED)}" in json.dumps(turn.calls[2], ensure_ascii=False)
    assert sha(_REJECTED) not in json.dumps(turn.calls[2], ensure_ascii=False)


def test_an_answer_whose_evidence_changed_while_its_diagram_was_repaired_is_restated(turn, world,  # noqa: F811
                                                                                     monkeypatch):
    """The kept answer keeps the evidence binding of its receipt through its repair: evidence that changes while the
    repair waits holds the corrected words for a complete replacement, as it would have held the words as written."""
    import ouroboros.loop as loop

    evidence, ask = [1], world.ask
    monkeypatch.setattr(loop, "_delivery_evidence_state", lambda *_a, **_k: (evidence[-1], f"evidence-{evidence[-1]}"))

    def ask_as_evidence_changes(ctx, rejected, claim):  # a child's result lands while the repair waits
        evidence.append(2)
        return ask(ctx, rejected, claim)

    monkeypatch.setattr(mermaid_repair, "_ask", ask_as_evidence_changes)
    restated = "The answer, restated on the new evidence."
    text, _usage, trace = turn.run([{"content": _REJECTED}, finish(answer=restated)])
    assert (text, world.calls, len(turn.calls)) == (restated, [[0]], 2)
    assert any(note.startswith("Delivery evidence changed after the answer was retained")
               for note in trace["reasoning_notes"])
    assert f"retained as {sha(_FIXED)}" in json.dumps(turn.calls[1], ensure_ascii=False)  # kept, as repaired


def _met(control):
    from ouroboros.budget_pause import BudgetPauseRequested
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.usage_accounting import BudgetExceeded
    from ouroboros.usage_ledger import BillingAuthorityUnavailable, ControlAuthorityUnavailable

    return {"task_deadline": ModelWaitInterrupted("deadline"), "stop": ModelWaitInterrupted("cancelled"),
            "pause": BudgetPauseRequested({"pause_id": "p1", "rail": "root"}),
            "money": BudgetExceeded("the task's limit", root_task_id="author-task"),
            "billing_authority": BillingAuthorityUnavailable("billing unreadable", cause="read"),
            "control_authority": ControlAuthorityUnavailable("fence unreadable", cause="read")}[control]


def test_a_reply_later_answer_is_selected_as_the_words_it_shows(turn, world):  # noqa: F811
    from ouroboros.presence_authority import presence_ceiling_payload
    from tests.presence_legacy_helpers import register_legacy_completion
    from tests.test_presence_completion import _call
    from tests.test_presence_runner import _admission

    turn.registry._ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(_admission().capability_ceiling)}
    register_legacy_completion(turn.registry)
    text, _usage, _trace = turn.run([_call("message", ""), {"content": _REJECTED}])  # the next prose is the reply
    assert (text, world.calls, len(turn.calls)) == (_FIXED, [[0]], 2)  # its selection consumed the shown words


@pytest.mark.parametrize("control", ["task_deadline", "stop", "pause", "money", "billing_authority",
                                     "control_authority"])
def test_a_control_or_refusal_met_by_the_repair_keeps_the_received_answer_and_takes_its_rail(turn, world,  # noqa: F811
                                                                                            monkeypatch, control):
    import ouroboros.loop as loop
    from ouroboros import working_checkpoint

    met, asked, owners = _met(control), [], []
    rail = {"money": "budget", "billing_authority": "authority", "control_authority": "authority"}.get(control)

    def ask(_ctx, _rejected, claim):
        claim(None)  # sent; the task's control or a refusal ended its wait
        asked.append(control)
        raise met

    def owner(name):  # the loop's own handlers of money and authority refusals, as spies
        def handle(exc, _exit_ctx, **_kw):
            owners.append((name, exc))
            return f"{name} rail", {}, {}
        return handle

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    monkeypatch.setattr(loop, "_handle_budget_exceeded", owner("budget"))
    monkeypatch.setattr(loop, "_handle_authority_unavailable", owner("authority"))
    if control == "task_deadline":  # the deadline rail delivers the answer it retained, never the host's notice
        text, usage, _trace = turn.run([{"content": _REJECTED}])
        assert text == _REJECTED and (usage["execution_status"], usage["reason_code"]) == ("failed", "deadline_local")
    elif rail is None:  # Stop acts at once and Pause parks: nothing is delivered now
        with pytest.raises(type(met)):
            turn.run([{"content": _REJECTED}])
    else:  # a refusal reaches the loop's own handler, as a refused author call does
        assert turn.run([{"content": _REJECTED}])[0] == f"{rail} rail"
    if control != "task_deadline":  # the saved candidate is what a Resume sends
        _data, saved = working_checkpoint.read_working(turn.root, "author-task", 1)
        assert (saved["working"]["boundary"], saved["delivery_candidate"]["full_text"]) == ("candidate", _REJECTED)
    assert (len(turn.calls), asked, owners) == (1, [control], [(rail, met)] if rail else [])  # one send, no repeat


@pytest.mark.parametrize("control", [None, "finalize_requested"])
def test_the_tasks_own_controls_decide_before_the_repair_whether_it_is_asked(turn, world, monkeypatch,  # noqa: F811
                                                                             control):
    from ouroboros import model_wait

    monkeypatch.setattr(mermaid_repair, "_held", _REAL_HELD)
    monkeypatch.setattr(model_wait, "owner_control_reason", lambda: control)  # Wrap up asks for the answer now
    text, _usage, _trace = turn.run([{"content": _REJECTED}])
    assert (text, world.calls) == ((_FIXED, [[0]]) if control is None else (_REJECTED, []))


def test_a_tool_rounds_narration_is_shown_repaired_and_its_transcript_keeps_the_words(turn, world,  # noqa: F811
                                                                                     monkeypatch):
    shown = _shown(monkeypatch)
    turn.registry.override_handler("chat_history", lambda _ctx, **_kw: "read result")
    narrated = {"role": "assistant", "content": _REJECTED, "tool_calls": [tool_call("chat_history", "read")]}
    text, _usage, _trace = turn.run([narrated, {"content": "Готово."}])
    assert text == "Готово." and shown == [_FIXED] and world.calls == [[0]]
    assert [row["content"] for row in turn.calls[1] if row.get("role") == "assistant"] == [_REJECTED]


@pytest.mark.parametrize("unreadable", ["its_row", "its_result", "its_row_as_a_stop_closes"])
def test_a_tool_rounds_narration_whose_repair_row_is_unreadable_shows_nothing_and_its_batch_runs(
        turn, world, monkeypatch, unreadable):  # noqa: F811
    """A round's narration is an optional showing. When its repair's row cannot be read, or a bought repair's result
    can be neither recorded nor read back, no undetermined words are shown: the transcript keeps them as written and
    the batch runs through its own checks, the task going on (``loop_messages._round_words``). A Stop that closed
    meanwhile still takes its rail before the batch: it closes NOT STARTED and nothing runs or is shown."""
    from ouroboros import task_store
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.store import StoreBusy

    shown, ran, controls = _shown(monkeypatch), [], []
    readable, patch = task_store.handoff_row, task_store.patch_handoff

    def busy(root, task_id, op_id):  # the repair's row cannot be read (after the claim, for ``its_result``)
        if op_id.startswith("mermaid:") and (unreadable != "its_result" or world.calls):
            if unreadable == "its_row_as_a_stop_closes":
                controls.append("cancelled")  # my human's Stop lands while the store is locked
            raise StoreBusy("the task store stayed locked", reason="locked")
        return readable(root, task_id, op_id)

    def unrecorded(root, task_id, kind, op_id, mutator):  # the bought result's own write is refused
        if op_id.startswith("mermaid:") and world.calls:
            raise StoreBusy("the task store stayed locked", reason="locked")
        return patch(root, task_id, kind, op_id, mutator)

    monkeypatch.setattr(task_store, "handoff_row", busy)
    monkeypatch.setattr(task_store, "patch_handoff", unrecorded)
    monkeypatch.setattr(mermaid_repair, "_control", lambda _ctx: controls[0] if controls else "")
    turn.registry.override_handler("chat_history", lambda _ctx, **_kw: ran.append("read") or "read result")
    narrated = {"role": "assistant", "content": _REJECTED, "tool_calls": [tool_call("chat_history", "read")]}
    if unreadable == "its_row_as_a_stop_closes":
        with pytest.raises(ModelWaitInterrupted) as stopped:
            turn.run([narrated])
        assert (stopped.value.control_reason, shown, ran, world.calls, len(turn.calls)) == (
            "cancelled", [], [], [], 1)
        return
    text, _usage, _trace = turn.run([narrated, {"content": "Готово."}])
    bought = [[0]] if unreadable == "its_result" else []  # its one repair was asked; its result has no place
    assert (text, shown, ran, world.calls) == ("Готово.", [], ["read"], bought)
    assert [row["content"] for row in turn.calls[1] if row.get("role") == "assistant"] == [_REJECTED]


@contextlib.contextmanager
def _task_frame(turn, task_id="author-task"):  # noqa: F811
    """What a worker binds around the loop: the task's usage scope and its ``TaskModelWait``."""
    from ouroboros import model_wait
    from ouroboros.usage_accounting import usage_scope
    from ouroboros.usage_origin import UsageScope

    with usage_scope(UsageScope(drive_root=turn.root, task_id=task_id, root_task_id=task_id)), \
            model_wait.task_model_wait_scope(task={"id": task_id, "root_task_id": task_id},
                                             drive_root=turn.root, event_queue=None, worker_slot_held=True) as owner:
        owner.tool_context = turn.registry._ctx
        yield owner


@pytest.fixture
def paused(turn, world, monkeypatch):  # noqa: F811
    """A tool round's narration whose one repair meets my human's Pause: the tree's fence closes after the repair's
    own controls read open, so its real send meets the fence at its admission, before any reservation
    (``llm_attempt.require_physical_dispatch_window``): nothing is reserved, claimed or sent."""
    import types

    from ouroboros import budget_pause, mermaid_check, owner_pause
    from tests._budget_pause_exact_helpers import _fast_hold

    state = types.SimpleNamespace(route=real_route(monkeypatch, turn.root), ran=[], shown=_shown(monkeypatch),
                                  checks=0)
    monkeypatch.setattr(mermaid_repair, "_ask", _REAL_ASK)
    monkeypatch.setattr(mermaid_repair, "_held", _REAL_HELD)
    check = world.check

    def check_then_pause(text):  # my human presses Pause once, as the first rejected diagram is read
        state.checks += 1
        if state.checks == 1:
            owner_pause.install_fence(turn.root, "author-task", request_id="pause")
        return check(text)

    monkeypatch.setattr(mermaid_check, "check", check_then_pause)
    turn.registry.override_handler("chat_history", lambda _ctx, **_kw: state.ran.append("read") or "read result")
    _fast_hold(monkeypatch, budget_pause)
    state.narrated = {"role": "assistant", "content": _REJECTED, "tool_calls": [tool_call("chat_history", "read")]}
    return state


def _not_started(request, call_id="read"):
    """A request's own result for ``call_id``, and whether it says the batch never entered it, never unknown."""
    text = next(row["content"] for row in request if row.get("role") == "tool" and row["tool_call_id"] == call_id)
    return "NOT STARTED" in text and "unknown" not in text.lower()


def test_a_pause_met_by_a_narrations_repair_shows_nothing_and_resume_goes_on_after_its_unstarted_batch(
        turn, paused, monkeypatch):  # noqa: F811
    """No continuation owner: while the Pause holds nothing is shown and no tool starts, the batch closed NOT STARTED
    by its own owner (``loop_tool_execution._left_by_control``) and saved after it. Resume shows the words as the
    repair's row left them (none: as written), runs nothing, and the next request carries the narration and its
    call's NOT STARTED. The repair's send met the Pause before its reservation: nothing was reserved, claimed or sent."""
    from ouroboros import budget_pause, owner_pause, working_checkpoint

    during = []

    def hold_control(_ctx):  # the hold's own poll: what stands while it holds, then my human's Resume
        if not during:
            _data, saved = working_checkpoint.read_working(turn.root, "author-task", 1)
            during.append((list(paused.shown), list(paused.ran), len(turn.calls), saved["working"]["boundary"],
                           saved["working"]["pending_tool_call_ids"], _not_started(saved["messages"])))
            owner_pause.release_fence(turn.root, "author-task", reason="owner_resume")
        return ""

    monkeypatch.setattr(budget_pause, "_hold_control_reason", hold_control)
    with _task_frame(turn):
        text, _usage, _trace = turn.run([paused.narrated, {"content": "Готово."}])
    assert during == [([], [], 1, "post_batch", [], True)]
    assert text == "Готово." and paused.shown == [_REJECTED] and paused.ran == [] and len(turn.calls) == 2
    assert [row["content"] for row in turn.calls[1] if row.get("role") == "assistant"] == [_REJECTED]
    assert _not_started(turn.calls[1])
    assert (_rows(turn.root, "author-task"), _attempts(turn.root), paused.route.sends) == ({}, [], [])


def test_a_pause_pressed_after_a_narrations_repair_left_shows_nothing_until_resume(turn, world, monkeypatch):  # noqa: F811
    """A Pause pressed once the repair's send has left, its answer still arriving, closes before the narration is
    shown: while it holds nothing is shown and no tool starts; Resume shows the repaired words its row recorded, with
    no second call."""
    from ouroboros import budget_pause, owner_pause
    from tests._budget_pause_exact_helpers import _fast_hold

    shown, ran, during, ask = _shown(monkeypatch), [], [], world.ask

    def ask_then_pause(ctx, rejected, claim):
        reply = ask(ctx, rejected, claim)  # sent and answered
        owner_pause.install_fence(turn.root, "author-task", request_id="pause")
        return reply

    def hold_control(_ctx):  # the hold's own poll: what stands while it holds, then my human's Resume
        if not during:
            during.append((list(shown), list(ran), len(turn.calls)))
            owner_pause.release_fence(turn.root, "author-task", reason="owner_resume")
        return ""

    monkeypatch.setattr(mermaid_repair, "_ask", ask_then_pause)
    monkeypatch.setattr(mermaid_repair, "_held", _REAL_HELD)  # the task's controls, read once the reply arrived
    _fast_hold(monkeypatch, budget_pause)  # first: it quiets the hold's poll, which ``hold_control`` then replaces
    monkeypatch.setattr(budget_pause, "_hold_control_reason", hold_control)
    turn.registry.override_handler("chat_history", lambda _ctx, **_kw: ran.append("read") or "read result")
    narrated = {"role": "assistant", "content": _REJECTED, "tool_calls": [tool_call("chat_history", "read")]}
    with _task_frame(turn):
        text, _usage, _trace = turn.run([narrated, {"content": "Готово."}])
    assert during == [([], [], 1)]
    assert (text, shown, ran, world.calls, len(turn.calls)) == ("Готово.", [_FIXED], [], [[0]], 2)


def _replied(turn, content, finish_reason):  # noqa: F811
    """A scripted reply with its provider's finish: ``commentary`` is an interim update, ``stop`` an answer."""
    def respond():
        turn.registry._ctx._round_response_facts = {
            "finish_reason_present": True, "finish_reason": finish_reason, "response_status": "completed"}
        return {"role": "assistant", "content": content}
    return respond


def _written(turn, step, response, model="author/model", *, proven=True):  # noqa: F811
    """A reply of this call, with its own settled physical metadata (or an incomplete observation)."""
    def answer():
        turn.registry._ctx._accumulated_usage["_last_llm_call_meta"] = {
            "llm_call_id": step, "model": model, "use_local": False,
            **({"physical_provider": "openrouter", "physical_model": model,
                "dispatch_account": "api:openrouter#r1", "processing_preference": ""} if proven else {}),
        }
        return response() if callable(response) else response
    return answer


def _resume_cold(turn, monkeypatch, parked):  # noqa: F811
    """My human's Resume of the saved exact pause as the supervisor grants it (``tests.test_budget_pause_lineage``):
    the granted row and the worker's handoff; the next ``turn.run`` consumes it through the loop's own restore."""
    import time

    from ouroboros import budget_pause, owner_pause, owner_wait

    budget_pause.end_dispatch_fence("author-task")
    owner_pause.release_fence(turn.root, "author-task", reason="owner_resume")
    row, marker = budget_pause.budget_pause_row(turn.root, "author-task"), budget_pause.exact_pause_marker(parked)
    grant = {"grant_id": "grant-1", "granted_at": "2026-12-06T00:00:00+00:00", "granted_at_ts": time.time(),
             "single_use": True, "paused_duration_sec": 1.0, "pause_id": row["pause_id"],
             "pause_generation": row["pause_generation"], "generation": 1, "selected_by": "owner",
             "authority": "explicit_resume", "sleep_id": "", "root_grant_id": "", "root_resume_generation": 0,
             "root_fence_id": ""}
    budget_pause.set_budget_pause(turn.root, "author-task", {**row, "state": budget_pause.STATE_RESUME_GRANTED,
                                                             "grant": grant, "resume_generation": 1})
    turn.registry._ctx.budget_pause_resume = {
        **marker["checkpoint"], "grant_id": grant["grant_id"], "granted_at": grant["granted_at"],
        "grant_generation": 1, "pause_id": row["pause_id"], "pause_generation": row["pause_generation"],
        "paused_duration_sec": 1.0, "pause": marker, "external_runs": {},
        **{key: grant[key] for key in ("selected_by", "authority", "sleep_id", "root_grant_id",
                                       "root_resume_generation", "root_fence_id")}}
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))


@pytest.fixture
def cold(turn, monkeypatch):  # noqa: F811
    """A continuation owner: the Pause parks cold. The process's dispatch fence never outlives the test."""
    from ouroboros import budget_pause
    from tests._budget_pause_exact_helpers import _quiet_external

    _quiet_external(monkeypatch, budget_pause)
    turn.registry._ctx.owner_wait_callback, turn.registry._ctx.task_attempt = (lambda *_a, **_k: None), 1
    yield
    budget_pause.end_dispatch_fence("author-task")


def test_a_pause_met_by_a_narrations_repair_resumes_cold_after_its_unstarted_batch(turn, paused, cold,  # noqa: F811
                                                                                   monkeypatch):
    """With a continuation owner the same Pause saves the exact cold pause after the closed batch: no unanswered call
    (``boundary``), nothing shown, no tool, one author call. The real cold Resume's next request carries the call's
    NOT STARTED, never an unknown execution; the tool never runs and the held words are not shown again."""
    from ouroboros import budget_pause

    with _task_frame(turn), pytest.raises(budget_pause.BudgetPauseRequested) as parked:
        turn.run([paused.narrated])
    point = parked.value.pause["resume_point"]
    assert (point["phase"], point["unanswered_tool_call_ids"]) == ("boundary", [])
    assert (paused.ran, paused.shown, len(turn.calls), paused.route.sends) == ([], [], 1, [])
    _resume_cold(turn, monkeypatch, parked.value.pause)
    with _task_frame(turn):
        text, _usage, _trace = turn.run([{"content": "Готово."}])
    assert (text, len(turn.calls), paused.ran, paused.shown) == ("Готово.", 2, [], [])
    assert [row["content"] for row in turn.calls[1] if row.get("role") == "assistant"] == [_REJECTED]
    assert _not_started(turn.calls[1])


def test_a_pause_met_by_a_prose_answers_repair_holds_it_and_resume_delivers_it_unasked(turn, paused,  # noqa: F811
                                                                                     monkeypatch):
    """The received answer is retained at its ``candidate`` boundary before the Pause holds; Resume delivers it
    through the resumed candidate's own delivery, as written (its repair never left), with no second author call."""
    from ouroboros import budget_pause, owner_pause, working_checkpoint

    during = []

    def hold_control(_ctx):
        if not during:
            _data, saved = working_checkpoint.read_working(turn.root, "author-task", 1)
            during.append((saved["working"]["boundary"], saved["delivery_candidate"]["full_text"], len(turn.calls)))
            owner_pause.release_fence(turn.root, "author-task", reason="owner_resume")
        return ""

    monkeypatch.setattr(budget_pause, "_hold_control_reason", hold_control)
    with _task_frame(turn):
        text, usage, _trace = turn.run([{"content": _REJECTED}])
    assert during == [("candidate", _REJECTED, 1)]
    assert (text, len(turn.calls), usage.get("execution_status")) == (_REJECTED, 1, None)  # an ordinary completion
    assert (_rows(turn.root, "author-task"), paused.route.sends) == ({}, [])


def test_the_answer_one_shot_facts_returned_is_shown_once_before_its_replacements_repaired_words(turn, world,  # noqa: F811
                                                                                               monkeypatch):
    """One-shot facts returned a full report; the next answer's diagram is repaired. The report is shown once, before
    the repaired answer is delivered, and the record keeps it as the answer that answer displaced."""
    from tests.test_completion_hold_observation import write_round

    shown, full = _shown(monkeypatch), "Full report: wrote report.md, the check returned 200, all details."
    text, _usage, trace = turn.run([write_round(), {"content": full}, {"content": _REJECTED}])
    assert (text, shown, trace.get("displaced_answer"), world.calls, len(turn.calls)) == (
        _FIXED, [full], [full], [[0]], 3)


def test_the_answer_one_shot_facts_returned_waits_for_the_resume_of_a_pause_its_replacements_repair_met(
        turn, paused, monkeypatch):  # noqa: F811
    """One-shot facts returned a full report; the next answer's repair meets my human's Pause. While it holds nothing
    is shown, the report included; Resume shows the report once, then delivers the kept answer as written."""
    from ouroboros import budget_pause, owner_pause
    from tests.test_completion_hold_observation import write_round

    during, full = [], "Full report: wrote report.md, the check returned 200, all details."

    def hold_control(_ctx):
        if not during:
            during.append(list(paused.shown))
            owner_pause.release_fence(turn.root, "author-task", reason="owner_resume")
        return ""

    monkeypatch.setattr(budget_pause, "_hold_control_reason", hold_control)
    with _task_frame(turn):
        text, _usage, trace = turn.run([write_round(), {"content": full}, {"content": _REJECTED}])
    assert during == [[]]
    assert (text, paused.shown, trace.get("displaced_answer"), len(turn.calls)) == (_REJECTED, [full], [full], 3)
    assert (_rows(turn.root, "author-task"), paused.route.sends) == ({}, [])


def test_a_pause_met_by_a_prose_answers_repair_resumes_cold_as_its_candidate(turn, paused, cold,  # noqa: F811
                                                                             monkeypatch):
    """Saved cold, the pause's resume point is the retained ``candidate``: the real Resume delivers it, asking no
    author call at all (the resumed run's script is empty)."""
    from ouroboros import budget_pause

    with _task_frame(turn), pytest.raises(budget_pause.BudgetPauseRequested) as parked:
        turn.run([{"content": _REJECTED}])
    assert (parked.value.pause["resume_point"]["phase"], len(turn.calls)) == ("candidate", 1)
    _resume_cold(turn, monkeypatch, parked.value.pause)
    with _task_frame(turn):
        text, usage, _trace = turn.run([])
    assert (text, len(turn.calls), usage.get("execution_status")) == (_REJECTED, 1, None)  # an ordinary completion


@pytest.mark.parametrize("control", ["stop", "task_deadline", "money", "control_authority"])
def test_any_control_a_narrations_repair_meets_closes_its_batch_unstarted_and_shows_nothing(turn, world,  # noqa: F811
                                                                                            monkeypatch, control):
    """Stop, the task's deadline, money and authority take their own rails (Stop raises, the deadline ends the task as
    a live wait's deadline does, the refusals reach the loop's handlers) only after the batch's own owner closed every
    call NOT STARTED; nothing is shown and no tool starts."""
    import ouroboros.loop as loop
    from ouroboros.budget_pause import pending_tool_call_ids

    met, shown, ran, owners = _met(control), _shown(monkeypatch), [], []

    def ask(_ctx, _rejected, _claim):
        raise met

    def owner(name):
        def handle(exc, _exit_ctx, *, limit_ctx, **_kw):
            owners.append((name, exc, pending_tool_call_ids(limit_ctx.messages), _not_started(limit_ctx.messages)))
            return f"{name} rail", {}, {}
        return handle

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    monkeypatch.setattr(loop, "_handle_budget_exceeded", owner("budget"))
    monkeypatch.setattr(loop, "_handle_authority_unavailable", owner("authority"))
    turn.registry.override_handler("chat_history", lambda _ctx, **_kw: ran.append("read") or "read result")
    narrated = {"role": "assistant", "content": _REJECTED, "tool_calls": [tool_call("chat_history", "read")]}
    if control == "stop":
        with pytest.raises(type(met)):
            turn.run([narrated])
    elif control == "task_deadline":  # no further model call: the transcript's words end the task, as written
        text, usage, _trace = turn.run([narrated])
        assert (text, usage["execution_status"], usage["reason_code"]) == (_REJECTED, "failed", "deadline_local")
    else:
        assert turn.run([narrated])[0] == {"money": "budget rail"}.get(control, "authority rail")
        assert owners == [({"money": "budget"}.get(control, "authority"), met, [], True)]
    assert (shown, ran, len(turn.calls)) == ([], [], 1)


@pytest.mark.parametrize("pressed", ["as_the_answer_arrives", "during_the_repair"])
def test_a_wrap_up_gives_the_received_answer_the_same_rail_whether_or_not_its_repair_left(turn, world,  # noqa: F811
                                                                                          monkeypatch, pressed):
    """Pressed as the answer arrives, a Wrap up asks no repair, and ordinary delivery's admission close drains it and
    gives the answer its rail (``loop_delivery._no_tool_final_answer`` → ``_maybe_early_finalize``). Pressed while the
    sent repair waits, it ends that wait and the answer takes the same rail with the same words: the optional wait
    adds no outcome of its own. The repair's attempt stays named (``ledger_attempt_ids``, unresolved) and is never
    read as its author's unknown answer, whose no-call rail it would otherwise take (``provider_outcome_unknown``)."""
    import threading
    import types

    from ouroboros import cancel_intents, owner_mailbox
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id

    turn.registry._ctx.owner_message_admission_lock = threading.Lock()  # a live agent's admission, as delivery closes it
    turn.registry._ctx.owner_message_admission_agent = types.SimpleNamespace(
        _accepting_owner_messages=True, _busy=False, _current_task_id="")
    route = real_route(monkeypatch, turn.root)
    monkeypatch.setattr(mermaid_repair, "_ask", _REAL_ASK)
    monkeypatch.setattr(mermaid_repair, "_held", _REAL_HELD)

    def wrap_up():
        if not cancel_intents.cancel_pending(turn.root, "author-task"):
            intent = cancel_intents.request_cancel(turn.root, "author-task",
                                                   requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
            assert owner_mailbox.write_owner_message(turn.root, REASON_OWNER_REQUESTED_FINALIZATION, "author-task",
                                                     msg_id=owner_stop_control_id(intent),
                                                     kind=owner_mailbox.KIND_FINALIZE_NOW)

    route.reply = None  # a sent repair waits until a control ends it
    if pressed == "during_the_repair":
        route.during, script = wrap_up, [{"content": _REJECTED}]
    else:
        script = [lambda: wrap_up() or {"content": _REJECTED}]
    with _task_frame(turn):
        text, usage, _trace = turn.run(script)
    assert (text, len(turn.calls), usage.get("_last_llm_error_kind")) == (_REJECTED, 1, None)
    assert (usage.get("execution_status"), usage.get("reason_code")) == ("failed", REASON_OWNER_REQUESTED_FINALIZATION)
    if pressed == "as_the_answer_arrives":
        assert (route.sends, _rows(turn.root, "author-task"), usage.get("ledger_attempt_ids", [])) == ([], {}, [])
        return
    (row,), (attempt,) = _rows(turn.root, "author-task").values(), _attempts(turn.root)
    assert (route.sends, route.seen, attempt["state"]) == (["mermaid_repair"], ["finalize_requested"], "unresolved")
    assert usage["ledger_attempt_ids"] == [row["attempt_id"]] == [attempt["attempt_id"]]


def test_an_interim_updates_repair_met_by_a_pause_shows_nothing_until_resume_then_goes_on(tmp_path, monkeypatch):
    """A commentary's update (``loop_output_exhaustion.intermediate_reply``) is saved before it is shown; its repair
    met by a Pause shows nothing while that boundary HOLDS, and after Resume shows the words and the round goes on."""
    from ouroboros import budget_pause, owner_pause
    from ouroboros import loop_output_exhaustion as recovery
    from ouroboros.model_wait import ModelWaitInterrupted
    from tests._budget_pause_exact_helpers import _fast_hold, _loop_ctx

    write_task_result(tmp_path, "author-task", "running", root_task_id="author-task")
    _World(monkeypatch)
    ctx, limit = _loop_ctx(tmp_path, "author-task")
    ctx.owner_wait_callback, ctx._current_llm_call_meta = None, {"llm_call_id": "llm-1"}
    ctx._round_response_facts = {"finish_reason_present": True, "finish_reason": "commentary"}
    limit.messages, limit.llm_trace, limit.budget_tail = [{"role": "user", "content": "go"}], {"reasoning_notes": []}, ""
    updates, held = [], []

    def ask(_ctx, _rejected, _claim):  # my human's Pause closes as the repair's send is admitted
        owner_pause.install_fence(tmp_path, "author-task", request_id="pause")
        raise ModelWaitInterrupted("owner_pause")

    def hold_control(_ctx):
        if not held:
            held.append(list(updates))
            owner_pause.release_fence(tmp_path, "author-task", reason="owner_resume")
        return ""

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    _fast_hold(monkeypatch, budget_pause)
    monkeypatch.setattr(budget_pause, "_hold_control_reason", hold_control)
    assert recovery.intermediate_reply(limit, {"role": "assistant", "content": _REJECTED},
                                       lambda text, **_kw: updates.append(text)) is True
    assert (held, updates, limit.messages[-1]["content"], limit.budget_tail) == ([[]], [_REJECTED], _REJECTED,
                                                                                "no_tool")


def test_a_forced_finals_return_to_a_reply_buys_no_repair(tmp_path, monkeypatch):
    from ouroboros import model_wait
    from ouroboros.finalization_timing import finalization_pass_active
    from ouroboros.owner_relay import owner_quote, write_relay
    from tests.test_delivery_forced_finalization import _forced_test_context, _seed_work_reply_rows

    loop, registry, ctx, trace = _forced_test_context(tmp_path, incoming=queue.Queue())
    ctx.tool_schemas = registry.schemas()
    registry._ctx.current_chat_id = 1
    registry._ctx.event_queue = ctx.event_queue = queue.Queue()
    [(row, address)] = _seed_work_reply_rows(tmp_path, "Как устроен маршрут?")
    rid = f"work-reply:{address}"
    write_relay(tmp_path, ctx.task_id, relay_id=rid, note="", chat_id=1, teller_task_id="",
                quotes=[owner_quote(tmp_path, row, address=address)], canonical_root=tmp_path, work_reply=True)
    loop._drain_forced_owner_directives(ctx, trace)
    retained = loop._replace_delivery_candidate(registry, ctx, trace, "Отчёт готов.", control="awaiting_control")
    registry._ctx._delivery_control_required = True
    real_held, during = mermaid_repair._held, []
    world = _World(monkeypatch)
    monkeypatch.setattr(mermaid_repair, "_held", lambda c: during.append(finalization_pass_active()) or real_held(c))
    monkeypatch.setattr(model_wait, "owner_control_reason", lambda: None)
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: ({"role": "assistant", "content": json.dumps({
        "action": "finish", "answer_sha256": retained.content_sha256, "relay_replies": {rid: _REJECTED}})}, 0.0))
    text, _usage, out = loop._forced_final_answer(ctx, prompt="[ROUND_LIMIT]", fallback_text="host fallback",
                                                  reason_code="round_limit")
    sent = [event["text"] for event in list(ctx.event_queue.queue)
            if event.get("type") == "send_message" and not event.get("is_progress")]
    assert text == "Отчёт готов." and [row["status"] for row in out["forced_work_replies"]] == ["ok"]
    assert (sent, during, world.calls) == ([_REJECTED], [True], [])  # shown as written, inside the forced pass


def test_a_finish_answer_is_repaired_once_its_consumer_chose_and_kept_it(turn, world, monkeypatch):  # noqa: F811
    """``finish_task`` stages the words as written; the consumer's choice buys the one repair, after the chosen answer
    is saved (``loop._first_display``), and the selection then names the bytes shown: the author's reasoned finish
    decides for them at its result review (``review_result._decided``), never for other words. A repeat of the call in
    the same response is that request: still one repair."""
    from ouroboros.tools import review_result

    decided = []
    monkeypatch.setattr(review_result, "result_review_at_delivery", lambda ctx, content, *_rest: decided.append(
        (content, review_result._decided(ctx, content), review_result._decided(ctx, "Другой ответ."))))
    twice = finish(answer=_REJECTED, rationale="Отчёт проверен.")
    twice["tool_calls"].append({**twice["tool_calls"][0], "id": "again"})
    text, _usage, trace = turn.run([twice])
    assert (text, world.calls, len(turn.calls), decided) == (_FIXED, [[0]], 1, [(_FIXED, True, False)])
    assert trace.get("delivery_candidate", {}).get("content_sha256") == sha(_FIXED)


def test_a_stop_buys_no_repair(turn, world):  # noqa: F811
    """A stop's words are its record of unfinished work: staged as written and never checked or repaired."""
    text, usage, _trace = turn.run([finish(answer=_REJECTED, action="stop", rationale="Осталась проверка отчёта.")])
    assert (text, world.checks, world.calls, len(turn.calls)) == (_REJECTED, [], [], 1), usage


def test_a_wrap_up_after_a_finish_delivers_its_chosen_words_with_no_further_call(turn, world, monkeypatch):  # noqa: F811
    """Wrap up pressed once the finish's batch is done: the post-batch consumer (``finish_completed_stop``) chooses
    the staged words, and the answer takes its rail as written, with no repair and no new author call."""
    import threading
    import types

    from ouroboros import cancel_intents, owner_mailbox, working_checkpoint
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import owner_stop_control_id

    turn.registry._ctx.owner_message_admission_lock = threading.Lock()
    turn.registry._ctx.owner_message_admission_agent = types.SimpleNamespace(
        _accepting_owner_messages=True, _busy=False, _current_task_id="")
    monkeypatch.setattr(mermaid_repair, "_held", _REAL_HELD)
    real = working_checkpoint.save_or_log

    def save(limit_ctx, boundary):
        if boundary == "post_batch" and not cancel_intents.cancel_pending(turn.root, "author-task"):
            intent = cancel_intents.request_cancel(turn.root, "author-task",
                                                   requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
            assert owner_mailbox.write_owner_message(turn.root, REASON_OWNER_REQUESTED_FINALIZATION, "author-task",
                                                     msg_id=owner_stop_control_id(intent),
                                                     kind=owner_mailbox.KIND_FINALIZE_NOW)
        return real(limit_ctx, boundary)

    monkeypatch.setattr(working_checkpoint, "save_or_log", save)
    with _task_frame(turn):
        text, usage, _trace = turn.run([finish(answer=_REJECTED)])
    assert (text, world.calls, len(turn.calls), _rows(turn.root, "author-task")) == (_REJECTED, [], 1, {})
    assert usage.get("reason_code") == REASON_OWNER_REQUESTED_FINALIZATION


def test_an_answer_whose_save_fails_goes_as_written_without_a_repair(turn, world, monkeypatch):  # noqa: F811
    """The repair is optional preparation, bought only once the original is durably kept: an unwritable ``candidate``
    save skips it, and the answer still goes as written (delivery does not wait on that write)."""
    from ouroboros import working_checkpoint

    real = working_checkpoint.save_round

    def save(limit_ctx, boundary):
        if boundary == "candidate":
            raise OSError("disk full")
        return real(limit_ctx, boundary)

    monkeypatch.setattr(working_checkpoint, "save_round", save)
    text, _usage, _trace = turn.run([{"content": _REJECTED}])
    assert (text, world.checks, world.calls, _rows(turn.root, "author-task")) == (_REJECTED, [_REJECTED], [], {})


class _WorkerGone(BaseException):
    """The worker process ends while the repair's send waits: no handler of the loop runs."""


@pytest.mark.parametrize("answered", [None, False, True])
def test_a_worker_lost_during_the_repair_resumes_its_saved_answer_with_no_second_call(turn, world, cold,  # noqa: F811
                                                                                     monkeypatch, answered):
    """The answer is saved, its repair's row named beside it, before the optional send: a worker lost while that send waits
    (None: before it left, so no row stands) leaves its ``candidate`` checkpoint, and the restored answer goes with no
    new author call and no second repair, as the repair's row recorded it (its answer once done, else as written; an
    absent row is an answer, no hold), the selection naming those bytes. The
    restore here is the dead worker's own working state made a pause's source (``complete_pause_from_working``): the
    scripted loop cannot rebuild the context core a working retry's route rebind needs, and both restore the same
    ``delivery_candidate`` (``owner_wait.restore_continuation_state``)."""
    from ouroboros import budget_pause, working_checkpoint

    saved = []

    def ask(ctx, _rejected, claim):
        _data, state = working_checkpoint.read_working(turn.root, "author-task", 1)
        saved.append((state["working"]["boundary"], state["delivery_candidate"]["full_text"],
                      state["delivery"]["_delivery_repair"], "repair_step" in state["delivery_candidate"]))
        if answered is not None:
            claim(None)  # sent
        if answered:  # its answer was recorded just before the worker ended
            _done(turn.root, mermaid_repair.operation_id("author-task", "answer", mermaid_repair.authoring_step(ctx),
                                                         _REJECTED), {"answer": _FIXED}, task_id="author-task")
        raise _WorkerGone()

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    with _task_frame(turn), pytest.raises(_WorkerGone):
        turn.run([{"content": _REJECTED}])
    assert saved == [("candidate", _REJECTED, {"task_id": "author-task", "sha256": sha(_REJECTED),
                                               "step": mermaid_repair.authoring_step(turn.registry._ctx)}, False)]
    seed = budget_pause.set_budget_pause(turn.root, "author-task", {
        "state": budget_pause.STATE_PAUSING, "pause_id": "after-crash", "pause_generation": 1, "reason": "owner",
        "rail": "owner_pause", "scope": "root", "root_task_id": "author-task"})
    completed = working_checkpoint.complete_pause_from_working(turn.root, "author-task", seed, 1)
    assert completed["resume_point"]["phase"] == "candidate"
    monkeypatch.setattr(mermaid_repair, "_ask", lambda *_a: pytest.fail("a second repair"))
    _resume_cold(turn, monkeypatch, completed)
    with _task_frame(turn):
        text, _usage, trace = turn.run([])  # nothing may ask its author again
    shown = _FIXED if answered else _REJECTED
    assert (text, len(turn.calls), trace.get("delivery_candidate", {}).get("content_sha256")) == (shown, 1, sha(shown))
    from tests.test_mermaid_continuity import _holds
    assert _holds(turn.root) == [] and len(_rows(turn.root, "author-task")) == (answered is not None)


@pytest.mark.parametrize("met", [None, "stop", "pause"])
def test_a_restored_answer_whose_repair_row_cannot_be_read_holds_until_it_reads_or_a_control_ends_it(
        turn, world, cold, monkeypatch, met):  # noqa: F811
    """A restore reads the kept answer's repair row as the truth of what to show: its one read leaves an unreadable row
    owed, and the first round holds as a typed hold (``mermaid_repair.HOLD_UNREADABLE``) on the Pause rail, never the
    words as written, reading again. Once it
    answers, the restore shows the row's words with no new author call and no second repair; a Stop pressed meanwhile
    ends the hold on the task's own control, before anything is shown, sent or published, the saved answer and its
    locator kept. My human's Pause pressed meanwhile parks that hold exactly, and its Resume retries only the read. (The
    lost worker's retry of such a restore: ``tests.test_mermaid_continuity``.)"""
    from ouroboros import budget_pause, cancel_intents, owner_pause, task_store, working_checkpoint
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.store import StoreBusy
    from tests.test_mermaid_continuity import _holds

    def ask(ctx, _rejected, claim):  # sent and answered, then the worker ends
        claim(None)
        _done(turn.root, mermaid_repair.operation_id("author-task", "answer", mermaid_repair.authoring_step(ctx),
                                                     _REJECTED), {"answer": _FIXED}, task_id="author-task")
        raise _WorkerGone()

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    with _task_frame(turn), pytest.raises(_WorkerGone):
        turn.run([{"content": _REJECTED}])
    _data, saved = working_checkpoint.read_working(turn.root, "author-task", 1)
    locator = saved["delivery"]["_delivery_repair"]
    monkeypatch.setattr(mermaid_repair, "_ask", lambda *_a: pytest.fail("a second repair"))
    monkeypatch.setattr(budget_pause, "_HOLD_POLL_SEC", 0.01)
    readable, reads = task_store.handoff_row, []

    def busy(root, task_id, op_id):  # the repair's row alone cannot be read: by the restore's one read and the first
        if op_id.startswith("mermaid:"):  # round's first, or until a Stop or a Pause ends the hold
            reads.append(task_id)
            if met == "pause" and len(reads) == 2:
                owner_pause.install_fence(turn.root, "author-task", request_id="pause")
            if met == "stop" and len(reads) == 1:
                cancel_intents.request_cancel(turn.root, "author-task",
                                              requested_stop_policy=cancel_intents.STOP_POLICY_IMMEDIATE)
            if met == "stop" or len(reads) <= 2:
                raise StoreBusy("the task store stayed locked", reason="locked")
        return readable(root, task_id, op_id)

    seed = budget_pause.set_budget_pause(turn.root, "author-task", {  # the saved working state made a pause's source
        "state": budget_pause.STATE_PAUSING, "pause_id": "after-crash", "pause_generation": 1, "reason": "owner",
        "rail": "owner_pause", "scope": "root", "root_task_id": "author-task"})
    _resume_cold(turn, monkeypatch, working_checkpoint.complete_pause_from_working(turn.root, "author-task", seed, 1))
    monkeypatch.setattr(task_store, "handoff_row", busy)
    events = queue.Queue()
    ends = {"stop": ModelWaitInterrupted, "pause": budget_pause.BudgetPauseRequested}
    with _task_frame(turn), (pytest.raises(ends[met]) if met else contextlib.nullcontext()) as ended:
        result = turn.run([], event_queue=events)
    assert (_holds(turn.root), len(turn.calls)) == ([("author-task", mermaid_repair.HOLD_UNREADABLE)], 1)
    if met == "pause":  # parked with the answer unshown after two reads; the Resume's own read answers
        assert (reads, [event for event in list(events.queue) if event.get("type") == "send_message"]) == (
            ["author-task"] * 2, [])
        _resume_cold(turn, monkeypatch, ended.value.pause)
        with _task_frame(turn):
            result = turn.run([])
    if met != "stop":
        text, _usage, trace = result
        assert (text, reads, trace["delivery_candidate"]["content_sha256"]) == (_FIXED, ["author-task"] * 3,
                                                                                sha(_FIXED))
        return
    _data, kept = working_checkpoint.read_working(turn.root, "author-task", 1)
    assert (ended.value.control_reason, kept["delivery_candidate"]["full_text"], kept["delivery"]["_delivery_repair"]) \
        == ("cancelled", _REJECTED, locator)
    assert [event for event in list(events.queue) if event.get("type") == "send_message"] == []


def test_a_new_execution_of_a_lost_worker_shows_what_the_repair_row_of_the_task_it_continues_recorded(
        turn, world, monkeypatch):  # noqa: F811
    """A new execution id continuing the lost worker's ``candidate`` checkpoint (``working_checkpoint``) reads the
    pending repair in the row of the task that wrote the checkpoint, never in its own: it delivers the corrected
    words that row recorded with no author call and no second repair."""
    from ouroboros import owner_wait
    from ouroboros import working_checkpoint as wc
    from tests.test_completion_hold_observation import runner

    def ask(ctx, _rejected, claim):  # sent and answered, then the worker ends
        claim(None)
        _done(turn.root, mermaid_repair.operation_id("author-task", "answer", mermaid_repair.authoring_step(ctx),
                                                     _REJECTED), {"answer": _FIXED}, task_id="author-task")
        raise _WorkerGone()

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    turn.registry._ctx.task_attempt = 1
    with _task_frame(turn), pytest.raises(_WorkerGone):
        turn.run([{"content": _REJECTED}])
    monkeypatch.setattr(mermaid_repair, "_ask", lambda *_a: pytest.fail("a second repair"))
    write_task_result(turn.root, "successor-task", "running", root_task_id="successor-task")
    task: dict = {"id": "successor-task"}
    assert wc.attach_recovery(turn.root, task, source_task_id="author-task", from_attempt=1, cause="worker_crash")
    successor = runner(turn.root, monkeypatch, task_id="successor-task")
    successor.registry._ctx.task_id, successor.registry._ctx.task_attempt = "successor-task", 1
    successor.registry._ctx.working_recovery = task["_working_recovery"]
    # the scripted loop cannot rebuild the context core a route rebind needs (as ``_resume_cold``)
    monkeypatch.setattr(owner_wait, "rebind_restored_route", lambda *_a, **_k: (None, "max"))
    text, _usage, trace = successor.run([])  # nothing may ask its author again
    assert (text, successor.calls, trace["delivery_candidate"]["content_sha256"]) == (_FIXED, [], sha(_FIXED))


def test_a_pause_pressed_while_a_valid_diagram_is_checked_parks_the_answer_unshown(turn, world, paused, cold,  # noqa: F811
                                                                                    monkeypatch):
    """Diagram work is preparation before a new effect: a Pause that closes while even a diagram that parses is
    checked takes its rail before the words leave; the saved ``candidate`` is what the Resume delivers."""
    from ouroboros import budget_pause

    world.verdicts = ["valid"]
    with _task_frame(turn), pytest.raises(budget_pause.BudgetPauseRequested) as parked:
        turn.run([{"content": _REJECTED}])
    assert (parked.value.pause["resume_point"]["phase"], paused.shown, world.calls, len(turn.calls)) == (
        "candidate", [], [], 1)
    _resume_cold(turn, monkeypatch, parked.value.pause)
    with _task_frame(turn):
        text, _usage, _trace = turn.run([])
    assert (text, len(turn.calls), world.calls, paused.route.sends) == (_REJECTED, 1, [], [])


def test_a_cold_pause_met_by_an_interim_updates_repair_resumes_at_the_next_round(tmp_path, monkeypatch):
    """An interim update's call is spent and saved at ``post_batch`` for the next round, so a Pause its repair meets
    parks with that next round as its resume point (``loop_output_exhaustion.pause_round``): the Resume never asks
    the spent round again."""
    from ouroboros import budget_pause, owner_pause
    from ouroboros import loop_output_exhaustion as recovery
    from ouroboros.model_wait import ModelWaitInterrupted
    from tests._budget_pause_exact_helpers import _fast_hold, _loop_ctx, _quiet_external

    write_task_result(tmp_path, "author-task", "running", root_task_id="author-task")
    _World(monkeypatch)
    ctx, limit = _loop_ctx(tmp_path, "author-task")  # with a continuation owner: the Pause parks cold
    ctx._current_llm_call_meta = {"llm_call_id": "llm-1"}
    ctx._round_response_facts = {"finish_reason_present": True, "finish_reason": "commentary"}
    limit.messages, limit.llm_trace, limit.budget_tail = [{"role": "user", "content": "go"}], {"reasoning_notes": []}, ""

    def ask(_ctx, _rejected, _claim):  # my human's Pause closes as the repair's send is admitted
        owner_pause.install_fence(tmp_path, "author-task", request_id="pause")
        raise ModelWaitInterrupted("owner_pause")

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    _fast_hold(monkeypatch, budget_pause)
    _quiet_external(monkeypatch, budget_pause)
    try:
        with pytest.raises(budget_pause.BudgetPauseRequested) as parked:
            recovery.intermediate_reply(limit, {"role": "assistant", "content": _REJECTED}, lambda _text, **_kw: None)
    finally:
        budget_pause.end_dispatch_fence("author-task")
    assert parked.value.pause["resume_point"]["round_idx"] == limit.round_idx + 1


@pytest.mark.parametrize("met", ["owner_pause", "money", "billing_authority", "control_authority"])
def test_an_interim_updates_repair_met_by_a_pause_or_a_parked_refusal_resumes_at_the_next_round(
        turn, world, cold, monkeypatch, met):  # noqa: F811
    """Whatever parks the task as an interim update's repair is asked (my human's Pause, or a money or authority
    refusal the loop's own handler parks), the cold Resume's next author request is the next round's: the spent
    round is never asked again, and its update stands once in the transcript."""
    import ouroboros.loop as loop
    from ouroboros import budget_pause, owner_pause
    from ouroboros.model_wait import ModelWaitInterrupted
    from tests._budget_pause_exact_helpers import _fast_hold

    rounds, prepare = [], loop.prepare_legacy_round

    def ask(_ctx, _rejected, _claim):
        if met == "owner_pause":
            owner_pause.install_fence(turn.root, "author-task", request_id="pause")
            raise ModelWaitInterrupted("owner_pause")
        raise _met(met)

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    monkeypatch.setattr(loop, "prepare_legacy_round", lambda usage, at: rounds.append(at) or prepare(usage, at))
    _fast_hold(monkeypatch, budget_pause)
    with _task_frame(turn), pytest.raises(budget_pause.BudgetPauseRequested) as parked:
        turn.run([_replied(turn, _REJECTED, "commentary")])
    point = parked.value.pause["resume_point"]
    assert (rounds, point["round_idx"], point["budget_tail"], len(turn.calls)) == ([1], 2, "no_tool", 1)
    _resume_cold(turn, monkeypatch, parked.value.pause)
    with _task_frame(turn):
        text, _usage, _trace = turn.run([_replied(turn, "Готово.", "stop")])
    assert (text, rounds, len(turn.calls)) == ("Готово.", [1, 2], 2)
    assert [row["content"] for row in turn.calls[1] if row.get("role") == "assistant"] == [_REJECTED]


@pytest.mark.parametrize("ends", ["freed", "deadline"])
def test_an_interim_updates_repair_a_busy_launch_lock_keeps_unsent_waits_as_its_authors_call_does(
        turn, world, monkeypatch, ends):  # noqa: F811
    """The tree's busy launch lock keeps the repair's send from starting: nothing shows while the loop's own wait for
    it runs (``loop_round_limits._handle_model_wait_control``). Freed, the words show as written and the next round
    goes on; the task's deadline met in that wait is the task's result on its own rail, with no update shown and its
    author never asked again."""
    from ouroboros import budget_pause, loop_messages, owner_pause
    from ouroboros.model_wait import ModelWaitInterrupted

    shown, probes, emit = [], [], loop_messages._emit_round_progress

    @contextlib.contextmanager
    def admission(*_args, **_kwargs):
        probes.append(list(shown))
        if ends == "deadline":
            turn.registry._ctx.task_metadata = {"deadline_at": "2026-12-01T00:00:00+00:00"}
        if ends == "deadline" or len(probes) == 1:
            raise owner_pause.LaunchBusy("contention")
        yield

    def ask(_ctx, _rejected, _claim):
        raise ModelWaitInterrupted("owner_launch_authority_unavailable")

    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    monkeypatch.setattr(owner_pause, "launch_admission", admission)
    monkeypatch.setattr(budget_pause, "_HOLD_POLL_SEC", 0.0)
    monkeypatch.setattr(loop_messages, "_emit_round_progress",
                        lambda content, *rest: shown.append(content) or emit(content, *rest))
    with _task_frame(turn):
        text, usage, _trace = turn.run([_replied(turn, _REJECTED, "commentary"), _replied(turn, "Готово.", "stop")])
    if ends == "freed":
        assert (text, shown, probes, len(turn.calls)) == ("Готово.", [_REJECTED], [[], []], 2)
    else:
        assert (text, shown, probes, len(turn.calls)) == (_REJECTED, [], [[]], 1)
        assert (usage["execution_status"], usage["reason_code"]) == ("failed", "deadline_local")


@pytest.mark.parametrize("verdict", ["error", "valid"])
def test_a_message_whose_repair_meets_a_pause_says_nothing_it_owns_was_sent(turn, world, paused, monkeypatch,  # noqa: F811
                                                                            verdict):
    """A Pause that closes while a tool's own words are checked (and, for a rejected diagram, its repair's send meets
    it) takes its rail before the tool's effect: nothing is sent, and its call's result says so
    (``tool_call_log.batch_member_text``), never that its effect may have happened."""
    from ouroboros import budget_pause, owner_pause

    world.verdicts = [verdict]

    def hold_control(_ctx):  # the hold's own poll, then my human's Resume
        owner_pause.release_fence(turn.root, "author-task", reason="owner_resume")
        return ""

    monkeypatch.setattr(budget_pause, "_hold_control_reason", hold_control)
    turn.registry._ctx.current_chat_id, events = 1, queue.Queue()
    with _task_frame(turn):
        text, _usage, _trace = turn.run([act("send_user_message", text=_REJECTED), {"content": "Готово."}],
                                        event_queue=events)
    result = next(row["content"] for row in turn.calls[1] if row.get("role") == "tool")
    sent = [event["text"] for event in list(events.queue) if event.get("type") == "send_message"]
    assert text == "Готово." and "before its effect" in result and "may have happened" not in result, result
    assert (sent, paused.route.sends, _rows(turn.root, "author-task")) == ([], [], {})


@pytest.mark.parametrize("control", ["money", "billing_authority", "control_authority"])
def test_a_refusal_met_by_a_messages_repair_is_saved_unsent_and_read_so_after_a_cold_resume(
        turn, world, cold, monkeypatch, control):  # noqa: F811
    """A money or authority refusal met at the admission of a message's repair (nothing reserved, claimed or sent)
    reaches its owner's rail (``loop_budget``) once the batch has recorded the message's call as not sent: the exact
    pause saved cold holds no unanswered call, and the next request after the real cold Resume says the message was
    not sent, never that it may have been. Nothing is sent and the repair leaves no row."""
    from ouroboros import budget_pause
    from ouroboros import usage_accounting as ua
    from tests._budget_pause_exact_helpers import _fast_hold

    route, met, events = real_route(monkeypatch, turn.root), _met(control), queue.Queue()
    reserve, breakdown = ua.reserve_attempt, ua.usage_breakdown

    def refuse(request):  # the repair's admission refuses before its reservation
        if request.source == "mermaid_repair":
            raise met
        return reserve(request)

    monkeypatch.setattr(ua, "reserve_attempt", refuse)
    # the scripted author's own call stands in the ledger as a real one would, so money takes its pause, not a replay
    monkeypatch.setattr(ua, "usage_breakdown", lambda *a, **k: {**breakdown(*a, **k), "physical_calls": 1})
    monkeypatch.setattr(mermaid_repair, "_ask", _REAL_ASK)
    monkeypatch.setattr(mermaid_repair, "_held", _REAL_HELD)
    _fast_hold(monkeypatch, budget_pause)
    turn.registry._ctx.current_chat_id = 1
    with _task_frame(turn), pytest.raises(budget_pause.BudgetPauseRequested) as parked:
        turn.run([act("send_user_message", text=_REJECTED)], event_queue=events)
    point = parked.value.pause["resume_point"]
    assert (point["phase"], point["unanswered_tool_call_ids"], len(turn.calls)) == ("boundary", [], 1)
    _resume_cold(turn, monkeypatch, parked.value.pause)
    with _task_frame(turn):
        text, _usage, _trace = turn.run([{"content": "Готово."}], event_queue=events)
    result = next(row["content"] for row in turn.calls[1] if row.get("role") == "tool")
    sent = [event["text"] for event in list(events.queue) if event.get("type") == "send_message"]
    assert text == "Готово." and "before its effect" in result and "may have happened" not in result, result
    assert (sent, route.sends, _rows(turn.root, "author-task")) == ([], [], {})


def test_words_that_stay_unspoken_get_no_diagram_work(turn, world):  # noqa: F811
    """A validated silent finish (and any answer ``delivery_facts.answer_quiet`` keeps unspoken) is never checked,
    repaired or held for a recheck: nobody will see its diagrams."""
    import ouroboros.loop as loop

    turn.registry._ctx._completion_selected = {"action": "finish", "wake_silent": True, "answer": _REJECTED}
    assert loop._first_display(_REJECTED, None, turn.registry, None, chosen=True) == (True, _REJECTED, None)
    assert (world.checks, world.calls) == ([], [])


def test_a_validated_silent_finish_buys_no_repair(wake, monkeypatch):  # noqa: F811
    """A wake's silent finish owes no one words: nobody will see its diagrams, so they are never checked or repaired,
    and its record keeps the words as written."""
    from tests.test_finish_silent_wake import TASK_ID
    from tests.test_finish_silent_wake import finish as wake_finish

    write_task_result(wake.root, TASK_ID, "running", root_task_id=TASK_ID)
    world = _World(monkeypatch)
    text, usage, _trace, _bus = wake.run([_written(wake, "llm-writer", wake_finish(_REJECTED, silent=True))])
    assert (text, usage.get("wake_silent"), world.checks, world.calls, len(wake.calls)) == (_REJECTED, True, [], [], 1)


@pytest.mark.parametrize("writer", ["recorded", "unrecorded", "rewritten", "unrecorded_rewrite", "prose_rewrite"])
def test_a_silent_selection_chosen_to_speak_by_its_digest_is_checked_as_first_shown(wake, monkeypatch, writer):  # noqa: F811
    """A quiet answer stays untouched until spoken. Selecting it uses its own proven send, never the selector's.
    Rewriting even identical bytes starts a new offer, and reselecting the already checked offer buys nothing."""
    from tests.test_finish_silent_wake import TASK_ID, call
    from tests.test_finish_silent_wake import finish as wake_finish

    write_task_result(wake.root, TASK_ID, "running", root_task_id=TASK_ID)
    world, before = _World(monkeypatch), []
    quiet = wake_finish(_REJECTED, silent=True)
    script = [call("write_file", {"path": "report.md", "content": "Report"}),
              _written(wake, "llm-writer", quiet) if writer != "unrecorded" else quiet]
    step, model = "llm-writer", "author/model"
    if writer in {"rewritten", "unrecorded_rewrite", "prose_rewrite"}:
        step, model = "llm-rewriter", "rewriter/model"
        emission = {"content": _REJECTED} if writer == "prose_rewrite" else quiet
        script.append(_written(wake, step, emission, model, proven=writer != "unrecorded_rewrite"))
    if writer != "unrecorded":
        hold_first_delivery(monkeypatch)  # after the initial one-shot pre-delivery notice

    def choose():
        before.append((list(world.checks), list(world.calls)))
        return wake_finish(answer_sha256=sha(_REJECTED))

    script.append(_written(wake, "llm-chooser", choose, "chooser/model"))
    paid = writer in {"recorded", "rewritten", "prose_rewrite"}
    rendered = _FIXED if paid else _REJECTED
    if writer == "recorded":
        script.append(_written(wake, "llm-replay", wake_finish(answer_sha256=sha(rendered)), "chooser/model"))
    text, usage, trace, _bus = wake.run(script)
    assert (text, bool(usage.get("wake_silent")), before, world.checks, world.calls, len(wake.calls)) == (
        rendered, False, [([], [])], [_REJECTED], [[0]] if paid else [], len(script))
    assert [(a["step"], a["model"], a["dispatch_account"]) for a in world.authors] == (
        [(step, model, "api:openrouter#r1")] if paid else [])
    assert list(_rows(wake.root, TASK_ID)) == (
        [mermaid_repair.operation_id(TASK_ID, "answer", step, _REJECTED)] if paid else [])
    assert trace["delivery_candidate"]["content_sha256"] == sha(rendered)


@pytest.mark.parametrize("choice", ["kept", "unknown", "new_literal"])
def test_a_visible_finish_held_for_unobserved_results_buys_only_its_writers_repair(
        turn, world, monkeypatch, choice):  # noqa: F811
    """The batch holds the answer before a check or a send. Its digest chooses that emission; identical new words
    name the new writer. Reselecting the checked offer does not ask again. The binding is checked at the transport
    boundary in ``test_earlier_words_buy_their_repair_only_on_their_writers_recorded_send_as_it_went``."""
    starts = []
    hold_first_delivery(monkeypatch)
    turn.registry.override_handler("chat_history", lambda _ctx, **_kw: "read result")
    first = finish(_REJECTED)
    first["tool_calls"].append(tool_call("chat_history", "read"))
    fresh = choice == "new_literal"
    step, model = ("llm-chooser", "chooser/model") if fresh else ("llm-writer", "author/model")

    def choose():
        starts.append((len(world.checks), len(world.calls)))
        return finish(_REJECTED) if fresh else finish(answer_sha256=sha(_REJECTED))

    text, _usage, trace = turn.run([
        _written(turn, "llm-writer", first, proven=choice != "unknown"),
        _written(turn, "llm-chooser", choose, "chooser/model"),
        lambda: finish(answer_sha256=turn.registry._ctx._delivery_candidate.content_sha256),
    ])
    assert trace["completion_refusals"][0]["reason"].startswith("unobserved_tool_results:")
    assert (starts, world.checks, len(turn.calls)) == ([(0, 0)], [_REJECTED], 3)
    paid = choice != "unknown"
    assert (text, world.calls) == ((_FIXED, [[0]]) if paid else (_REJECTED, []))
    assert [(a["step"], a["model"], a["dispatch_account"]) for a in world.authors] == (
        [(step, model, "api:openrouter#r1")] if paid else [])
    assert list(_rows(turn.root, "author-task")) == (
        [mermaid_repair.operation_id("author-task", "answer", step, _REJECTED)] if paid else [])
    assert trace["delivery_candidate"]["content_sha256"] == sha(text)


@pytest.mark.parametrize("proven", [True, False])
def test_a_visible_finish_restored_from_post_batch_uses_its_staged_writer(tmp_path, monkeypatch, proven):
    """An interrupted worker left an unconsumed literal, not a new response from the restoring process. Without
    its send evidence (the legacy shape too), check it and keep the source as written, with no new author call."""
    from types import SimpleNamespace

    from tests.test_completion_selection import _after_worker_death

    world, restored_turn = _World(monkeypatch), SimpleNamespace()

    def prepare(registry):
        restored_turn.registry = registry

    text, trace, asked, saved = _after_worker_death(tmp_path, monkeypatch, [
        _written(restored_turn, "llm-writer", finish(_REJECTED), proven=proven)], [], prepare=prepare)
    request = saved["delivery"]["_completion_request"]
    assert saved["working"]["boundary"] == "post_batch" and request["answer"] == _REJECTED
    assert not saved["delivery_candidate"] and ("_answer_route" in request) == proven
    assert (asked, world.checks, world.calls, text) == ([1], [_REJECTED], [[0]] if proven else [],
                                                       _FIXED if proven else _REJECTED)
    assert world.authors == ([request["_answer_route"]] if proven else [])
    assert list(_rows(tmp_path, "author-task")) == (
        [mermaid_repair.operation_id("author-task", "answer", "llm-writer", _REJECTED)] if proven else [])
    assert trace["delivery_candidate"]["content_sha256"] == sha(text)


def test_a_quiet_answers_send_survives_a_cold_return_before_its_selection_is_consumed(wake, monkeypatch):  # noqa: F811
    """The serialized staged literal still names its writer after an interruption, before any candidate adopts it."""
    from ouroboros import loop
    from ouroboros.owner_wait import checkpoint_owner_wait
    from tests.test_finish_silent_wake import TASK_ID, _ProcessDied, _resume_in_new_process
    from tests.test_finish_silent_wake import finish as wake_finish

    write_task_result(wake.root, TASK_ID, "running", root_task_id=TASK_ID)
    wake.ctx.task_attempt = 1
    world, saved, consume = _World(monkeypatch), [], loop.finish_completed_stop

    def park(tools, limit, *_):
        assert tools._ctx._completion_request.get("wake_silent") and tools._ctx._delivery_candidate is None
        saved.append(checkpoint_owner_wait(
            tools._ctx, limit.messages, limit.llm_trace, limit.accumulated_usage, limit.round_idx,
            limit.tool_schemas, limit.owner_msg_seen))
        raise _ProcessDied()

    monkeypatch.setattr(loop, "finish_completed_stop", park)
    with pytest.raises(_ProcessDied):
        wake.run([_written(wake, "llm-writer", wake_finish(_REJECTED, silent=True))])
    assert world.checks == world.calls == []
    monkeypatch.setattr(loop, "finish_completed_stop", consume)
    _resume_in_new_process(wake, monkeypatch, saved[0])
    hold_first_delivery(monkeypatch)
    text, usage, _trace, _bus = wake.run([
        _written(wake, "llm-selector", wake_finish(answer_sha256=sha(_REJECTED)), "different/model")])
    assert (text, bool(usage.get("wake_silent")), world.checks, world.calls) == (_FIXED, False, [_REJECTED], [[0]])
    assert list(_rows(wake.root, TASK_ID)) == [mermaid_repair.operation_id(TASK_ID, "answer", "llm-writer", _REJECTED)]


@pytest.mark.parametrize("kind", ["focus", "promoted"])
def test_a_places_own_record_buys_no_repair_and_a_root_it_handed_off_keeps_its_final(focus, monkeypatch,  # noqa: F811
                                                                                     kind):
    """Where a place speaks by its connector's send tool, its focus turn's finish is the record and is never posted
    (``delivery_facts.unposted_record``): no repair is bought for it. A root that place handed off keeps the final its
    Project reads: corrected once."""
    from tests.test_completion_hold_observation import runner
    from tests.test_place_focus import _publish_bridge_send, task_for
    from tests.test_place_reply_revision import promoted

    _publish_bridge_send(monkeypatch, effect="message", target=["channel"], conversation="channel")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setattr("ouroboros.presence_context.confirmed_delivery_receipts", lambda _ctx: frozenset())
    task = task_for(focus) if kind == "focus" else promoted(task_for(focus))
    write_task_result(focus[0], task["id"], "running", root_task_id=task["id"])
    author, world = runner(focus[0], monkeypatch, task_id=task["id"]), _World(monkeypatch)
    author.registry._ctx.task_metadata, author.registry._ctx.task_contract = task["metadata"], task["task_contract"]
    author.registry._ctx.is_direct_chat = kind == "focus"
    # the record note returns its first finish once (``place_reply.prepare_focus_reply``); the next one stands
    text, _usage, _trace = author.run([finish(_REJECTED), lambda: finish(
        answer_sha256=author.registry._ctx._delivery_candidate.content_sha256)])
    assert (text, world.calls) == ((_REJECTED, []) if kind == "focus" else (_FIXED, [[0]]))
