"""A held completion names its deciding branch in one diagnostic events row (issue #2339).

The rows come from the real loop (``run_llm_loop`` with a scripted model) and its real
finalization producers: the selection refusal, the loop's early owner/resume/left-review
branches, the delivery gates, the nudges and the result review. They are read back from the
canonical ``logs/events.jsonl`` through its existing readers (``query_data`` kind=events_log
and the task event replay), also after a split execution drive is removed. Observation decides
nothing: ordinary tool rounds, clean finishes, suppressed nudges and terminal stops write none,
and a hold whose row cannot be written plays out exactly as one that was written.
"""
from __future__ import annotations

import hashlib
import json
import logging
import queue
import shutil
import threading
from types import SimpleNamespace

import pytest

import ouroboros.loop as loop
from ouroboros.delivery_facts import FACTS_NOTED_LINE
from ouroboros.tools.registry import ToolRegistry
from tests._delivery_candidate_shared import holds  # noqa: F401  (the shared rows reader, kept importable from here)
from tests.test_presence_owner_contact import contact_runtime as _contact_runtime
from tests.test_presence_owner_contact import focus  # noqa: F401  (the fixture contact_runtime requests)
from tests.test_presence_owner_stop import owner_stop as _owner_stop  # the public Stop over a live turn

contact_runtime, owner_stop = _contact_runtime, _owner_stop


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def finish(answer=None, *, action="finish", **kw):
    arguments = {"action": action, **kw}
    if answer is not None:
        arguments["answer"] = answer
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": "complete", "type": "function",
        "function": {"name": "finish_task", "arguments": json.dumps(arguments)},
    }]}


def tool_call(name, call_id="work"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": "{}"}}


def act(name, **arguments):
    """One assistant round calling ``name`` with ``arguments``."""
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": name, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def write_round():
    """A round that changes the result (a reviewable write) and leaves it unexamined."""
    return act("write_file", path="report.md", content="Report")


def facts(row):
    return (row["round"], row["origin"], row["reason"], row["subreason"], row["answer_sha256"])


def authored(calls):
    """Each request's assistant turns, tool results and host notices. The per-round facts and
    roster rows are left out: their sampled clock and the other runs they list differ between
    any two runs, as do a tool result's invocation ids and paths beside its content."""
    return [[(row.get("role"), row.get("content"), [c["function"]["name"] for c in row.get("tool_calls") or []])
             for row in call if not row.get("_host_context_kind")] for call in calls]


def runner(root, monkeypatch, *, task_id="author-task"):
    """A direct turn on ``root`` driven by scripted model responses (callables run at their call)."""
    registry = ToolRegistry(repo_dir=root, drive_root=root)
    registry._ctx.is_direct_chat = True
    calls, incoming = [], queue.Queue()

    def run(responses, **kwargs):
        iterator = iter(responses)

        def respond(_llm, messages, *_a, **_kw):
            calls.append(json.loads(json.dumps(messages)))
            response = next(iterator)
            return (response() if callable(response) else response), 0.0

        monkeypatch.setattr(loop, "call_llm_with_retry", respond)
        return loop.run_llm_loop([{"role": "user", "content": "Please help"}], registry,
                                 SimpleNamespace(default_model=lambda: "test-model"), root / "logs",
                                 lambda _text, **_kw: None, incoming, task_id=task_id, drive_root=root, **kwargs)

    return SimpleNamespace(registry=registry, calls=calls, incoming=incoming, root=root, run=run)


@pytest.fixture
def turn(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    return runner(tmp_path, monkeypatch)


def hold_first_delivery(monkeypatch, *, cause="debt"):
    """A delivery-step double that holds the first delivery once. By default a debt that arms selection (the real
    result review holds none since Blocking left the product, so its shown text is kept from being noted); another
    ``cause`` is a result review's outcome shown once, a one-shot fact (``delivery_facts``)."""
    seen = []
    if cause == "debt":
        monkeypatch.setattr("ouroboros.loop_delivery.note_shown_review", lambda *_args: None)

    def review(ctx, content, _trace, hold):
        seen.append(content)
        if len(seen) == 1:
            ctx._completion_hold_cause = cause
            hold(f"[Result review] {cause}.")
        return len(seen) == 1

    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", review)
    return seen


# --- Selection refusals: one row beside the historical trace record ------------------------------

@pytest.mark.parametrize("refusal", ["selection_unavailable", "unobserved_tool_results"])
def test_a_refused_selection_is_one_typed_hold_beside_the_unchanged_trace_record(turn, refusal):
    retained = None
    if refusal == "selection_unavailable":
        first = finish(answer_sha256="0" * 64)
    elif refusal == "unobserved_tool_results":
        turn.registry.override_handler("chat_history", lambda _ctx, **kw: "read result")
        first = finish("Chosen before the result")
        first["tool_calls"].insert(0, tool_call("chat_history", "read"))
        retained = sha("Chosen before the result")  # the selection was retained, then refused

    text, usage, trace = turn.run([first, finish("Now informed")])

    assert text == "Now informed" and len(turn.calls) == 2
    [refused] = trace["completion_refusals"]
    assert set(refused) == {"reason", "request"} and refused["reason"].startswith(refusal)
    [row] = holds(turn.root)
    assert facts(row) == (1, "selection", "selection_refused", refusal, retained)
    assert row["task_id"] == "author-task" and row["execution_id"] == usage["execution_id"]
    assert "candidate_revision" in row and (row["candidate_revision"] is None) is (retained is None)
    assert "Now informed" not in json.dumps(row)


# --- After an accepted selection, and before one -------------------------------------------------

@pytest.mark.parametrize("origin", ["selection", "prose"])
def test_a_real_nudge_hold_names_its_nudge_for_a_selection_and_for_prose(turn, origin):
    first = finish("Answer") if origin == "selection" else {"content": "Answer"}
    text, _usage, trace = turn.run([write_round(), first, finish("Answer")])

    assert text == "Answer" and len(turn.calls) == 3
    assert not trace.get("completion_refusals"), "a selection held after acceptance was not refused"
    [row] = holds(turn.root)
    assert facts(row) == (2, origin, "finalization_nudge", "pre_delivery_notice", sha("Answer"))
    assert row["candidate_revision"] == 1


def test_owner_words_after_an_accepted_selection_hold_it_in_the_loop_owner(turn):
    def answer():
        # Queued while the model call is out: drained after the batch consumed the selection.
        turn.incoming.put({"text": "Also cover the second case.", "msg_id": "owner-2"})
        return finish("Answer predating the owner words")

    text, _usage, trace = turn.run([answer, finish("Now considered")])

    assert text == "Now considered" and len(turn.calls) == 2
    assert not trace.get("completion_refusals"), "an accepted selection, then held, is no refusal"
    [row] = holds(turn.root)
    assert facts(row) == (1, "selection", "owner_input_changed", None, sha("Answer predating the owner words"))
    assert "second case" not in json.dumps(row)


def canonical_holds_now(root):
    """What the canonical events reader returns at this moment (``query_data`` kind=events_log)."""
    from ouroboros.tools.query_data import _query_data
    from ouroboros.tools.registry import ToolContext

    reply = json.loads(_query_data(ToolContext(repo_dir=root, drive_root=root, task_id="reader"), op="jsonl",
                                   kind="events_log",
                                   filter={"field": "checkpoint_kind", "op": "eq", "value": "completion_held"}))
    return [facts(row) for row in reply["data"]] if reply["status"] == "ok" else reply.get("code")


def left_review(turn, wait, park_owner=None):
    """The author's prose answers while a review it left is its intention (set during the model call)."""
    turn.registry._ctx.task_attempt = 1  # the agent sets it; the park's checkpoint names its attempt
    if park_owner is not None:
        turn.registry._ctx.owner_wait_callback = park_owner

    def waiting():
        turn.registry._ctx._left_review_wait = wait
        return {"content": "Waiting for the review I left."}

    return waiting


@pytest.mark.parametrize("case", ["custody_restored", "wake_notice", "settled"])
def test_prose_beside_a_left_review_is_one_hold_naming_its_case_recorded_before_any_wait(turn, monkeypatch, case):
    from ouroboros.review_pause import PROCESS_TOKEN

    wait = {"owner": PROCESS_TOKEN, "binding": "b-1", "surface": "change"}
    if case == "custody_restored":
        wait["owner"] = "another-process"
    elif case == "settled":
        wait.update(done=True, noticed=False, notice="The review settled.")
    elif case == "wake_notice":  # only the wake decision is scripted; its notice and the hold are the park's own
        monkeypatch.setattr("ouroboros.review_waiting.wake_reason", once("mail", ""))
    inside = []

    def park_owner(ctx, checkpoint):  # entered with the task parked on its review
        inside.append((checkpoint["review_binding"], canonical_holds_now(turn.root)))
        ctx._left_review_wait = None  # the wave's notice was read: this park is over
        return ""

    final = finish("Done.") if case == "wake_notice" else {"content": "Done."}  # an explicit completion ends it
    text, _usage, _trace = turn.run([left_review(turn, wait, park_owner), final])

    expected = (1, "prose", "left_review_wait", case, None)
    assert text == "Done." and len(turn.calls) == 2
    assert inside == ([("b-1", [expected])] if case == "parked" else []), "readable while the task is parked"
    assert [facts(row) for row in holds(turn.root)] == [expected], "one row per hold"


def test_a_park_its_owner_ends_keeps_its_recorded_hold(turn):
    from ouroboros.review_pause import PROCESS_TOKEN

    def park_owner(_ctx, _checkpoint):
        raise RuntimeError("the worker ended while parked")

    wait = {"owner": PROCESS_TOKEN, "binding": "b-1", "surface": "change"}
    with pytest.raises(RuntimeError, match="ended while parked"):
        turn.run([left_review(turn, wait, park_owner)])
    assert canonical_holds_now(turn.root) == [(1, "prose", "left_review_wait", "parked", None)]


@pytest.mark.parametrize("came", ["nothing", "a_note", "words", "words_and_a_wrap_up"])
def test_an_answer_a_restart_cut_is_read_by_its_author_before_what_came_since(tmp_path, came):
    """Prose that was ready when the work stopped stands in the saved state, not in the transcript. Nothing came since: it
    goes, and the transcript stays as it was. Something came: its author reads the answer where it was written, then what
    came, then that the answer was not sent. It would otherwise answer the new row alone, and the report would be lost."""
    from ouroboros.loop_completion_schema import drain_before_completion
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {"tool_calls": [], "reasoning_notes": []}
    registry, limit_ctx = _delivery_ctx(tmp_path, trace)
    kept = loop._replace_delivery_candidate(registry, limit_ctx, trace, "The long report.", control="candidate")
    facts_of = {"nothing": {}, "a_note": {"agent_note": True}, "words": {"restored_owner_input_changed": True},
                "words_and_a_wrap_up": {"restored_owner_input_changed": True, "finalize_now": "owner_requested_finalization"}}

    def drain(messages, *_args, **_kwargs):
        if came != "nothing":
            messages.append({"role": "user", "content": "What came since."})
        return dict(facts_of[came])

    before = list(limit_ctx.messages)
    drain_before_completion(registry, limit_ctx, pending_candidate=True, drain=drain)
    if came == "nothing":
        assert limit_ctx.messages == before
        return
    assert limit_ctx.messages[:len(before)] == before
    assert limit_ctx.messages[len(before)] == {"role": "assistant", "content": "The long report."}
    said = "\n".join(str(row["content"]) for row in limit_ctx.messages[len(before) + 1:])
    assert said.count("The answer was not sent.") == 1 and said.index("What came since.") < said.index("Completion held: ")
    assert f"answer_sha256={kept.content_sha256}" in said
    assert ("write the whole answer" in said) is (came == "words"), "a Wrap up's own prompt says how its call answers"


@pytest.mark.parametrize("cause, came", [("owner_input_changed", "mine"), ("owner_input_changed", "carried"),
                                         ("owner_input_changed", "chosen"), ("quiet_selection_lost", "")])
def test_a_resumed_candidate_hold_is_attributed_to_the_resume(tmp_path, cause, came):
    from ouroboros.loop_messages import owner_source_sha256, void_unread_answers
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {"tool_calls": [], "reasoning_notes": []}
    registry, limit_ctx = _delivery_ctx(tmp_path, trace)
    candidate = loop._replace_delivery_candidate(registry, limit_ctx, trace, "Saved answer", control="candidate")
    if came == "mine":
        candidate.owner_source_sha256 = owner_source_sha256(registry._ctx)
        registry._ctx._owner_directives = [{"source": "owner", "content": "A newer requirement"}]
    elif came:  # a row carried to a helper moves no hash: the drain that showed it marked the answer
        void_unread_answers(registry._ctx)
        if came == "chosen":  # its finish, whose diagram repair was cut
            registry._ctx._completion_selected = {"action": "finish", "answer_sha256": candidate.content_sha256}
    else:
        candidate.quiet = True  # a wake's silent selection, lost with its execution id

    assert loop._finalize_loop_candidate(None, limit_ctx, registry, lambda *_a, **_k: None,
                                         resume_candidate=True) is None

    # The next words are the model's own again: an older choice never ends the work over them, and it is told so.
    assert getattr(registry._ctx, "_completion_selected", None) is None
    assert ("The answer was not sent." in str(limit_ctx.messages)) is bool(came)
    [row] = holds(tmp_path)
    assert facts(row) == (1, "resume", cause, None, sha("Saved answer"))
    assert row["task_id"] == "parent1" and row["candidate_revision"] == candidate.revision


def test_a_selection_a_note_holds_takes_its_decision_over_a_running_review_with_it(tmp_path):
    """A finish chosen over a running review was cut by a restart and is held for an agent's note alone. The next answer
    may be another one: it needs a decision of its own, and no selection is owed for it, a second restart included."""
    from ouroboros.loop_completion_schema import hold_selection_for_context
    from tests.test_acceptance_preparation_loop import _delivery_ctx

    trace = {"tool_calls": [], "reasoning_notes": []}
    registry, limit_ctx = _delivery_ctx(tmp_path, trace)
    candidate = loop._replace_delivery_candidate(registry, limit_ctx, trace, "Answer A", control="selected")
    registry._ctx._completion_selected = {"action": "finish", "pending_review": "finish"}
    registry._ctx._acceptance_pending_review_choice = "finish"
    hold_selection_for_context(registry, limit_ctx, origin="selection", arm=False)
    assert registry._ctx._completion_selected is None and registry._ctx._acceptance_pending_review_choice == ""
    assert candidate.finalization_control == "candidate" and not registry._ctx._delivery_control_required


def test_a_later_hold_names_the_current_candidate_never_an_earlier_held_response(turn, monkeypatch):
    seen = hold_first_delivery(monkeypatch)
    interim, held_hash = "Interim, unselected", []

    def select_interim():
        held_hash.append(turn.registry._ctx._completion_held_sha256)  # what round 3 decided beside
        return finish(answer_sha256=sha(interim))

    text, _usage, _trace = turn.run([{"content": "Report"}, {"content": interim},
                                     finish(answer_sha256="0" * 64), select_interim])

    assert text == interim and seen == ["Report", interim] and len(turn.calls) == 4
    assert [facts(row) for row in holds(turn.root)] == [
        (1, "prose", "result_review", "debt", sha("Report")),
        (2, "prose", "selection_required", None, sha("Report")),
        (3, "selection", "selection_refused", "selection_unavailable", sha("Report")),
    ]
    assert held_hash == [sha(interim)], "the held response's hash was live, and no row borrowed it"


def once(value, otherwise):
    """A gate predicate that decides ``value`` on its first call and ``otherwise`` after it."""
    seen = []

    def gate(*_a, **_k):
        seen.append(1)
        return value if len(seen) == 1 else otherwise

    return gate


@pytest.mark.parametrize("reason", ["plan_gate", "focus_reply_refused", "admission_seal", "owner_followup"])
def test_each_delivery_gate_names_itself_in_its_hold(turn, monkeypatch, reason):
    """The gate's decision is scripted once (the owner follow-up is a real admission drain); the
    branch it takes, its host rows and the row it writes are the production ones."""
    answer, origin, script = "Answer", "prose", [{"content": "Answer"}, finish("Answer")]
    if reason == "plan_gate":
        monkeypatch.setattr(loop, "_enforce_plan_gate", once(True, False))
    elif reason == "subagent_handoff":
        monkeypatch.setattr(loop, "_compute_subagent_handoff", once("A child finished.", ""))
    elif reason == "focus_reply_refused":
        monkeypatch.setattr("ouroboros.place_reply.prepare_focus_reply", once((False, "[SYSTEM NOTICE] Not here."), (True, "")))
    elif reason == "admission_seal":  # a held stop is selected again only by a later model round
        answer, origin = "Partial", "selection"
        script = [finish("Partial", action="stop", rationale="Unfinished")] * 2
        monkeypatch.setattr("ouroboros.loop_delivery._seal_admission_before_delivery", once(False, True))
    else:
        turn.registry._ctx.owner_message_admission_lock = threading.Lock()
        turn.registry._ctx.owner_message_admission_agent = SimpleNamespace(
            _accepting_owner_messages=True, _busy=False, _current_task_id="")

        def answered():  # the owner writes while this answer is out; its admission close drains them
            turn.incoming.put({"text": "One more thing.", "msg_id": "owner-3"})
            return {"content": "Answer"}

        script = [answered, {"content": "Answer"}]

    text, _usage, _trace = turn.run(script)

    assert text == answer and len(turn.calls) == len(script)
    assert [facts(row) for row in holds(turn.root)] == [(1, origin, reason, None, sha(answer))]
    if reason == "owner_followup":  # nobody saw that answer: an author who is not told answers the new words alone
        said = "\n".join(str(row.get("content")) for row in turn.calls[1])
        assert (said.index("Answer") < said.index("One more thing.") < said.index("The answer was not sent. It is kept as "
                f"answer_sha256={sha(answer)}. Your next answer needs no separate selection: write the whole answer."))


def test_a_refused_stop_reply_waits_for_a_later_model_round(turn, monkeypatch):
    """A stop whose reply the place's check refuses is held, never republished by the host (CAD group, 04.11
    20:57:04 → 20:57:34): nothing is offered again until the next model round selects the stop, and that round's
    identical stop is delivered."""
    offered = []

    def prepare(_ctx, _text, quiet=False):
        offered.append(len(turn.calls))  # how many model rounds had run when the reply was offered
        return (False, "[SYSTEM NOTICE] Not here.") if len(offered) == 1 else (True, "")

    monkeypatch.setattr("ouroboros.place_reply.prepare_focus_reply", prepare)
    text, _usage, _trace = turn.run([finish("Partial", action="stop", rationale="Unfinished")] * 2)
    assert text == "Partial" and len(turn.calls) == 2
    assert offered == [1, 2]
    assert [facts(row) for row in holds(turn.root)] == [(1, "selection", "focus_reply_refused", None, sha("Partial"))]


@pytest.mark.parametrize("action", ["stop", "finish"])
@pytest.mark.parametrize("standing", ["addressed", "context"])
def test_a_ready_selection_is_held_once_for_an_addressed_carried_row_and_stands_for_a_context_row(tmp_path, monkeypatch,
                                                                                                  standing, action):
    """My human's words reach a helper while the call that finishes it is being written. Addressed to its work, they are
    read before the selected answer leaves, a stop at its own drain and a finish at the round top: the selection is
    cleared, the hold is observed once and the next round reads the row. Context lets the selection stand. The owner
    corpus and its acknowledgement hash are unchanged either way (the row enters no corpus)."""
    from ouroboros.loop_messages import owner_source_sha256
    from tests.test_helper_owner_words_flow import _carried_line, _carried_mail, _late_row

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    turn = runner(tmp_path, monkeypatch, task_id="helper")
    turn.registry._ctx.is_direct_chat = False
    turn.registry._ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    turn.registry._ctx.owner_message_admission_lock = threading.Lock()
    turn.registry._ctx.owner_message_admission_agent = SimpleNamespace(_busy=True, _current_task_id="helper",
                                                                        _accepting_owner_messages=True)
    row, address = _late_row(tmp_path)
    before = []

    def select(text):
        return finish(text, action=action, **({"rationale": "Unfinished"} if action == "stop" else {}))

    def first():
        before.append((owner_source_sha256(turn.registry._ctx), json.dumps(turn.registry._ctx._owner_directives, default=str)))
        _carried_mail(tmp_path, "helper", row, address, went_to="" if standing == "addressed" else "sibling")
        return select("Written before the correction")

    text, _usage, trace = turn.run([first, select("Written after it")])

    assert (owner_source_sha256(turn.registry._ctx), json.dumps(turn.registry._ctx._owner_directives, default=str)) == before[0]
    assert (trace.get("task_completion") or {}).get("action") == (action if action == "stop" else None)
    if standing == "context":
        assert text == "Written before the correction" and len(turn.calls) == 1 and holds(tmp_path) == []
        return
    assert text == "Written after it" and len(turn.calls) == 2
    [held] = holds(tmp_path)
    assert facts(held) == (1, "selection", "owner_followup", "owner_carried", sha("Written before the correction"))
    said = "\n".join(str(m.get("content")) for m in turn.calls[1])  # the words, why the answer waits, and its hash
    assert (said.index(_carried_line(row, address))
            < said.index("Completion held: new words for this work arrived after this answer was prepared")
            < said.index("The complete answer is retained as " + sha("Written before the correction")))


@pytest.mark.parametrize("form", ["prose", "finish", "stop", "beside-a-read"])
@pytest.mark.parametrize("words, pressed", [("mine", "stop_now"), ("mine", "wrap_up"), ("mine", "wrap_up_unanswered"),
                                            ("carried", "wrap_up"), ("carried", "wrap_up_unanswered")])
def test_a_stop_pressed_beside_new_words_still_ends_the_work_whichever_drain_reads_both(tmp_path, monkeypatch, form, words,
                                                                                       pressed):
    """My human writes and presses Stop now or Wrap up while the answer is being written. The closing drain of a prose
    answer, the round top after a finish and a stop's own drain each read both at once and nothing repeats the control:
    Stop now ends the turn with no further call, and the wrap-up's one call reads the words before anything leaves. So
    it does for an answer that was kept but not chosen, because its batch also read something. Where that call gives
    nothing, the older answer still goes, to its human or to the parent, and says what it has not read; a program gets
    the line of the answer that read the words, or none."""
    from ouroboros import cancel_intents
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION, selected_final_answer
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN, owner_stop_control_id
    from tests.test_helper_owner_words_flow import LATEST, _carried_mail, _late_row

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    task = "helper" if words == "carried" else "author-task"
    turn = runner(tmp_path, monkeypatch, task_id=task)
    if words == "carried":
        turn.registry._ctx.is_direct_chat = False
        turn.registry._ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    turn.registry._ctx.owner_message_admission_lock = threading.Lock()
    turn.registry._ctx.owner_message_admission_agent = SimpleNamespace(_busy=True, _current_task_id=task,
                                                                        _accepting_owner_messages=True)
    said = LATEST if words == "carried" else "And leave the prices out."
    older, newer = "Before the words.\nFINAL ANSWER: 100", "After the words.\nFINAL ANSWER: 80"

    def first():
        if words == "carried":
            _carried_mail(tmp_path, task, *_late_row(tmp_path), went_to="")
        else:
            assert write_owner_message(tmp_path, said, task)
        if pressed == "stop_now":
            assert write_owner_message(tmp_path, REASON_OWNER_STOPPED_DIRECT_TURN, task, kind=KIND_FINALIZE_NOW)
        else:
            intent = cancel_intents.request_cancel(tmp_path, task, requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
            assert write_owner_message(tmp_path, REASON_OWNER_REQUESTED_FINALIZATION, task, kind=KIND_FINALIZE_NOW,
                                       msg_id=owner_stop_control_id(intent))
        if form == "prose":
            return {"content": older}
        chosen = finish(older, action="stop" if form == "stop" else "finish",
                        **({"rationale": "Unfinished"} if form == "stop" else {}))
        if form == "beside-a-read":
            chosen["tool_calls"].insert(0, tool_call("chat_history"))
        return chosen

    unanswered = pressed == "wrap_up_unanswered"
    text, usage, trace = turn.run([first, {"content": "" if unanswered else newer},
                                   {"content": "One more ordinary round."}])

    assert usage["reason_code"] == REASON_OWNER_REQUESTED_FINALIZATION
    assert selected_final_answer(text, trace) == ("80" if pressed == "wrap_up" else "")
    if pressed == "stop_now":
        assert len(turn.calls) == 1 and "no further work was done" in text
        return
    assert len(turn.calls) == 2
    if unanswered and words == "mine":  # the host's own line, over the answer it could not have renewed
        assert text.startswith("⚠️ The owner requested finalize-then-stop; no final answer could be produced")
        assert text.endswith("written before the newest words arrived:\n\n> Before the words.\n> FINAL ANSWER: 100")
    else:
        assert text == (older if unanswered else newer)
        assert ("it has not read them" in str(usage.get("terminal_host_notice"))) is unanswered
    last = json.dumps(turn.calls[1], ensure_ascii=False)
    assert said in last and "[OWNER_STOP]" in last
    assert "[SYSTEM NOTICE] Completion held: " in last, "whichever drain held it, its author is told"
    assert "Your next answer needs no separate selection" not in last, "the wrap-up's own prompt says how to answer"


def test_words_carried_into_a_cut_wait_are_read_before_a_helpers_kept_answer_leaves(tmp_path, monkeypatch):
    """A helper kept an answer and waits for its next call. My human's correction and their Wrap up arrive together and
    cut that wait: its one last call reads the correction, and the older answer does not leave in its place."""
    from ouroboros import cancel_intents
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from supervisor.owner_stop import owner_stop_control_id
    from tests.test_helper_owner_words_flow import LATEST, _carried_mail, _late_row

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    turn = runner(tmp_path, monkeypatch, task_id="helper")
    turn.registry._ctx.is_direct_chat = False
    turn.registry._ctx.task_metadata = {"delegation_role": "subagent", "root_task_id": "root", "parent_task_id": "root"}
    kept = finish("Before the words.")
    kept["tool_calls"].insert(0, tool_call("chat_history"))  # beside a read it is kept and not chosen

    def cut():
        _carried_mail(tmp_path, "helper", *_late_row(tmp_path), went_to="")
        intent = cancel_intents.request_cancel(tmp_path, "helper", requested_stop_policy=cancel_intents.STOP_POLICY_FINALIZE)
        assert write_owner_message(tmp_path, REASON_OWNER_REQUESTED_FINALIZATION, "helper", kind=KIND_FINALIZE_NOW,
                                   msg_id=owner_stop_control_id(intent))
        raise ModelWaitInterrupted("finalize_requested")

    text, usage, _trace = turn.run([kept, cut, {"content": "After the words."}])
    assert text == "After the words." and usage["reason_code"] == REASON_OWNER_REQUESTED_FINALIZATION
    assert len(turn.calls) == 3 and LATEST in json.dumps(turn.calls[2], ensure_ascii=False)


# --- Review answers settled since the mind's last read reach it before delivery (cec586e9) ------

REFUTATION = "o1: the parser already reads fenced JSON"


def review_settles(monkeypatch):
    """The review history producer as the loop calls it: one new index row per settled answer, never twice."""
    from ouroboros.review_history_view import REVIEW_CONTEXT_INDEX_KEY

    meta = {"family": "plan", "repo_root": "", "sha256": "decisions-1", "visible_sha256": "v1"}

    def updates(ctx, *, families=None, messages=(), selection=None):
        pending = families if families is not None else getattr(ctx, "_pending_review_context", {})
        if not pending or any(row.get(REVIEW_CONTEXT_INDEX_KEY) == meta for row in messages):
            return []
        return [{"role": "user", "content": "[Current review decisions] " + REFUTATION, REVIEW_CONTEXT_INDEX_KEY: dict(meta)}]

    monkeypatch.setattr("ouroboros.review_history_view.review_context_updates", updates)


def settle_during(turn, response):
    """A council seat settles while this model call is out (the hook queues the author's update)."""
    def call():
        turn.registry._ctx._pending_review_context = {"plan": ""}
        return response
    return call


@pytest.mark.parametrize("origin", ["selection", "prose"])
def test_review_answers_settled_during_the_final_call_are_read_before_delivery(turn, monkeypatch, origin):
    review_settles(monkeypatch)
    first = finish("Answer before the review") if origin == "selection" else {"content": "Answer before the review"}

    text, _usage, _trace = turn.run([settle_during(turn, first), finish("Answer after the review")])

    assert text == "Answer after the review" and len(turn.calls) == 2
    assert REFUTATION in json.dumps(turn.calls[1]), "the second call reads the settled answer"
    assert [facts(row) for row in holds(turn.root)] == [(1, origin, "review_update", None, sha("Answer before the review"))]


@pytest.mark.parametrize("origin", ["selection", "prose"])
def test_review_answers_the_mind_already_read_hold_nothing(turn, monkeypatch, origin):
    review_settles(monkeypatch)
    turn.registry.override_handler("chat_history", lambda _ctx, **kw: "history")
    work = {"content": None, "tool_calls": [tool_call("chat_history")]}
    final = finish("Answer") if origin == "selection" else {"content": "Answer"}

    text, _usage, _trace = turn.run([settle_during(turn, work), final])

    assert text == "Answer" and len(turn.calls) == 2
    assert REFUTATION in json.dumps(turn.calls[1]), "the rows reached the call that wrote the final"
    assert holds(turn.root) == []


@pytest.mark.parametrize("case", ["author_stop", "owner_hurry", "plan_gate_first"])
def test_stop_and_hurry_deliver_and_the_plan_gate_keeps_its_place(turn, monkeypatch, case):
    review_settles(monkeypatch)
    answer = finish("Partial", action="stop", rationale="Unfinished") if case == "author_stop" else finish("Answer")

    def call():  # the seat settles, and the owner hurries, while the final call is out
        turn.registry._ctx._pending_review_context = {"plan": ""}
        if case == "owner_hurry":
            turn.registry._ctx._owner_hurry_latch = {"mailbox_id": "hurry-1"}
        return answer

    script = [call]
    if case == "plan_gate_first":
        monkeypatch.setattr(loop, "_enforce_plan_gate", once(True, False))
        script.append(finish("Answer"))

    text, _usage, _trace = turn.run(script)

    assert len(turn.calls) == len(script) and text in {"Partial", "Answer"}
    expected = [(1, "selection", "plan_gate", None, sha("Answer"))] if case == "plan_gate_first" else []
    assert [facts(row) for row in holds(turn.root)] == expected


# --- What is not a hold -------------------------------------------------------------------------

@pytest.mark.parametrize("script", ["tool_round_then_plain_final", "author_stop", "suppressed_nanny_nudge"])
def test_ordinary_work_finishes_and_suppressed_nudges_write_no_hold(turn, script):
    responses = {
        "tool_round_then_plain_final": [{"content": None, "tool_calls": [tool_call("chat_history")]},
                                        {"content": "Done."}],
        "voluntary_finish": [finish("Hi")],
        "plain_final": [{"content": "Plain answer."}],
        "author_stop": [finish("Partial", action="stop", rationale="Not finished.")],
        "receipt_sibling": [finish("The asked fact")],
        "suppressed_nanny_nudge": [{"content": "Done by my own calls."}],
    }[script]
    if script == "tool_round_then_plain_final":
        turn.registry.override_handler("chat_history", lambda _ctx, **kw: "history")
    if script == "receipt_sibling":
        turn.registry.override_handler("update_scratchpad", lambda _ctx, **kw: "written")
        responses[0]["tool_calls"].insert(0, {"id": "note", "type": "function", "function": {
            "name": "update_scratchpad", "arguments": json.dumps({"content": "Next: the docs"})}})
    if script == "suppressed_nanny_nudge":  # a nanny finishing by its own calls: no open run, no child, no effect
        turn.registry._ctx._nanny_route_dispatched = True
        turn.registry._ctx.task_contract = {"disabled_tools": ["delegate_start"]}

    text, _usage, trace = turn.run(responses)

    assert len(turn.calls) == len(responses) and text
    assert not trace.get("completion_refusals")
    assert holds(turn.root) == []


def test_an_owner_hard_stop_of_a_direct_turn_is_a_terminal_not_a_hold(turn):
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, write_owner_message
    from ouroboros.tools.control_runtime import _finish_task
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    def stop(ctx, **kw):
        result = _finish_task(ctx, **kw)
        write_owner_message(turn.root, REASON_OWNER_STOPPED_DIRECT_TURN, "author-task", kind=KIND_FINALIZE_NOW)
        return result

    turn.registry.override_handler("finish_task", stop)
    text, usage, _trace = turn.run([finish("Selected partial", action="stop", rationale="Unfinished")])
    assert text == "Selected partial" and usage["reason_code"] == "owner_requested_finalization"
    assert holds(turn.root) == []


def test_a_presence_answer_met_by_stop_now_is_a_terminal_not_a_hold(owner_stop, monkeypatch):
    """A real Place focus turn: its final answer meets the owner's Stop now at the closing admission."""
    from ouroboros.presence_runner import PresenceTurnError
    from tests.test_presence_contact_wait import start
    from tests.test_presence_owner_stop import LATE_ANSWER, _scripted

    r, press = owner_stop
    stops = {}
    h, generated = _scripted(monkeypatch, r, lambda task_id: stops.setdefault("stop", press(task_id, cascade=False)),
                             {"content": LATE_ANSWER, "tool_calls": []})
    with pytest.raises(PresenceTurnError) as stopped:
        start(r, h).result.result(timeout=90)

    assert stopped.value.code == "presence_turn_cancelled" and stops["stop"].status_code == 202 and generated == [1]
    task_id = h.agents[0].tools._ctx.task_id
    rows = [json.loads(line) for path in r.root.rglob("events.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()]
    assert any(row.get("task_id") == task_id for row in rows), "the scanned logs hold this turn's own rows"
    assert [row for row in rows if row.get("checkpoint_kind") == "completion_held"] == []


# --- The canonical plane outlives a split execution drive ---------------------------------------

def test_a_split_child_hold_survives_its_drive_removal_in_both_canonical_readers(tmp_path, monkeypatch):
    from ouroboros.gateway.task_events import iter_task_events
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.query_data import _query_data
    from ouroboros.tools.registry import ToolContext
    from supervisor.log_addressing import TurnEventQueue

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    canonical = tmp_path / "data"
    child = canonical / "state" / "headless_tasks" / "child-task" / "data"
    (child / "logs").mkdir(parents=True)
    lineage = {"parent_task_id": "root-task", "root_task_id": "root-task", "delegation_role": "subagent"}
    write_task_result(canonical, "root-task", "running")
    write_task_result(canonical, "child-task", "running", child_drive_root=str(child), **lineage)
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=child)
    registry._ctx.budget_drive_root = str(canonical)
    registry._ctx.task_metadata = {"budget_drive_root": str(canonical), **lineage}
    live = queue.Queue()
    frames = TurnEventQueue(live, "child-task", None, lineage=lineage, direct_chat=False, telemetry_only=True)
    responses = iter([finish(answer_sha256="0" * 64), finish("Child answer")])
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (next(responses), 0.0))

    text, _usage, _trace = loop.run_llm_loop(
        [{"role": "user", "content": "Do the child work"}], registry, SimpleNamespace(default_model=lambda: "m"),
        child / "logs", lambda _text, **_kw: None, queue.Queue(), task_id="child-task", drive_root=child,
        event_queue=frames)

    assert text == "Child answer"
    assert holds(child) == [], "one row in one plane: the execution drive keeps no copy"
    [written] = holds(canonical)
    assert {key: written[key] for key in ("task_id", *lineage)} == {"task_id": "child-task", **lineage}
    assert facts(written) == (1, "selection", "selection_refused", "selection_unavailable", None)
    shutil.rmtree(child)
    assert not child.exists()

    reader = ToolContext(repo_dir=tmp_path, drive_root=canonical, task_id="root-task")
    reply = json.loads(_query_data(reader, op="jsonl", kind="events_log",
                                   filter={"field": "checkpoint_kind", "op": "eq", "value": "completion_held"}))
    assert reply["status"] == "ok" and reply["data"] == [written]
    for task in ("child-task", "root-task"):
        replayed = [event["data"] for event in iter_task_events(canonical, task)
                    if event["type"] == "task_checkpoint" and event["data"].get("checkpoint_kind") == "completion_held"]
        assert replayed == [written], task


# --- Observation decides nothing ----------------------------------------------------------------

@pytest.mark.parametrize("failure", ["emitter_raises", "events_log_unwritable"])
def test_an_unrecorded_hold_plays_out_exactly_as_a_recorded_one(tmp_path, monkeypatch, caplog, failure):
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    # The pre-delivery notice holds the draft (a written result nothing examined); a stale selector is refused,
    # which arms selection, so interim prose is then no selection.
    script = [write_round(), {"content": "Draft"}, finish(answer_sha256="0" * 64), {"content": "Interim."},
              finish("Final")]
    recorded_root, failing_root = tmp_path / "recorded", tmp_path / "failing"

    def written(_ctx, *, _resolved_binding=None, **_kwargs):  # the same tool row in both runs
        return "written"

    recorded = runner(recorded_root, monkeypatch)
    recorded.registry.override_handler("write_file", written)
    expected = recorded.run(list(script))
    assert [row["reason"] for row in holds(recorded_root)] == [
        "finalization_nudge", "selection_refused", "selection_required"]

    if failure == "emitter_raises":
        real = loop._emit_checkpoint_event

        def emit(event_queue, task_id, drive_logs, data):
            if data.get("checkpoint_kind") == "completion_held":
                raise RuntimeError("observation sink down")
            return real(event_queue, task_id, drive_logs, data)

        monkeypatch.setattr(loop, "_emit_checkpoint_event", emit)
    else:
        (failing_root / "logs" / "events.jsonl").mkdir(parents=True)  # no row can be appended there
    failing = runner(failing_root, monkeypatch)
    failing.registry.override_handler("write_file", written)
    with caplog.at_level(logging.WARNING):
        observed = failing.run(list(script))

    assert observed[0] == expected[0] == "Final" and len(failing.calls) == len(recorded.calls) == 5
    assert observed[2]["completion_refusals"] == expected[2]["completion_refusals"]
    assert authored(failing.calls) == authored(recorded.calls), "the same model requests, round for round"
    disclosed = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    if failure == "emitter_raises":
        assert disclosed.count("Completion hold of author-task was not observed") == 3
        assert holds(failing_root) == []
    else:
        assert any("events.jsonl" in message for message in disclosed), "the failed append is logged"
        assert (failing_root / "logs" / "events.jsonl").is_dir(), "and nothing was written elsewhere instead"


# --- The producers name their causes -------------------------------------------------------------

def _nudge_case(case, tmp_path, monkeypatch):
    ctx = SimpleNamespace(drive_root=tmp_path, task_contract={}, task_metadata={})
    trace = {"reasoning_notes": [], "tool_calls": []}
    content = "done"
    monkeypatch.setattr(loop, "_skill_finalization_message", lambda *_a, **_k: "")
    if case == "authoring_handover":
        trace["tool_calls"] = [{"tool": "read_file", "status": "ok"}]
        ctx._authoring_handover = {"tool_calls_at_handover": 1, "from_model": "a", "to_model": "b"}
    elif case == "skill_not_finalized":
        monkeypatch.setattr(loop, "_skill_finalization_message", lambda *_a, **_k: "⚠️ SKILL_NOT_FINALIZED: x")
    elif case == "pre_delivery_notice":  # a written result nothing examined since
        trace["tool_calls"] = [{"tool": "write_file", "status": "ok", "args": {"path": "report.md"}}]
    elif case == "final_answer_marker":
        ctx.task_contract = {"answer_protocol": "final_answer_line"}
        trace["tool_calls"] = [{"tool": "read_file", "status": "ok"}]
    return SimpleNamespace(_ctx=ctx), trace, content


@pytest.mark.parametrize("case", ["pre_delivery_notice"])
def test_each_finalization_nudge_names_its_own_hold_cause(tmp_path, monkeypatch, case):
    tools, trace, content = _nudge_case(case, tmp_path, monkeypatch)
    assert loop._maybe_inject_finalization_nudges(tools, tmp_path, "t", trace, content, []) is True
    assert getattr(tools._ctx, "_completion_hold_cause", None) == case
    from ouroboros.loop_delivery import _hold_cause

    assert _hold_cause(tools._ctx) == case and _hold_cause(tools._ctx) == "", "read once"


def _check(code, tag="a", *, kind="explicit_command"):
    """A recorded command check exiting ``code``; another ``tag`` is another check."""
    import sys

    return act("verify_and_record", contract_kind=kind,
               check=[sys.executable, "-c", f"raise SystemExit({code})  # {tag}"])


def _declared():
    return act("verify_and_record", contract_kind="no_visible_machine_contract", check="read it through")


def _missing():
    return act("verify_and_record", contract_kind="artifact_observation", artifact_paths=["nowhere.md"])


# After the write: the rounds up to the delivered answer (built per run); the door's holds in order; whether the
# record keeps ``receipt_absent``; how many checks passed after the red one the record keeps (None: it keeps none).
_DOOR_CASES = {
    "nothing": (lambda: [finish("Answer"), finish("Answer")], ["pre_delivery_notice"], True, None),
    "declared": (lambda: [_declared(), finish("Answer"), finish("Answer")], ["pre_delivery_notice"], True, None),
    "result_review": (lambda: [act("review_change", subject="result"), finish("Answer")], [], False, None),
    "green_check": (lambda: [_check(0), finish("Answer")], [], False, None),
    "green_check_padded": (lambda: [_check(0, kind=" explicit_command "), finish("Answer")], [], False, None),
    "red_check": (lambda: [_check(1), finish("Answer"), finish("Answer")], ["red_check_notice"], False, 0),
    "red_then_declared": (lambda: [_check(1), _declared(), finish("Answer"), finish("Answer")],
                          ["red_check_notice"], False, 0),
    "red_then_other_green": (lambda: [_check(1), _check(0, "b"), finish("Answer")], [], False, 1),
    "red_then_stop": (lambda: [_check(1), finish("Answer", action="stop", rationale="Unfinished")], [], False, 0),
    # One door, one return: the red check is said once, in the unexamined result's "Recorded about it".
    "red_then_write": (lambda: [_check(1), act("write_file", path="report.md", content="Report 2"), finish("Answer"),
                                finish("Answer")], ["pre_delivery_notice"], True, 0),
    "missing_after_write": (lambda: [_missing(), finish("Answer"), finish("Answer")], ["pre_delivery_notice"], True, 0),
    # Each part returns once, in either order: the edit after the red notice leaves the result unexamined.
    "red_notice_then_write": (lambda: [_check(1), finish("Answer"), act("write_file", path="report.md", content="Report 2"),
                                       finish("Answer"), finish("Answer")], ["red_check_notice", "pre_delivery_notice"], True, 0),
    # A check that fails after the first notice is news: the second return, and the last (owner 15.11).
    "notice_then_red": (lambda: [finish("Answer"), _missing(), finish("Answer"), _missing(), finish("Answer")],
                        ["pre_delivery_notice", "red_check_notice"], True, 0),
}


@pytest.mark.parametrize("case", list(_DOOR_CASES))
def test_the_finish_door_returns_an_unexamined_result_and_a_red_last_check_once_each(turn, monkeypatch, case):
    """The finish door states two facts, each once per execution, and the next finish is accepted. A written result
    nothing examined since its last change (audit 11.11, item 18): an executed check, a red one too, or a result
    review asked for after the last change examined it, while a declaration that nothing is machine-checkable examines
    nothing. A last recorded check that did not pass with none passed since (owner 15.11: on a failure, a chance to
    correct it): a command or a path observation; a later pass of any check, an author stop and no check at all
    leave the door silent, and a declaration after the failure does not. The record keeps the red check either way,
    with how many checks passed after it."""
    from ouroboros.outcomes import apply_receipt_absent_flag, derive_loop_outcome

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))  # the check runs, unjudged
    rounds, held, unexamined, passed_after = _DOOR_CASES[case]
    rounds = rounds()
    if case == "result_review":  # the request is what the record reads; its panel does not run here
        turn.registry.override_handler("review_change", lambda _ctx, **_kw: json.dumps({"status": "requested"}))
    script = [write_round(), *rounds]

    text, usage, trace = turn.run(script)

    assert text == "Answer" and len(turn.calls) == len(script), "every scripted round ran, and the last one delivered"
    assert [(row["reason"], row["subreason"]) for row in holds(turn.root)] == [("finalization_nudge", cause) for cause in held]
    reminders = [row["content"] for row in turn.calls[-1] if str(row.get("content") or "").startswith("[SYSTEM REMINDER]")]
    said = sum(text.count("The last recorded check did not pass, and no recorded check has passed since.")
               for text in reminders)  # the door's own statement
    in_record = sum(text.count("the last recorded check did not pass (") for text in reminders)
    in_record_line = case in {"red_then_write", "missing_after_write", "red_notice_then_write"}
    assert (said, in_record) == ("red_check_notice" in held, in_record_line), reminders
    if case == "red_check":  # the cause, and the sentence the owner's details will carry
        assert "exit code 1), and none" not in reminders[0] and "The last recorded check did not pass (exit code 1)" in reminders[0]
    if case == "missing_after_write":  # the host's own words for a check that ran no command, never dressed as one
        assert "did not pass (path observation — missing: nowhere.md (resolved as " in reminders[0]
        assert str(turn.root / "nowhere.md") + ")), and none has passed since" in reminders[0], "where the host looked"
    outcome = derive_loop_outcome(text, usage, trace)
    apply_receipt_absent_flag(outcome, trace, turn.root, "author-task")
    if case == "green_check_padded":
        [check] = [row for row in trace["tool_calls"] if row["tool"] == "verify_and_record"]
        assert check["args"]["contract_kind"] == " explicit_command " and check["is_error"] is False
        [receipt] = trace["verification_receipts"]
        assert (receipt["contract_kind"], receipt["status"]) == ("explicit_command", "pass")
    objective = outcome["outcome_axes"]["objective"]
    warnings = objective.get("warnings") or []
    assert ("receipt_absent" in warnings) is unexamined, warnings
    assert ("verification_red_unreconciled" in warnings) is (passed_after is not None), warnings
    assert (objective.get("verification_red") or {}).get("passed_after") == passed_after and "check" not in (
        objective.get("verification_red") or {}), "the task row keeps the fact, the receipt keeps the command"


@pytest.mark.parametrize("case", ["unknown-primary", "confirmed-red", "cmp-timeout"])
def test_finish_distinguishes_unknown_primary_from_check_verdict(turn, monkeypatch, case):
    import subprocess

    from ouroboros.outcomes import apply_receipt_absent_flag, derive_loop_outcome
    from ouroboros.workspace_executor import ExecutorResult

    seen = []

    def execute(_ctx, cmd, _cwd, timeout, **_kwargs):
        seen.append(cmd[0])
        if cmd[0] == "cmp":
            raise subprocess.TimeoutExpired(cmd, timeout)
        return ExecutorResult(int(case == "confirmed-red"), "example output: check_unconfirmed=true",
                              operation_outcome="unknown" if case == "unknown-primary" else "completed")

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr("ouroboros.tools.shell._executor_can_run_cwd", lambda *_a, **_k: True)
    monkeypatch.setattr("ouroboros.workspace_executor.execute", execute)
    (turn.root / "mirror.md").write_text("Report", encoding="utf-8")
    unexamined = case == "unknown-primary"
    match = ({"expected_match": "bytes_equal", "artifact_paths": ["report.md", "mirror.md"]}
             if case != "confirmed-red" else {})
    script = [write_round(), act("verify_and_record", contract_kind="explicit_command", check=["fixture-check"], **match),
              act("verify_and_record", contract_kind="artifact_observation", artifact_paths=["report.md"]), finish("Answer")]
    if unexamined:
        script.append(finish("Answer"))
    text, usage, trace = turn.run(script)
    assert text == "Answer"
    assert seen == (["fixture-check", "cmp", "sh", "sh"] if case == "cmp-timeout" else ["fixture-check"])
    assert [row["subreason"] for row in holds(turn.root)] == (["pre_delivery_notice"] if unexamined else [])
    command = next(row for row in trace["tool_calls"] if row["tool"] == "verify_and_record")
    assert command["is_error"] is False
    fact = command["tool_result_meta"]["verification"]
    assert fact["status"] == "fail" and (fact.get("check_unconfirmed") is True) is unexamined
    outcome = derive_loop_outcome(text, usage, trace)
    apply_receipt_absent_flag(outcome, trace, turn.root, "author-task")
    failed, observed = trace["verification_receipts"]
    assert (observed["status"], observed["paths"]) == ("observed", ["report.md"])
    assert failed["returncode"] == {"unknown-primary": None, "confirmed-red": 1, "cmp-timeout": 0}[case]
    assert fact.get("comparison_cause") == failed.get("comparison_cause") == ("timeout" if case == "cmp-timeout" else None)
    objective = outcome["outcome_axes"]["objective"]
    assert ("receipt_absent" in objective["warnings"]) is unexamined
    assert objective["verification_red"]["passed_after"] == 1
    if unexamined:
        reminder = next(row["content"] for row in turn.calls[-1]
                        if str(row.get("content") or "").startswith("[SYSTEM REMINDER]"))
        assert "No confirmed check run" in reminder and "check completion not confirmed" in reminder
        assert "path set(s) confirmed to exist" in reminder


def test_finish_counts_old_check_rows_without_an_explicit_unconfirmed_fact():
    from ouroboros.outcomes import result_unexamined

    write = {"tool": "write_file", "status": "ok", "args": {"path": "report.md"}}
    row = {"tool": "verify_and_record", "args": {"contract_kind": "explicit_command"}, "is_error": False}
    assert not result_unexamined({"tool_calls": [write, row]})  # legacy row without typed metadata
    for value in (False, "true"):
        row["tool_result_meta"] = {"verification": {"status": "fail", "check_unconfirmed": value}}
        assert not result_unexamined({"tool_calls": [write, row]})


@pytest.mark.parametrize("case", ["found", "changed", "command_between", "scratch_between", "red_check"])
def test_after_a_passed_check_registering_bytes_found_unchanged_is_no_change(tmp_path, monkeypatch, case):
    """Owner 29.11 (Q10 = A), through the real loop: after a passed check, a command that registers a file it found and
    left unchanged changes nothing, so the door accepts the first finish. One that changed the file, and one after
    another command or a scratch write since the check (either may have written what it captures; the first is the
    host's own advice for an undeclared change), is a change after the check and gets the notice once. After a red
    check the same registration counts as before: the owner's class is a check that passed."""
    import sys

    from tests._fake_home_registry import _registry_under_fake_home

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    registry, _repo, data, desktop = _registry_under_fake_home(tmp_path, monkeypatch)
    registry._ctx.is_direct_chat = True
    (desktop / "report.md").write_text("Report", encoding="utf-8")
    rewrite = "from pathlib import Path; Path('report.md').write_text('Report 2')"
    cwd, between, code = str(desktop), [], "print('kept')"
    if case == "changed":
        code = rewrite
    elif case == "command_between":
        between = [act("run_command", cmd=[sys.executable, "-c", rewrite], cwd=cwd)]
    elif case == "scratch_between":
        cwd, between = "task_drive", [act("write_file", root="task_drive", path="report.md", content="Report 2")]
    held = [] if case == "found" else ["pre_delivery_notice"]
    script = [_check(1 if case == "red_check" else 0), *between,
              act("run_command", cmd=[sys.executable, "-c", code], cwd=cwd, outputs=["report.md"]),
              finish("Answer"), *([finish("Answer")] if held else [])]
    responses, calls = iter(script), []

    def respond(_llm, messages, *_a, **_kw):
        calls.append(messages)
        return next(responses), 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", respond)
    text, _usage, trace = loop.run_llm_loop([{"role": "user", "content": "Please help"}], registry,
                                            SimpleNamespace(default_model=lambda: "test-model"), data / "logs",
                                            lambda _text, **_kw: None, queue.Queue(), task_id="author-task",
                                            drive_root=data)

    registration = [call for call in trace["tool_calls"] if call["tool"] == "run_command"][-1]
    assert registration["tool_result_meta"].get("artifact_registered") is True, registration["result"]
    assert ("captured_as_found" in registration["tool_result_meta"]) == (case != "changed")
    assert text == "Answer" and len(calls) == len(script), "every scripted round ran, and the last one delivered"
    assert [(row["reason"], row["subreason"]) for row in holds(data)] == [
        ("finalization_nudge", cause) for cause in held]


def test_a_root_under_required_is_told_its_red_last_check_before_the_review(tmp_path, monkeypatch):
    """Required reviews a root's result at delivery, so the door leaves the unexamined result to that review; the
    red last check is told there too, before the paid wave: the review cannot pass a check for its author."""
    from ouroboros.loop_nudges import _pre_delivery_facts

    tools, trace, _content = _nudge_case("pre_delivery_notice", tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.get_task_review_mode", lambda: "required")
    monkeypatch.setattr("ouroboros.tools.review_result.required_root_wave", lambda _ctx: True)
    red = [{"status": "fail", "contract_kind": "explicit_command", "check": "pytest -q", "returncode": 1}]

    assert _pre_delivery_facts(tools, tmp_path, "t", trace, [])[0] == "", "the unexamined result is the review's"
    notice = _pre_delivery_facts(tools, tmp_path, "t", trace, red)[0]
    assert "The last recorded check did not pass, and" in notice and "`pytest -q` — exit code 1" in notice
    assert "has examined this result" not in notice and "review_change" not in notice


def test_only_a_current_bound_result_review_examines_the_result():
    """A bound result review speaks for the subject it was bound to. The next delivery candidate supersedes it (a
    change after it is unexamined again), a run of an earlier version stands beside the delivered bytes as that
    version's, and a $0 refusal examined nothing; the exact subject delivered again is current again."""
    from ouroboros.outcomes import result_unexamined
    from ouroboros.tools.review_result import _bind_review_run, supersede_result_runs

    def record(aggregate="PASS"):
        return {"record_id": "r1", "verdict": {"aggregate": aggregate}, "subject": {"diff_sha": "s1"}}

    write = {"tool": "write_file", "status": "ok", "args": {"path": "report.md"}}
    trace = {"tool_calls": [dict(write)], "review_runs": []}
    run = _bind_review_run(trace, record(), "s1", "advisory")
    assert result_unexamined(trace) is False, "bound to this result"
    trace["tool_calls"].append(dict(write))
    supersede_result_runs(trace, "candidate-2")  # the next door's candidate, before its notice
    assert result_unexamined(trace) is True, "the result changed after the binding"
    _bind_review_run(trace, record(), "s2", "advisory", earlier_revision=True)
    assert run["earlier_revision"] and result_unexamined(trace) is True, "an earlier version's review"
    _bind_review_run(trace, record(), "s1", "advisory")
    assert result_unexamined(trace) is False, "the exact subject it reviewed is delivered again"
    trace["review_runs"] = [{"surface": "result", "aggregate": "NOT_DISPATCHED"}]
    assert result_unexamined(trace) is True, "a refusal dispatched no reviewer"


def test_a_registration_of_bytes_found_unchanged_after_a_check_changes_nothing():
    """Owner 29.11 (Q10 = A): a registration whose records all hold the bytes its own command found and left unchanged
    is no change when only inert reads lie between a passed check and it, so nothing is left unexamined. One that
    changed its bytes, one with no check or only a failed one before it, and one after any other call since the check
    (a write, a scratch write, a command, a read that can keep a file, another registration) each still leave the
    result unexamined. The notice's Changed line counts what the door counts, and only a registration with the fact
    carries it on its effect (every other trace keeps its evidence fingerprint)."""
    from ouroboros.loop_nudges import _changed_fact
    from ouroboros.outcomes import result_unexamined, reviewable_effect_projection

    write = {"tool": "write_file", "status": "ok", "args": {"path": "report.md"}}
    scratch = {"tool": "write_file", "status": "ok", "args": {"path": "report.md", "root": "task_drive"}}
    command = {"tool": "run_command", "status": "ok", "is_error": False, "args": {}, "tool_result_meta": {}}
    read = {"tool": "read_file", "status": "ok", "args": {"path": "report.md"}}
    download = {"tool": "browse_page", "status": "ok", "args": {"url": "https://example.org/report.pdf"}}
    check = {"tool": "verify_and_record", "status": "ok", "is_error": False,
             "args": {"contract_kind": "explicit_command"}, "tool_result_meta": {"verification": {"status": "pass"}}}
    red = dict(check, tool_result_meta={"verification": {"status": "fail"}})

    def register(found):
        meta = {"artifact_registered": True, **({"captured_as_found": True} if found else {})}
        return {"tool": "run_command", "status": "ok", "is_error": False, "args": {}, "tool_result_meta": meta}

    def unexamined(*calls):
        return result_unexamined({"tool_calls": [dict(call) for call in calls], "review_runs": []})

    assert unexamined(write, check, register(True)) is False, "the bytes it registered stood when the check ran"
    assert unexamined(check, register(True)) is False, "after the check nothing changed at all"
    assert unexamined(write, check, read, register(True)) is False, "a pure read between them changes nothing"
    assert unexamined(write, check, register(False)) is True, "the command changed what it registered"
    assert unexamined(write, register(True)) is True, "no check before it: the registration counts as a change"
    assert unexamined(write, red, register(True)) is True, "after a failed check it counts as before"
    assert unexamined(write, check, red, register(True)) is True, "a failed check since the pass ends it"
    assert unexamined(write, check, dict(write), register(True)) is True, "the write after the check is unexamined"
    assert unexamined(write, check, scratch, register(True)) is True, "registering makes the scratch bytes the result"
    assert unexamined(write, check, command, register(True)) is True, "a command since the check may have written them"
    assert unexamined(write, check, download, register(True)) is True, "a browser download is kept as a new file"
    assert unexamined(check, register(True), register(True)) is True, "the first registering command ran in between"
    assert unexamined(write, check, scratch, dict(check), register(True)) is False, "a later check saw those bytes"
    assert _changed_fact({"tool_calls": [dict(check), register(True), dict(write)]}) == "written to active_workspace x1"
    assert "artifact registered by run_command outputs x1" in _changed_fact(
        {"tool_calls": [dict(write), register(True)]}), "with no check before it the registration is a change"
    [plain] = reviewable_effect_projection({"tool_calls": [register(False)]})
    [found] = reviewable_effect_projection({"tool_calls": [register(True)]})
    assert "captured_as_found" not in plain and found["captured_as_found"] is True, (plain, found)


def test_a_result_review_call_proved_refused_or_superseded_does_not_count():
    """#3304: at the call level the door reads the call's typed linkage. Its own dispatched current run still
    counts; its own $0 refusal — the typed refusal fact, or its bound run refused or superseded — does not;
    a call without typed linkage stays counted as asked for (legacy), and so does an unbound pending review."""
    from ouroboros.outcomes import result_unexamined

    write = {"tool": "write_file", "status": "ok", "args": {"path": "report.md"}}
    call = {"tool": "review_change", "args": {"subject": "result"},
            "tool_result_meta": {"review_delivery": {"record_id": "r1"}}}
    run = {"surface": "result", "record_id": "r1", "aggregate": "PASS"}

    def trace_with(meta, run_over=None):
        row = dict(call)
        row["tool_result_meta"] = meta
        return {"tool_calls": [dict(write), row], "review_runs": [dict(run, **(run_over or {}))]}

    linked = {"review_delivery": {"record_id": "r1"}}
    assert result_unexamined(trace_with(linked)) is False, "the call's own dispatched current run counts"
    assert result_unexamined(trace_with(linked, {"aggregate": "NOT_DISPATCHED"})) is True, "its own bound refusal"
    assert result_unexamined(trace_with(linked, {"superseded_by_revision": "candidate-2"})) is True, "its superseded run"
    assert result_unexamined(trace_with({"result_review_refusal": {"reason": "review_cycles_exhausted"}},
                                        {"aggregate": "NOT_DISPATCHED"})) is True, "the typed $0 refusal fact"
    assert result_unexamined({"tool_calls": [dict(write), dict(write)],
                               "review_runs": [dict(run)]}) is False, "another record's current run still counts"
    assert result_unexamined({"tool_calls": [dict(write), {"tool": "review_change", "args": {"subject": "result"}}],
                               "review_runs": []}) is False, "a call without typed linkage stays counted (legacy)"
    assert result_unexamined(trace_with(linked)) is False, "a linked call whose run is not bound yet stays asked for"


@pytest.mark.parametrize("refusal", ["review_cycles_exhausted", "continuation_refused"])
def test_a_zero_refused_result_review_does_not_count_as_an_examination(turn, monkeypatch, refusal):
    """#3304: a review_change(subject="result") the ceiling or a live continuation refused at $0 returns plain JSON,
    but the typed refusal fact the refusal itself publishes reaches the trace row, so the real finish door warns
    again and the record keeps ``receipt_absent``: the refused call examined nothing, exactly like the bound
    NOT_DISPATCHED run the door already excludes."""
    from ouroboros.outcomes import apply_receipt_absent_flag, derive_loop_outcome
    from ouroboros.review_continuation import ContinuationRefused

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    if refusal == "review_cycles_exhausted":  # the ceiling's own answer: a record nothing was dispatched to
        monkeypatch.setattr(
            "ouroboros.tools.review_change.run_review_change",
            lambda *_a, **_k: {"record_id": "r3304", "state": "settled", "aggregate": "NOT_DISPATCHED",
                                "review_reference": {"record_id": "r3304", "task_id": "author-task", "surface": "result"},
                                "dispatch_refusal": {"kind": "review_cycles_exhausted", "message": "ceiling", "cap": 5},
                                "message": "The review-cycle ceiling is reached."})
    else:

        def refused(*_args, **_kwargs):
            raise ContinuationRefused("seats_not_idle", "the chosen seats are still answering", offers=[])

        monkeypatch.setattr("ouroboros.tools.review_change.run_review_change", refused)
    script = [write_round(), act("review_change", subject="result"), finish("Answer"), finish("Answer")]

    text, usage, trace = turn.run(script)

    assert text == "Answer" and len(turn.calls) == len(script), "the refused call answered, and the last round delivered"
    calls = [call for call in trace["tool_calls"] if call.get("tool") == "review_change"]
    fact = calls[-1].get("tool_result_meta", {}).get("result_review_refusal")
    assert isinstance(fact, dict) and fact["reason"] == (
        "review_cycles_exhausted" if refusal == "review_cycles_exhausted" else "seats_not_idle"), "the typed fact"
    assert [(row["reason"], row["subreason"]) for row in holds(turn.root)] == [
        ("finalization_nudge", "pre_delivery_notice")], "the finish door warned again"
    reminders = [row["content"] for row in turn.calls[-1] if str(row.get("content") or "").startswith("[SYSTEM REMINDER]")]
    assert "No confirmed check run or result review followed the last tracked change" in reminders[0], "the pre-delivery notice itself"
    outcome = derive_loop_outcome(text, usage, trace)
    apply_receipt_absent_flag(outcome, trace, turn.root, "author-task")
    assert "receipt_absent" in (outcome["outcome_axes"]["objective"].get("warnings") or []), "the record keeps the fact"


def test_the_notice_shown_before_a_continuation_is_not_shown_again_after_it(tmp_path, monkeypatch):
    """The notice comes once for the task, not once per process: a continuation (an owner wait, a restart, a budget
    pause) saves both shown parts of the notice (the facts and the red last check) and the handed-off child results
    with the other delivery facts, so the resumed execution shows none again. A new turn on a reused context starts
    its own notice, and a first notice saved before any check failed leaves the red check its one return."""
    from ouroboros import owner_wait
    from ouroboros.loop import _reset_turn_state
    from ouroboros.loop_nudges import _claim_pre_delivery_notice
    from tests._budget_pause_exact_helpers import _loop_ctx

    monkeypatch.setattr("ouroboros.config.get_task_review_mode", lambda: "auto")
    trace = {"reasoning_notes": [], "tool_calls": [{"tool": "write_file", "status": "ok", "args": {"path": "r.md"}}]}
    red = [{"status": "fail", "contract_kind": "explicit_command", "check": "pytest -q", "returncode": 1}]
    ctx, limit = _loop_ctx(tmp_path, "t")
    assert _claim_pre_delivery_notice(SimpleNamespace(_ctx=ctx), tmp_path, "t", trace, red), "the first door shows it"
    ctx._subagent_handoff_shown = ["child-1:abc"]
    saved = json.loads(json.dumps(owner_wait.continuation_state(ctx, limit.messages, {}, {}, 3, [], set()), default=str))
    unsaved, _ = _loop_ctx(tmp_path, "t")
    assert _claim_pre_delivery_notice(SimpleNamespace(_ctx=unsaved), tmp_path, "t", trace, red), "nothing carried it"
    resumed, _ = _loop_ctx(tmp_path, "t")
    owner_wait.restore_continuation_state(SimpleNamespace(_ctx=resumed), saved, [], {}, {}, set())
    assert resumed._pre_delivery_noticed and resumed._red_check_noticed, "both parts were told before the pause"
    assert _claim_pre_delivery_notice(SimpleNamespace(_ctx=resumed), tmp_path, "t", trace, red) == ""
    assert resumed._subagent_handoff_shown == ["child-1:abc"], "the handed-off results stay handed off"
    _reset_turn_state(resumed)
    assert _claim_pre_delivery_notice(SimpleNamespace(_ctx=resumed), tmp_path, "t", trace, red), "a new turn's answer"
    early, limit = _loop_ctx(tmp_path, "t")  # the first notice came before any check failed
    assert _claim_pre_delivery_notice(SimpleNamespace(_ctx=early), tmp_path, "t", trace, []) and not early._red_check_noticed
    saved = json.loads(json.dumps(owner_wait.continuation_state(early, limit.messages, {}, {}, 3, [], set()), default=str))
    later, _ = _loop_ctx(tmp_path, "t")
    owner_wait.restore_continuation_state(SimpleNamespace(_ctx=later), saved, [], {}, {}, set())
    assert "The last recorded check did not pass, and" in _claim_pre_delivery_notice(SimpleNamespace(_ctx=later), tmp_path, "t", trace, red)
    assert later._completion_hold_cause == "red_check_notice" and later._red_check_noticed
    assert _claim_pre_delivery_notice(SimpleNamespace(_ctx=later), tmp_path, "t", trace, red) == "", "and once"


@pytest.mark.parametrize("mode", ["auto", "off", "auto_without_review_tool"])
def test_the_notice_offers_a_result_review_only_where_this_actor_can_ask_for_one(tmp_path, monkeypatch, mode):
    """Task review Off refuses every result review (``review_result.refuse_when_off``), and an actor whose tools
    lack ``review_change`` cannot call it: there the notice offers the check and the honest delivery only; under
    Auto, with the tool, it also offers the review call."""
    from ouroboros.loop_nudges import _pre_delivery_facts

    tools, trace, _content = _nudge_case("pre_delivery_notice", tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.get_task_review_mode", lambda: mode.split("_")[0])
    if mode == "auto_without_review_tool":
        tools.callable_rows = lambda namespace="": [{"name": n} for n in ("write_file", "verify_and_record", "finish_task")]
    notice = _pre_delivery_facts(tools, tmp_path, "t", trace, [])[0]
    assert notice.startswith("Before delivery:\nThe ask this answer must meet, as given:")
    assert "\nNo confirmed check run or result review followed the last tracked change.\nChanged:" in notice
    assert ('review_change with subject="result"' in notice) is (mode == "auto")
    assert ("off on this install" in notice) is (mode == "off")
    assert "run a discriminating check (verify_and_record)" in notice and "deliver your complete answer now citing" in notice


def _word_row(text, source="owner_mailbox", carrier="", minute=0, **extra):
    return {"text": text, "source": source, "task_id": "t", "carrier": carrier or source, "ts": f"2026-12-15T22:{minute:02d}:00Z",
            "ref": f"row:1@2026-12-15T22:{minute:02d}:00Z#{minute:012d}", **extra}


def _owner_rows(monkeypatch, tree, merged=None, gaps=()):
    """This work's tree rows and the merged list ``owner_words.work_words`` returns (the tree first, in place)."""
    import ouroboros.owner_words as owner_words

    monkeypatch.setattr(owner_words, "_tree_words", lambda ctx, *, read=False, also=(): (list(tree), None, {}))
    monkeypatch.setattr(owner_words, "work_words", lambda ctx, *, brief=False, room=None: (
        list(tree if merged is None else merged), "", list(gaps)))


def test_the_notice_re_reads_the_ask_for_every_focus_and_degrades_independently(tmp_path, monkeypatch):
    """The finish door leads with the ask from typed sources (never rows[0]) and offers its ways unranked:
    headless initial_text, stamped Main initial_user, delegated child with inherited owner words + own
    objective, scheduled text, drafted Project with mailbox rows first, Presence place_confirmed outside
    owner words, Nano-safe page cap with real reader addresses, independent store-failure survival, and
    no duplicate ask when a later red-check return fires in the same execution."""
    import ouroboros.owner_words as owner_words
    from ouroboros.loop_nudges import _claim_pre_delivery_notice, _pre_delivery_facts
    from ouroboros.tool_capabilities import DEFAULT_TOOL_RESULT_LIMIT

    tools, trace, _content = _nudge_case("pre_delivery_notice", tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.get_task_review_mode", lambda: "auto")
    _owner_rows(monkeypatch, [_word_row("keep the CLI flags")])
    monkeypatch.setattr(owner_words, "schedule_items", lambda ctx: [])

    # 1) Headless unstamped initial_text (+ separate expected_output, even as substring or over >15K opening).
    assignment = "Fix the CSV parser.\n\n[HEADLESS_WORKSPACE]\nworkspace: /w\n[END_HEADLESS_WORKSPACE]"
    tools._ctx.task_id = "task-h"
    tools._ctx.task_contract = {"expected_output": "CSV"}
    tools._ctx._owner_directives = [{"source": "initial_text", "content": assignment}]
    notice = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    lines = notice.split("\n")
    assert lines[:2] == ["Before delivery:", "The ask this answer must meet, as given:"] and assignment in notice
    assert "Expected output:\nCSV" in notice and notice.count("Before delivery") == 1
    assert notice.index(assignment) < notice.index("keep the CLI flags") < notice.index("No confirmed check run")
    ways = next(line for line in lines if line.startswith("Ways forward"))
    assert ways.startswith("Ways forward, in no order: deliver your complete answer now citing")
    assert "run a discriminating check (verify_and_record)" in ways
    # Over-page opening still keeps separate Expected output visible!
    tools._ctx.task_contract = {"expected_output": "CSV summary"}
    tools._ctx._owner_directives = [{"source": "initial_text", "content": "x" * (DEFAULT_TOOL_RESULT_LIMIT + 50)}]
    over_out = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    assert "Expected output:\nCSV summary" in over_out

    # 2) Stamped own owner Main chat: no duplicate opening block, owner words shown once.
    tools._ctx.task_contract = None
    tools._ctx._owner_directives = [{"source": "initial_user", "content": "Fix it"}]
    opened = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    assert "opening text" not in opened and "keep the CLI flags" in opened

    # 3) Delegated child with inherited owner rows: keeps child's own objective + expected_output beside owner words!
    tools._ctx.task_metadata = {"parent_task_id": "root-1", "is_root_task": False}
    tools._ctx.task_contract = {"objective": "Audit parser edge cases", "expected_output": "List of concrete bugs"}
    tools._ctx._owner_directives = [{"source": "owner_mailbox", "content": "Ship cleanly"}]
    child_notice = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    assert "This child task's assignment" in child_notice and "Audit parser edge cases" in child_notice
    assert "Expected output: List of concrete bugs" in child_notice and "keep the CLI flags" in child_notice

    # 4) Drafted Project root even with a CARRIED parent initial_user row keeps its own stated objective + expected_output.
    tools._ctx.task_metadata = {"is_root_task": True}
    tools._ctx.task_contract = {"objective": "Drafted project objective", "expected_output": "Design memo"}
    tools._ctx._owner_directives = [{"source": "initial_user", "content": "Parent turn", "carried": True}]
    drafted = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    assert "This work's stated assignment" in drafted and "Drafted project objective" in drafted and "Design memo" in drafted

    # 5) Presence turn with BOTH place_confirmed AND >15K host frame containing it keeps confirmed-owner provenance!
    tools._ctx.task_contract = None
    confirmed_msg = "Ouroboros, send me the nightly report by nine"
    tools._ctx._owner_directives = [
        {"source": "place_confirmed", "content": confirmed_msg},
        {"source": "initial_text", "content": f"Host place frame: {confirmed_msg}\n" + ("h" * 16_000)},
    ]
    place_notice = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    assert "Words from my human's confirmed account in a place" in place_notice and confirmed_msg in place_notice
    # Long carried place_confirmed (>15K) truncates honestly to its own metadata without pointing at an unrelated opening.
    tools._ctx._owner_directives = [{"source": "place_confirmed", "content": "P" * (DEFAULT_TOOL_RESULT_LIMIT + 100)}]
    long_place = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    assert "confirmed place event" in long_place and "opening of this conversation" not in long_place

    # 6) Scheduled run: renders schedule text beside owner words.
    monkeypatch.setattr(owner_words, "schedule_items",
                        lambda ctx: [{"source": owner_words.SCHEDULE_TEXT, "content": "Nightly check",
                                      "supplier": "schedule_api", "schedule_id": "s1",
                                      "field": "objective", "supplied_at": "2026-12-10T00:00:00Z"}])
    tools._ctx._owner_directives = [{"source": "owner_mailbox", "content": "Earlier note"}]
    sched_notice = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    assert "Scheduled assignment text" in sched_notice and "Nightly check" in sched_notice
    monkeypatch.setattr(owner_words, "schedule_items", lambda ctx: [])

    # 7) Long ask (> DEFAULT_TOOL_RESULT_LIMIT): exact zero-gap seam with memory_read(owner_words=true, start=N)!
    page = DEFAULT_TOOL_RESULT_LIMIT
    _owner_rows(monkeypatch, [_word_row(" ".join(f"tok{i:04d}" for i in range(2600)), "initial_user")])
    tools._ctx._owner_directives = [{"source": "initial_text", "content": "x" * (page + 1)}]
    real_words = owner_words.work_words_text(tools._ctx)  # the document memory_read(owner_words=true) pages
    assert len(real_words) > page
    long_notice = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    assert "opening of this conversation" in long_notice and "x" * (page + 1) not in long_notice
    import re
    m = re.search(r"memory_read\(owner_words=true, start=(\d+)\)", long_notice)
    assert m is not None, long_notice
    next_start = int(m.group(1))
    assert real_words[next_start - 40:next_start] in long_notice
    assert real_words[next_start:next_start + 40] not in long_notice

    # 8) Store failure reading owner words keeps the in-memory assignment intact.
    tools._ctx._owner_directives = [{"source": "initial_text", "content": "Keep this assignment"}]

    def unavailable(ctx, *, brief=False, room=None):
        raise OSError("store")

    monkeypatch.setattr(owner_words, "work_words", unavailable)
    degraded = _pre_delivery_facts(tools, tmp_path, "task-h", trace, [])[0]
    assert "Keep this assignment" in degraded and "My human's words could not be re-read here (OSError)" in degraded

    # 9) Same-turn unchanged ask deduplicates; new same-turn steering changes digest and re-shows; turn reset clears!
    from ouroboros.loop import _reset_turn_state
    tools._ctx._pre_delivery_noticed = False
    tools._ctx._red_check_noticed = False
    tools._ctx._pre_delivery_ask_shown = ""
    first_claim = _claim_pre_delivery_notice(tools, tmp_path, "task-h", trace, receipt_rows=[])
    assert "Keep this assignment" in first_claim and len(tools._ctx._pre_delivery_ask_shown) == 64
    red_receipt = [{"status": "fail", "contract_kind": "explicit_command", "check": "pytest", "summary": "1 failed"}]
    second_claim = _claim_pre_delivery_notice(tools, tmp_path, "task-h", trace, receipt_rows=red_receipt)
    assert "earlier pre-delivery notice above" in second_claim and "Keep this assignment" not in second_claim
    # Now new same-turn owner steering (both owner_mailbox and second place_confirmed) changes digest -> fresh ask!
    tools._ctx._red_check_noticed = False
    _owner_rows(monkeypatch, [_word_row("Also include row totals.")])
    steered_claim = _claim_pre_delivery_notice(tools, tmp_path, "task-h", trace, receipt_rows=red_receipt)
    assert "Also include row totals." in steered_claim
    tools._ctx._red_check_noticed = False
    tools._ctx._owner_directives = [
        {"source": "place_confirmed", "content": "First place message"},
        {"source": "place_confirmed", "content": "Second place steering"},
    ]
    place2_claim = _claim_pre_delivery_notice(tools, tmp_path, "task-h", trace, receipt_rows=red_receipt)
    assert "First place message" in place2_claim and "Second place steering" in place2_claim
    _reset_turn_state(tools._ctx)
    assert tools._ctx._pre_delivery_ask_shown == ""


def test_the_works_a_task_started_ride_a_due_notice_and_never_return_an_answer_alone(tmp_path, monkeypatch):
    """The notice names every independent work the published queue lists as started by this task (one read: a
    scheduled work by its recorded origin, whoever edited its text since; any other by its objective's author), by id,
    title and queue state, beside facts that are due anyway, at either door; they alone neither return an answer nor
    latch a part. A work from the same owner row started by another task, this task's own child and this task itself
    are not named."""
    from ouroboros.loop_nudges import _claim_pre_delivery_notice, _pre_delivery_facts

    tools, trace, content = _nudge_case("pre_delivery_notice", tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.get_task_review_mode", lambda: "auto")
    _owner_rows(monkeypatch, [])
    origin = {"origin_message_ref": "msg-1"}

    def row(task_id, author, title, origin_task_id="", schedule_id="", **task):
        meta = {**origin, **({"objective_author": {"kind": "task", "task_id": author}} if author else {}),
                **({"origin_task_id": origin_task_id} if origin_task_id else {}),
                **({"schedule_id": schedule_id} if schedule_id else {})}
        return {"id": task_id, "task": {"id": task_id, "title": title, "metadata": meta, **task}}

    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "queue_snapshot.json").write_text(json.dumps({
        "running": [row("t", "", "this task", chat_id=1), row("r-own", "t", "Sound pass", project_id="p1"),
                    row("r-peer", "x", "Peer work", chat_id=1), row("c-child", "t", "Child", parent_task_id="t")],
        "pending": [row("r-queued", "t", "Next scene", chat_id=1),
                    row("f-mine", "x", "Check deploy", origin_task_id="t"),  # A's follow-up whose text B edited
                    row("f-theirs", "t", "Their check", origin_task_id="x"),  # B's follow-up whose text A edited
                    row("s-owner", "t", "Daily page", schedule_id="sched-1"),  # the owner's schedule, text edited here
                    *(row(f"r-{i:02d}", "t", f"Batch {i}") for i in range(11))],
    }), encoding="utf-8")

    notice = _pre_delivery_facts(tools, tmp_path, "t", trace, [])[0]
    started = next(line for line in notice.split("\n") if line.startswith("Works this task started"))
    assert started.index('r-own "Sound pass" (running)') < started.index('r-queued "Next scene" (scheduled)')
    assert 'f-mine "Check deploy" (scheduled)' in started and "f-theirs" not in started and "s-owner" not in started
    assert all(f"r-{i:02d}" in started for i in range(11)) and "more" not in started and "p1" not in started
    assert "r-peer" not in notice and "c-child" not in notice and '"this task"' not in notice
    assert notice.index(started) > notice.index("Ways forward"), "after the facts, before the closing line"

    quiet = {"reasoning_notes": [], "tool_calls": []}  # a root that only started works and is finishing
    assert _pre_delivery_facts(tools, tmp_path, "t", quiet, []) == ("", False, False, "")
    assert _claim_pre_delivery_notice(tools, tmp_path, "t", quiet, receipt_rows=[]) == ""
    assert not getattr(tools._ctx, "_pre_delivery_noticed", False), "no part latched"
    assert loop._maybe_inject_finalization_nudges(tools, tmp_path, "t", quiet, content, []) is False

    red = [{"status": "fail", "contract_kind": "explicit_command", "check": "pytest -q", "returncode": 1}]
    red_notice, facts, red_due, _digest = _pre_delivery_facts(tools, tmp_path, "t", quiet, red)
    assert red_due and not facts, "the works ride the red check without making the facts part due"
    assert "r-own" in red_notice and "r-queued" in red_notice and "r-peer" not in red_notice


def test_the_notice_names_who_set_the_work_and_never_claims_a_reader(tmp_path, monkeypatch):
    """Who set the work, as the host records it (``objective_author_text``), is its own line just before the ask,
    outside the ask's page allowance: the ask keeps its heading and is shown whole at the same size as without that
    line. A place turn names its correspondent, not the wake that admitted it. An unreadable author prints no line and
    the ask is still shown. No line claims who reads the answer: the host records no reader of a root's answer."""
    import ouroboros.owner_words as owner_words
    from ouroboros.loop_nudges import _pre_delivery_facts
    from ouroboros.tool_capabilities import DEFAULT_TOOL_RESULT_LIMIT

    tools, trace, _content = _nudge_case("pre_delivery_notice", tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.get_task_review_mode", lambda: "auto")
    _owner_rows(monkeypatch, [])
    monkeypatch.setattr(owner_words, "schedule_items", lambda ctx: [])
    tools._ctx.task_id, tools._ctx._owner_directives = "t", [{"source": "initial_text", "content": "Tidy the notes"}]
    opening = "The work's opening text (verbatim; not recorded as my human's words):\nTidy the notes"

    def notice(metadata, receipts=(), steps=trace):
        tools._ctx.task_metadata = metadata
        return _pre_delivery_facts(tools, tmp_path, "t", steps, list(receipts))[0]

    woken = notice({"initiator": "consciousness", "is_root_task": True})
    assert f"Who set this work, as the host records it: started by my consciousness.\n{opening}" in woken
    assert "read by" not in woken
    owner = notice({"origin_message_ref": {"chat_id": 1, "message_id": 7}, "is_root_task": True})
    assert ("Who set this work, as the host records it: my human's message started this run; the host does not attest "
            f"this text as their exact words.\n{opening}") in owner and "read by" not in owner
    tools._ctx.current_task_type = "presence"
    place = notice({"initiator": "consciousness", "is_root_task": True,
                    "presence": {"event": {"actor": {"display_name": "Mira"}}}})
    assert f"Who set this work, as the host records it: what Mira wrote or changed in a connected place.\n{opening}" in place
    assert "started by my consciousness" not in place
    tools._ctx.current_task_type = "task"
    child_heading = "This child task's assignment (not my human's words):"
    whole = "A" * (DEFAULT_TOOL_RESULT_LIMIT - len(child_heading) - 1)  # the longest assignment its page shows whole
    tools._ctx.task_contract = {"objective": whole}
    child = notice({"parent_task_id": "root-1", "is_root_task": False, "delegation_role": "subagent"})
    assert ("Who set this work, as the host records it: the assignment parent task root-1 wrote for this helper — "
            f"Ouroboros's account, not my human's words.\n{child_heading}\n{whole}") in child and "read by" not in child
    tools._ctx.task_contract = {}
    red = [{"status": "fail", "contract_kind": "explicit_command", "check": "pytest -q", "returncode": 1}]
    red_notice = notice({"initiator": "consciousness"}, red, {"reasoning_notes": [], "tool_calls": []})
    assert "\nIf you finish now, a clean ending's details will say: \"" in red_notice and "read by" not in red_notice

    def unreadable(ctx):
        raise RuntimeError("origin store")
    monkeypatch.setattr(owner_words, "objective_author_text", unreadable)
    unread = notice({"initiator": "consciousness"})
    assert f"The ask this answer must meet, as given:\n{opening}" in unread and "Who set this work" not in unread


def test_the_notice_shows_this_works_own_words_and_names_the_whole_document(tmp_path, monkeypatch):
    """The ask shows the rows of this work's tree and no other row: the room, marked and context rows are named by the
    reader of the whole document with its count and size, also when the tree has no rows, when the merge into that
    document drops or moves a row, and at any length. Store gaps are shown as they are; own words longer than a page go
    on in that document, where they lead it."""
    import re

    import ouroboros.owner_words as owner_words
    from ouroboros.loop_nudges import _pre_delivery_facts
    from ouroboros.tool_capabilities import DEFAULT_TOOL_RESULT_LIMIT

    tools, trace, _content = _nudge_case("pre_delivery_notice", tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.get_task_review_mode", lambda: "auto")
    monkeypatch.setattr(owner_words, "schedule_items", lambda ctx: [])
    tools._ctx.task_id, tools._ctx._owner_directives = "t", []

    def ask(tree, merged=None, gaps=()):
        _owner_rows(monkeypatch, tree, merged, gaps)
        return owner_words.work_words_text(tools._ctx), _pre_delivery_facts(tools, tmp_path, "t", trace, [])[0]

    tree = [_word_row("keep the budget under 800", "owner_mailbox", "went to t-parent", minute=5),
            _word_row("pick up every stopped Cursor task", "origin_message", minute=10),
            _word_row("I am going to sleep, finish it", minute=59)]
    marked = [_word_row(f"an October standing note {i}", "marked_message", "marked", minute=20 + i) for i in range(5)]
    words, notice = ask(tree, tree + marked)
    assert all(row["text"] in notice for row in tree) and "standing note" not in notice
    assert f"memory_read(owner_words=true), 8 row(s), {len(words):,} chars" in notice
    assert notice.index("finish it") < notice.index("All rows in force") < notice.index("No confirmed check run")
    words, notice = ask(tree, [tree[0], marked[0], *tree[1:]])  # a merge that moves a row ahead of the tree's own
    assert all(row["text"] in notice for row in tree) and "standing note" not in notice
    _words, notice = ask([], marked)
    assert "standing note" not in notice and "memory_read(owner_words=true), 5 row(s)" in notice, "only this work's words"

    gap = "Room rows could not be read now (OSError)."
    for merged in (tree, tree + marked):
        _words, notice = ask(tree, merged, [gap])
        assert gap in notice and "finish it" in notice and "standing note" not in notice
    words, notice = ask(tree)
    assert words in notice and "All rows in force" not in notice

    def long(size):
        return [_word_row("w" * size, minute=30)]
    frame = len(owner_words.render_owner_words(long(1), audience="reviewer", root_task_id="t")) - 1
    _words, notice = ask(long(DEFAULT_TOOL_RESULT_LIMIT - frame), long(DEFAULT_TOOL_RESULT_LIMIT - frame) + marked)
    assert "standing note" not in notice and "memory_read(owner_words=true), 6 row(s)" in notice, "a full page is whole"
    for size in (DEFAULT_TOOL_RESULT_LIMIT - frame + 1, DEFAULT_TOOL_RESULT_LIMIT * 2):
        for merged in (long(size) + marked, marked + long(size)):  # this work's words lead the document, or do not
            words, notice = ask(long(size), merged, [gap])
            start = int(re.search(r"memory_read\(owner_words=true, start=(\d+)\)", notice).group(1))
            assert "chars 0–" in notice and gap in notice and "standing note" not in notice
            assert start == 0 if merged[0] is marked[0] else words[:start] in notice and start > 10_000


@pytest.mark.parametrize("level", ["observe", "full"])
def test_the_notice_offers_the_check_only_where_this_actor_can_call_it(tmp_path, monkeypatch, level):
    """An Observe wake is shown verify_and_record (an owner turn's schemas, В31=B) and refused the call: the notice
    reads what this actor can call, so it offers the check under Full and not under Observe."""
    from ouroboros import consciousness_authority as ca
    from ouroboros.loop_nudges import _pre_delivery_facts
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    _tools, trace, _content = _nudge_case("pre_delivery_notice", tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.config.get_task_review_mode", lambda: "auto")
    metadata = ca.apply_consciousness_authority({"id": "w", "metadata": {
        "initiator": "consciousness", "consciousness_autonomy": level}})["metadata"]
    repo, drive = tmp_path / "repo", tmp_path / "data"
    registry = ToolRegistry(repo_dir=repo, drive_root=drive)
    registry.set_context(ToolContext(repo_dir=repo, drive_root=drive, task_id="w", task_metadata=metadata))
    assert "verify_and_record" in registry.available_tools(), "shown at every level"
    notice = _pre_delivery_facts(registry, tmp_path, "w", trace, [])[0]
    assert notice.startswith("Before delivery:")
    assert ("run a discriminating check (verify_and_record)" in notice) is (level == "full")


@pytest.mark.parametrize("cause", ["findings", "pass"])
def test_each_result_review_hold_names_its_own_cause(tmp_path, monkeypatch, cause):
    import ouroboros.review_substrate as substrate
    import ouroboros.tools.review_change as review_change_mod
    from ouroboros.tools.review_result import result_review_at_delivery
    from tests.test_result_review import CRITICAL, _floor_ctx, _produced_answer_protocol, _seam

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends, shown, trace = [], [], {"tool_calls": []}
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot",
                        _seam(sends, {} if cause in {"earlier_request", "pass"} else {"t1": CRITICAL}))
    if cause == "pending":
        monkeypatch.setattr(review_change_mod, "run_review_change",
                            lambda ctx, **kwargs: {"state": "pending", "record_id": "rl-running"})
    if cause == "earlier_request":
        assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is True  # its PASS, first
        ctx._completion_hold_cause = ""  # the delivery owner reads each cause once
        assert result_review_at_delivery(ctx, "FINAL ANSWER: 2", trace, shown.append) is False, "then it delivers"
        assert ctx._completion_hold_cause == "", "a delivery names no hold cause"
        ctx._owner_directives = [*(getattr(ctx, "_owner_directives", None) or []),
                                 {"source": "owner_mailbox", "content": "Give it in kilometres.", "msg_id": "m-2"}]
    answer = "FINAL ANSWER: 2"
    ctx._completion_hold_cause = ""

    assert result_review_at_delivery(ctx, answer, trace, shown.append) is True
    assert ctx._completion_hold_cause == cause


def test_a_real_result_review_hold_reaches_the_row_through_the_real_loop(tmp_path, monkeypatch):
    import ouroboros.review_substrate as substrate
    from tests.test_result_review import CRITICAL, _floor_ctx, _produced_answer_protocol, _seam

    ctx = _floor_ctx(tmp_path, monkeypatch)
    _produced_answer_protocol(monkeypatch)
    sends = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", _seam(sends, {"t1": CRITICAL}))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    answer = "FINAL ANSWER: 2"
    responses = iter([{"content": answer}, finish(answer)])
    monkeypatch.setattr(loop, "call_llm_with_retry", lambda *_a, **_k: (next(responses), 0.0))

    text, _usage, trace = loop.run_llm_loop(
        [{"role": "user", "content": "How many?"}], registry, SimpleNamespace(default_model=lambda: "m"),
        ctx.drive_root / "logs", lambda _text, **_kw: None, queue.Queue(), task_id="task-project",
        drive_root=ctx.drive_root)

    assert text == answer and len(sends) == 3, "one host review; the informed redelivery buys none"
    [row] = holds(ctx.drive_root)
    assert facts(row) == (1, "prose", "result_review", "findings", sha(answer))
    assert getattr(ctx, "_completion_hold_cause", "") == "", "the delivery owner read the cause once"


# Prose completion after one-shot delivery facts (Nano regression).
def _repeating(text, times=6):
    return [{"role": "assistant", "content": text} for _ in range(times)]


def test_prose_without_finish_task_ends_a_turn_that_did_no_reviewable_work(turn):
    text, _usage, _trace = turn.run([act("list_files", path="."), *_repeating("Two files are there.")])
    assert text == "Two files are there." and len(turn.calls) == 2
    assert holds(turn.root) == []


def test_a_report_repeated_after_the_pre_delivery_notice_is_delivered(turn):
    report = "Wrote report.md: the result is 200."
    text, _usage, _trace = turn.run([write_round(), *_repeating(report)])
    assert text == report
    assert len(turn.calls) == 3  # the work, the answer the notice returned, the same answer delivered
    assert [facts(row) for row in holds(turn.root)] == [
        (2, "prose", "finalization_nudge", "pre_delivery_notice", sha(report))]
    assert "Your next answer is not returned for these facts." in str(turn.calls[2])
    assert FACTS_NOTED_LINE in str(turn.calls[2])
    assert "You chose silence" not in str(turn.calls[2])  # a spoken answer hears nothing about silence
    assert "No completion selection was made" not in str(turn.calls[2])  # no selection is demanded of prose


def test_a_parent_answering_after_its_childs_result_ends_its_turn(tmp_path, monkeypatch):
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    write_task_result(tmp_path, "child1", STATUS_COMPLETED, parent_task_id="parent1", root_task_id="parent1",
                      delegation_role="subagent", role="helper", result="29 * 31 = 899")
    parent = runner(tmp_path, monkeypatch, task_id="parent1")
    text, _usage, _trace = parent.run([finish("The helper returned 898."), *_repeating("The helper returned 899.")])
    assert text.startswith("The helper returned 899.")
    assert len(parent.calls) == 2  # the held selection with the child's result shown, then the corrected answer
    assert [row["reason"] for row in holds(tmp_path)] == ["subagent_handoff"]
    assert "[SUBAGENT_RESULTS" in str(parent.calls[1]) and "899" in str(parent.calls[1])
    assert FACTS_NOTED_LINE in str(parent.calls[1])


def _plan_gate_once(monkeypatch):
    """A real debt's double: the plan gate holds the first answer once (an open plan item), then lets it pass."""
    import ouroboros.loop as loop

    seen = []

    def gate(_content, messages, _tools, _trace, _emit):
        seen.append(1)
        if len(seen) == 1:
            messages.append({"role": "user", "content": "[PLAN_GATE] An accepted plan item is still open."})
            return True
        return False

    monkeypatch.setattr(loop, "_enforce_plan_gate", gate)


def test_an_armed_control_episode_still_requires_a_selection(turn, monkeypatch):
    """Owed selection stays owed: once a real debt (here the plan gate) armed control, prose is held as before."""
    _plan_gate_once(monkeypatch)
    text, _usage, _trace = turn.run([{"content": "Report"}, {"content": "Report again"},
                                     finish(answer_sha256=sha("Report again"))])
    assert text == "Report again" and len(turn.calls) == 3
    assert [row["reason"] for row in holds(turn.root)] == ["plan_gate", "selection_required"]
    assert FACTS_NOTED_LINE not in str(turn.calls)


def _shown(monkeypatch):
    """Every text the loop shows the person as an interim message (``_emit_round_progress``), in order."""
    import ouroboros.loop as loop

    shown, real = [], loop._emit_round_progress

    def capture(content, msg, emit, trace):
        if isinstance(content, str) and content.strip():  # a tool round without words shows no text
            shown.append(content)
        return real(content, msg, emit, trace)

    monkeypatch.setattr(loop, "_emit_round_progress", capture)
    return shown


def test_a_short_answer_after_the_facts_does_not_hide_the_full_one(turn, monkeypatch):
    """The model wrote a full report, the notice returned it once, the model answered "see above": the person sees
    the report first, then the short line. The host never judges which answer is longer."""
    shown = _shown(monkeypatch)
    full, short = "Full report: wrote report.md, the check returned 200, all details.", "Done, see above."
    text, _usage, _trace = turn.run([write_round(), {"content": full}, {"content": short}])
    assert text == short and len(turn.calls) == 3
    assert shown == [full]  # shown once, before the final


def test_a_parent_reads_the_report_its_childs_short_final_replaced(turn, monkeypatch):
    """Panel 7 (Opus): the room saw the report, the parent reads only the child's result. The child's result keeps the
    displaced report apart from its final's bytes; the parent's handoff names it in one line, and the named call reads
    it whole."""
    import re

    from ouroboros.task_finalization import build_completion_observations
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_status import format_subagent_absorption_message

    monkeypatch.setattr("ouroboros.skill_readiness.acceptance_skill_lifecycle", lambda *_a, **_k: [])
    full, short = "Full report: wrote report.md, the check returned 200, every detail of it.", "Done, see above."
    text, _usage, trace = turn.run([write_round(), {"content": full}, {"content": short}])
    assert text == short
    child = {"id": "author-task", "budget_drive_root": str(turn.root)}
    write_task_result(turn.root, "author-task", "completed", result=short, parent_task_id="parent-task",
                      root_task_id="parent-task", delegation_role="subagent",
                      completion_observations=build_completion_observations(turn.root, child, trace))
    row = load_task_result(turn.root, "author-task")
    assert row["result"] == short  # the final's bytes are the final's alone

    handoff = format_subagent_absorption_message([row], parent_task_id="parent-task")
    [line] = [line for line in handoff.splitlines() if "that later answers replaced" in line]
    assert "1 answer(s)" in line and f"{len(full)} chars: get_task_result(" in line
    call = re.search(r"get_task_result\((\{.*\})\)", line)
    source = json.loads(turn.registry.execute("get_task_result", json.loads(call.group(1))))["completion_source"]
    # the named call reads the displaced answer alone, as the source spells it, never the whole source
    assert source["text"] == json.dumps(full, ensure_ascii=False)


def test_two_one_shot_facts_in_a_row_keep_both_displaced_answers_for_the_parent(turn, monkeypatch):
    """Review 8 (Astra, critical): a full report A, the pre-delivery notice, a red check, "the report is above" B, the
    red-check notice, "Done" C. Each displaced answer is kept whole and in order; the parent's line names a range for
    each, and each range reads its answer character for character."""
    import re

    from ouroboros.task_finalization import build_completion_observations
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_status import format_subagent_absorption_message

    monkeypatch.setattr("ouroboros.skill_readiness.acceptance_skill_lifecycle", lambda *_a, **_k: [])
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    full = "Подробный отчёт 🐍: результаты 12345, \"кавычки\" и все данные."
    short, final = "Отчёт приведён выше.", "Готово."
    text, _usage, trace = turn.run([write_round(), {"content": full}, _missing(), {"content": short},
                                    {"content": final}])
    assert text == final and trace["displaced_answer"] == [full, short]
    observations = build_completion_observations(turn.root, {"id": "author-task"}, trace, final_text=text)
    write_task_result(turn.root, "author-task", "completed", result=final, parent_task_id="parent-task",
                      root_task_id="parent-task", delegation_role="subagent", completion_observations=observations)
    [line] = [line for line in format_subagent_absorption_message(
        [load_task_result(turn.root, "author-task")], parent_task_id="parent-task").splitlines() if "replaced" in line]
    calls = [json.loads(found) for found in re.findall(r"get_task_result\((\{.*?\})\)", line)]
    read = [json.loads(json.loads(turn.registry.execute("get_task_result", call))["completion_source"]["text"])
            for call in calls]
    assert "2 answer(s)" in line and read == [full, short]


def test_the_parents_line_names_three_ranges_and_an_unwritten_copy_as_unavailable():
    from ouroboros.task_finalization import displaced_answer_note

    answers = [{"chars": n, "source_range": [10 * n, 10 * n + 5]} for n in range(1, 6)]
    stored = {"completion_observations": {"displaced_answer": {"count": 5, "answers": answers},
              "source_status": "available", "source_ref": {"reader": {"tool": "get_task_result",
              "arguments": {"task_id": "c", "include_completion_source": True}}}}}
    line = displaced_answer_note(stored)
    assert line.count("get_task_result(") == 3 and "2 more" in line and "displaced_answer.answers" in line
    unwritten = {"completion_observations": {"displaced_answer": {"count": 5, "answers": answers},
                 "source_status": "unavailable"}}
    assert "5 answer(s)" in displaced_answer_note(unwritten) and "unavailable" in displaced_answer_note(unwritten)
    assert displaced_answer_note({"completion_observations": {"source_status": "available"}}) == ""


@pytest.mark.parametrize("second", ["same", "longer"])
def test_a_repeated_or_extended_answer_is_shown_once(turn, monkeypatch, second):
    shown = _shown(monkeypatch)
    full = "Full report: wrote report.md, the check returned 200."
    final = full if second == "same" else full + "\n\nAlso: nothing else changed."
    text, _usage, _trace = turn.run([write_round(), {"content": full}, {"content": final}])
    assert text == final and shown == []  # the final contains the held text: it is shown once, as the final


def test_a_non_blocking_result_review_shown_once_does_not_hold_prose_again(turn, monkeypatch):
    """Auto/Advisory: a result review's outcome is shown once; a model that only ever answers in prose ends its turn."""

    hold_first_delivery(monkeypatch, cause="findings")
    text, _usage, _trace = turn.run([{"content": "Report"}, *_repeating("Report")])
    assert text == "Report" and len(turn.calls) == 2
    assert [row["reason"] for row in holds(turn.root)] == ["result_review"]


def test_work_after_the_facts_leaves_the_next_prose_a_fresh_answer(turn):
    """Evidence changed after the facts (more work after the held answer): the next prose binds the new evidence
    as a fresh answer instead of a selection only finish_task could make."""
    report = "Wrote report.md: the result is 200."
    text, _usage, _trace = turn.run([write_round(), {"content": report},
                                     act("write_file", path="report.md", content="Report, checked"),
                                     *_repeating(report)])
    assert text == report and len(turn.calls) == 4  # work, answer (facts shown), more work, the answer delivered
    assert [(row["reason"], row["subreason"]) for row in holds(turn.root)] == [
        ("finalization_nudge", "pre_delivery_notice")]


@pytest.mark.parametrize("replacement", ["short", "same", "extended"])
def test_explicit_finish_preserves_the_report_returned_by_facts(turn, monkeypatch, replacement):
    shown = _shown(monkeypatch)
    full = "Full report: wrote report.md, checked 200, all details."
    final = {"short": "Done, see above.", "same": full, "extended": full + " More detail."}[replacement]
    text, _usage, _trace = turn.run([write_round(), {"content": full}, finish(final)])
    assert text == final and len(turn.calls) == 3
    assert shown == ([full] if replacement == "short" else [])


@pytest.mark.parametrize("work_again", [False, True])
def test_old_hash_after_work_requires_one_informed_reselection(turn, work_again):
    report = "Wrote report.md: the result is 200."
    script = [write_round(), {"content": report},
              act("write_file", path="report.md", content="Result is 201"),
              finish(answer_sha256=sha(report))]
    if work_again:
        script += [act("write_file", path="report.md", content="Result is 202"),
                   finish(answer_sha256=sha(report))]
    script += [finish(answer_sha256=sha(report))]
    text, _usage, _trace = turn.run(script)
    assert text == report and len(turn.calls) == len(script)
    assert [row["reason"] for row in holds(turn.root)] == [
        "finalization_nudge", *(["evidence_changed"] * (2 if work_again else 1))]
    assert "evidence changed after this answer was prepared" in str(turn.calls[-1]), "it is told why it chooses again"
    assert _trace["delivery_candidate"]["evidence_current"] is True
    # Review 8 (GLM): the explicit final publishes "candidate", as upstream's replacement did; a restore reads it as an
    # answer to deliver (owner_wait), while "selected" would arm control and ask the author to select again.
    assert _trace["delivery_candidate"]["finalization_control"] == "candidate"


def test_child_completion_is_refreshed_while_selection_is_owed(tmp_path, monkeypatch):
    """A parent must see a finished child even when its prose cannot finish the turn."""
    from ouroboros.task_results import write_task_result

    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    write_task_result(tmp_path, "child1", "running", parent_task_id="parent1", root_task_id="parent1",
                      delegation_role="subagent", role="helper")
    parent = runner(tmp_path, monkeypatch, task_id="parent1")
    # The first answer shows the running child; a later real debt arms selection.
    hold_first_delivery(monkeypatch)

    def child_finishes():
        assert "STILL RUNNING" in str(parent.calls[-1])
        assert parent.registry._ctx._delivery_candidate.control_episode_seen
        write_task_result(tmp_path, "child1", "completed", result="child result: 899")
        return {"role": "assistant", "content": "The child is still running."}

    def observe_refresh():
        assert "child result: 899" in str(parent.calls[-1])
        assert parent.registry._ctx._delivery_control_required
        assert parent.registry._ctx._delivery_candidate.control_episode_seen
        # Unchanged child facts do not return a second time or discharge selection.
        return {"role": "assistant", "content": "I have read the child's result."}

    text, _usage, _trace = parent.run([
        finish("Waiting for my helper."), {"role": "assistant", "content": "Still waiting."},
        child_finishes, observe_refresh, finish("The helper returned 899."),
    ])
    assert text.startswith("The helper returned 899.") and len(parent.calls) == 5
    assert [row["reason"] for row in holds(tmp_path)] == [
        "subagent_handoff", "result_review", "subagent_handoff", "selection_required"]
    assert sum("child result: 899" in str(row.get("content", ""))
               for row in parent.calls[-1]) == 1
