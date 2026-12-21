"""An owner question already asked keeps its stored words (#4927, owner choice of 5 Dec 2026).

``escalate`` with a ``request_id`` (or a Presence contact) names one stored question. Only its first ask may check and
repair a rejected diagram: a retry of the same fields or a changed payload under the same id makes no model call, and
what a retry delivers (the card's event and the model's own record of its speech, ``owner-dialogue``) is the stored
question's bytes. Every text here is invented.
"""
from __future__ import annotations

import json

import pytest

from ouroboros import mermaid_check, mermaid_repair
from ouroboros.owner_quiz import quiz_states
from ouroboros.task_results import write_task_result
from ouroboros.tools.core_artifacts import _escalate
from tests._delegate_start_shared import _ctx as tool_ctx
from tests.test_mermaid_delivery import _FIXED, _REJECTED, _rows, _words, _World, runner  # noqa: F401  (runner: a fixture)


def _ask(root, *, question=_REJECTED, request_id="pick"):
    """One ``escalate`` of the root task: its result and the words it left in the model's record of its speech."""
    ctx = tool_ctx(root, "root")
    ctx.messages = []  # the record is kept (``owner_delivery._retain_dialogue``)
    result = _escalate(ctx, question=question, stake="От схемы зависит срок.", assumption="Продолжаю с A.",
                       request_id=request_id)
    said = [json.loads(row["content"].split("[Exact addressed text]\n", 1)[1])
            for row in getattr(ctx, "_pending_owner_dialogue", None) or []]
    return result, said


@pytest.mark.parametrize("first", ["unavailable", "unknown", "held"])
def test_a_retry_after_an_unjudged_first_ask_pays_nothing_and_says_the_stored_words(tmp_path, monkeypatch, first):
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    with monkeypatch.context() as now:  # the first ask: no verdict, or no new model work allowed
        if first == "unavailable":
            now.setattr(mermaid_check, "check", lambda _text: None)
        elif first == "unknown":
            now.setattr(world, "verdicts", ["unknown"])
        else:
            now.setattr(mermaid_repair, "_held", lambda _ctx: True)
        result, said = _ask(tmp_path)
    assert result.startswith("OK:") and world.calls == []
    (quiz_id, block), = quiz_states(tmp_path, "root").items()
    assert block["question"] == _REJECTED and [row["question"] for row in said] == [_REJECTED]
    result, again = _ask(tmp_path)  # the same fields once the check works
    assert result.startswith(f"OK: quiz {quiz_id}")
    assert (world.calls, again) == ([], said)  # nothing paid, and the model's record says what the card holds
    assert _rows(tmp_path, "root") == {} and quiz_states(tmp_path, "root") == {quiz_id: block}
    assert again[0]["question"] == block["question"] and again[0]["stake"] == block["stake"]
    result, fresh = _ask(tmp_path, request_id="other")  # the check works: a new question is repaired once
    assert world.calls == [[0]] and [row["question"] for row in fresh] == [_FIXED]


def test_a_changed_question_under_the_same_request_id_is_refused_before_any_repair(tmp_path, monkeypatch):
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    result, said = _ask(tmp_path, question="Какой вариант выбрать?")
    assert result.startswith("OK:") and said and world.checks == []  # no diagram: nothing to check
    before = quiz_states(tmp_path, "root")
    result, again = _ask(tmp_path)  # the same request_id now names a question with a rejected diagram
    assert "QUIZ_REQUEST_CONFLICT" in result and again == []
    assert (world.calls, _rows(tmp_path, "root")) == ([], {})  # no repair was sent or recorded
    assert quiz_states(tmp_path, "root") == before


def test_a_retry_of_a_repaired_question_says_its_stored_repair_and_a_new_question_is_its_own(tmp_path, monkeypatch):
    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    result, said = _ask(tmp_path)
    (quiz_id, block), = quiz_states(tmp_path, "root").items()
    assert world.calls == [[0]] and block["question"] == _FIXED and [row["question"] for row in said] == [_FIXED]
    result, again = _ask(tmp_path)  # a retry: the stored repair, never a second call
    assert result.startswith(f"OK: quiz {quiz_id}") and world.calls == [[0]] and again == said
    result, fresh = _ask(tmp_path, request_id="")  # the same words asked anew are a new question
    assert result.startswith("OK:") and world.calls == [[0], [0]] and [row["question"] for row in fresh] == [_FIXED]
    assert len(quiz_states(tmp_path, "root")) == 2


@pytest.mark.parametrize("unread", ["busy", "undecodable"])
def test_a_question_whose_record_cannot_be_read_is_not_asked_until_a_retry_reads_it(tmp_path, monkeypatch, unread):
    """Whether it was asked before cannot be read at that moment, so nothing is asked, paid or registered and its words
    are never frozen as written while their repair may still correct them: a store's error is the ask's own refusal
    (as ``record_asked`` meets it), any other the call's error. The retry reads the record and is the first ask of
    those words: repaired once."""
    from ouroboros import owner_quiz, task_store
    from ouroboros.store import StoreBusy

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    real_asked = owner_quiz.asked_or_full
    met = {"busy": StoreBusy("the task store stayed locked", reason="locked"),
           "undecodable": ValueError("the task's record is undecodable")}[unread]

    def unreadable(*_a, **_k):
        raise met

    def asked_before(*args):
        with monkeypatch.context() as now:
            now.setattr(task_store, "read_document", unreadable)
            return real_asked(*args)

    with monkeypatch.context() as now:
        now.setattr(owner_quiz, "asked_or_full", asked_before)
        if unread == "busy":
            result, said = _ask(tmp_path)
            assert result.startswith("⚠️ QUIZ_MEMBERSHIP_UNAVAILABLE:") and said == []
        else:
            with pytest.raises(ValueError, match="undecodable"):
                _ask(tmp_path)
    assert (world.calls, _rows(tmp_path, "root"), quiz_states(tmp_path, "root")) == ([], {}, {})
    result, said = _ask(tmp_path)
    assert result.startswith("OK:") and world.calls == [[0]] and [row["question"] for row in said] == [_FIXED]


@pytest.mark.parametrize("held", ["a list", "words", "an empty entry"])
def test_a_question_its_writer_would_not_meet_as_asked_is_repaired_once(tmp_path, monkeypatch, held):
    """``owner_quiz`` as ``record_asked`` reads it: a non-map, a non-object or empty entry holds no question, so the
    first ask may repair its words and registers them."""
    from ouroboros.presence_owner_contact import contact_identity
    from ouroboros.task_store import patch_document

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    quiz_id = contact_identity("root", "quiz", {}, "pick")[0]  # a request_id names the question alone
    stored = {"a list": ["not", "a", "map"], "words": {quiz_id: "legacy words"}, "an empty entry": {quiz_id: {}}}
    patch_document(tmp_path, "root", lambda row: {**row, "owner_quiz": stored[held]})
    result, said = _ask(tmp_path)
    assert result.startswith(f"OK: quiz {quiz_id}") and world.calls == [[0]]
    assert [row["question"] for row in said] == [_FIXED] and quiz_states(tmp_path, "root")[quiz_id]["question"] == _FIXED


def test_a_question_with_no_room_among_the_open_ones_pays_no_repair(tmp_path, monkeypatch):
    """At the open questions' cap ``record_asked`` keeps no new words, so none are repaired; its own transaction
    still refuses the ask (``owner_quiz.asked_or_full``)."""
    from ouroboros.owner_quiz import _QUIZ_CAP
    from ouroboros.task_store import patch_document

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    patch_document(tmp_path, "root", lambda row: {**row, "owner_quiz": {
        f"open-{k}": {"state": "open", "question": "Открыт?"} for k in range(_QUIZ_CAP)}})
    result, _said = _ask(tmp_path)
    assert not result.startswith("OK:") and (world.checks, world.calls, _rows(tmp_path, "root")) == ([], [], {})


def test_a_question_of_a_task_another_schema_owns_pays_no_repair(tmp_path, monkeypatch):
    """A row a newer release owns is refused by the ask's own transaction (``record_asked``), so its words are not
    repaired ahead of that refusal (``owner_quiz.asked_or_full`` reads the same guard)."""
    from ouroboros.task_result_schema import SCHEMA_VERSION_KEY, TASK_RESULT_SCHEMA_VERSION
    from ouroboros.task_store import patch_document

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    world = _World(monkeypatch)
    patch_document(tmp_path, "root", lambda row: {**row, SCHEMA_VERSION_KEY: TASK_RESULT_SCHEMA_VERSION + 1})
    with pytest.raises(ValueError, match="TASK_RESULT_SCHEMA_REFUSED"):
        _ask(tmp_path)
    assert (world.checks, world.calls, _rows(tmp_path, "root"), quiz_states(tmp_path, "root")) == ([], [], {}, {})


@pytest.mark.parametrize("attached", [False, True])
def test_a_control_met_before_a_question_says_what_of_it_already_stands(tmp_path, monkeypatch, attached):
    """A question's materials join the asking task before its words are prepared. A Pause that closes during their
    optional repair ends the call before the question is registered; its result says nothing was sent, and names
    materials already kept as the task's own, never as unregistered."""
    from ouroboros import owner_pause
    from ouroboros.artifacts import registered_task_artifact, store_task_artifact_bytes
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.tool_call_log import batch_member_text

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    write_task_result(tmp_path, "child", "completed", parent_task_id="root", root_task_id="root")
    chart = store_task_artifact_bytes(tmp_path, "child", name="chart.txt", data="Замер рейса".encode("utf-8"))
    kept = f"chart-{chart['sha256']}.txt"  # the immutable copy the question took into its task's custody
    _World(monkeypatch)
    monkeypatch.setattr(mermaid_repair, "_ask", lambda *_a: owner_pause.install_fence(
        tmp_path, "root", request_id="pause") and None)  # my human's Pause closes as the repair waits; no answer
    with pytest.raises(ModelWaitInterrupted) as met:
        _escalate(tool_ctx(tmp_path, "root"), question=_REJECTED, assumption="Продолжаю с A.",
                  materials=[{"task_id": "child", "name": "chart.txt"}] if attached else [])
    said = batch_member_text("escalate", met.value.control_reason, started=True,
                             before_effect=met.value.effect_not_started)
    assert (met.value.control_reason, quiz_states(tmp_path, "root")) == ("owner_pause", {})
    assert bool(registered_task_artifact(tmp_path, "root", kept)) is attached
    assert (f"nothing it owns was sent; the materials it retained ({kept}) stay registered with this task;"
            if attached else "nothing it owns was sent or registered;") in said


def test_a_question_and_its_stake_are_corrected_by_one_request_each_in_its_own_words(tmp_path, monkeypatch,
                                                                                     runner):  # noqa: F811
    """A question and its stake are shown together: the shipped parser reads each as its own Markdown, their rejected
    diagrams go in one request numbered across both, under one unpacking of the jsdom tree and one deadline, and each
    correction is written into its own words; a valid sibling and the words around them stay as written."""
    import time

    from ouroboros.tools.core_artifacts import _escalate as escalate
    from tests.test_mermaid_delivery import _fence

    write_task_result(tmp_path, "root", "running", root_task_id="root")
    monkeypatch.setattr(mermaid_repair, "_held", lambda _ctx: False)
    unpacked, asked, environment = [], [], mermaid_check.environment

    def counted(*args, **kwargs):
        unpacked.append(args)
        return environment(*args, **kwargs)

    def ask(_ctx, rejected, claim):  # the model's one answer for both fields
        claim(None)
        session = mermaid_check.current()
        asked.append(([(row["index"], row["field"]) for row in rejected],
                      session is not None and session.deadline > time.time()))
        return json.dumps({"diagrams": [{"index": 0, "source": 'flowchart LR\n  A -->|"Рейс (юг)"| B'},
                                        {"index": 1, "source": 'flowchart LR\n  C -->|"Порт (север)"| D'}]},
                          ensure_ascii=False)

    monkeypatch.setattr(mermaid_check, "environment", counted)
    monkeypatch.setattr(mermaid_repair, "_ask", ask)
    stake = ("От схемы зависит срок:\n\n" + _fence("flowchart LR\n  C -->|Порт (север)| D") + "\n\n"
             + _fence("flowchart LR\n  E --> F") + "\n\nКонец ставки.")
    ctx = tool_ctx(tmp_path, "root")
    ctx.messages = []
    result = escalate(ctx, question=_REJECTED, stake=stake, assumption="Продолжаю с A.", request_id="pick")
    (_quiz_id, block), = quiz_states(tmp_path, "root").items()
    fixed_stake = stake.replace("|Порт (север)|", '|"Порт (север)"|')
    assert result.startswith("OK:") and asked == [([(0, "question"), (1, "stake")], True)] and len(unpacked) == 1
    assert (block["question"], block["stake"]) == (_FIXED, fixed_stake)
    ((op_id, row),) = _rows(tmp_path, "root").items()
    assert (row["asked"], row["applied"]) == ([0, 1], [0, 1]) and "texts" not in row
    assert _words(tmp_path, op_id, {"question": "", "stake": ""}, task_id="root") == {"question": _FIXED,
                                                                                       "stake": fixed_stake}
