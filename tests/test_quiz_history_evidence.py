"""Accepted quiz answers remain exact room evidence after lifecycle/mailbox GC."""

from __future__ import annotations

from tests import _dialogue as dialogue_test
from tests._dialogue import healthy_main_fixture  # noqa: F401 -- the "healthy_main" fixture

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ouroboros.gateway.task_decision import answer_decision
from ouroboros.memory import Memory
from ouroboros.owner_mailbox import cleanup_task_mailbox, drain_owner_entries
from ouroboros.owner_quiz import quiz_states, record_asked
from ouroboros.question_answers import MAILBOX_ROUTE_FACT
from supervisor import message_bus, queue, state



def _letter(fact):
    """The live letter for this history row: its frame told to the asking task ("your text" for a pressed label, where
    the room's row names the task), then the route fact only the letter states."""
    from ouroboros.owner_quiz import recorded_answer_frame

    assert fact["text"] == recorded_answer_frame(fact["quiz"], asker="task-quiz")
    return recorded_answer_frame(fact["quiz"], asker="task-quiz", reader="task-quiz") + "\n" + MAILBOX_ROUTE_FACT

@pytest.fixture
def runtime(tmp_path, monkeypatch):
    # Explicitly bind process-global roots before any production helper runs.
    for module, names in (
        (state, ("DRIVE_ROOT", "STATE_PATH", "STATE_LAST_GOOD_PATH", "STATE_LOCK_PATH")),
        (queue, ("DRIVE_ROOT", "QUEUE_SNAPSHOT_PATH")),
    ):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    state.init(tmp_path)
    queue.init(tmp_path)
    assert state.DRIVE_ROOT == queue.DRIVE_ROOT == tmp_path
    assert state.STATE_PATH == tmp_path / "state" / "state.json"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    bridge = message_bus.LocalChatBridge()
    frames = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    task = {"id": "task-quiz", "chat_id": 1, "drive_root": str(tmp_path)}
    monkeypatch.setattr(queue, "RUNNING", {task["id"]: {"task": task}})
    monkeypatch.setattr(queue, "PENDING", [])
    from ouroboros.task_results import write_task_result
    # A live asker has its running result (its owner-Pause authority) before it asks.
    write_task_result(tmp_path, task["id"], "running", chat_id=1)
    return SimpleNamespace(root=tmp_path, bridge=bridge, frames=frames, task=task)


def _readable_by_the_chain_reader(root):
    """Transition (unit Q1b migrates the chat readers onto the dialogue store): the readers still
    read the chain files, so the rows the store holds are exported to them first -- the exact
    bytes an older body reads. Drop this call when the readers read the store."""
    from ouroboros.dialogue_import import export_for_older_body

    export_for_older_body(root)


def _ask(runtime, quiz_id, *, chat_id=1):
    block = record_asked(
        runtime.root, runtime.task["id"], quiz_id=quiz_id, chat_id=chat_id,
        question=f"Choose for {quiz_id}?", options=["First", "Second"],
        option_details=["First benefit and cost", "Second benefit and cost"],
        recommended_index=1, stake="Delivery time", assumption="Research meanwhile",
    )
    ok, detail = runtime.bridge.send_quiz(
        chat_id, quiz_id, block["question"],
        [{"label": "First", "detail": block["option_details"][0]},
         {"label": "Second", "detail": block["option_details"][1], "recommended": True}],
        stake=block["stake"], assumption=block["assumption"], task_id=runtime.task["id"],
    )
    assert ok, detail


def _answer(runtime, quiz_id, *, request_id, index=0, comment=""):
    body = {"request_id": request_id,
            "decision_id": f"quiz:{runtime.task['id']}:{quiz_id}", "comment": comment}
    if index is not None:
        body["option_index"] = index
    return asyncio.run(answer_decision(runtime.root, body))


def _facts(runtime):
    from tests._dialogue import chat_rows

    return [row for row in chat_rows(runtime.root) if row.get("type") == "quiz_answer"]


def test_quiz_quotes_keep_the_askers_options_but_not_the_origin_reply(runtime):
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chat_references import card_reply_display, ingress_reply, reply_target
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.chronicle import check_quotes
    from tests._dialogue import chat_rows

    origin_words = "Please investigate the rain gauge."
    previous = message_bus.log_chat("out", 1, 0, "Check the rainfall sensor.", ts="2026-09-30T23:59:00Z")
    selected = ingress_reply(runtime.root, {"reply_to": format_address(row_address(previous)),
                                         "reply_excerpt": {"text": "rainfall sensor", "start_utf16": 10}})
    opening = message_bus.log_chat("in", 1, 1, origin_words, client_message_id="rain-gauge-opening",
                                   ts="2026-10-01T00:00:00Z", message_meta={"reply_to": selected})
    ref = build_owner_message_ref(chat_id=1, client_message_id=opening["client_message_id"],
                                  ts=opening["ts"], text=opening["text"])
    write_task_result(runtime.root, runtime.task["id"], "running", chat_id=1, origin_message_ref=ref)
    _ask(runtime, "rain-gauge")
    [card] = [row for row in chat_rows(runtime.root) if row.get("type") == "quiz"]
    address = format_address(row_address(card))
    opening_address = format_address(row_address(opening))
    assert opening["reply_to"]["excerpt"] == selected["excerpt"]
    assert card["origin_reply"] is True and card["reply_to"]["address"] == opening_address
    assert "excerpt" not in card["reply_to"]
    assert not card_reply_display(runtime.root, card)
    context = reply_target(runtime.root, ingress_reply(runtime.root, {"reply_to": address}), with_source=True)
    assert context["author"] == f"Ouroboros (task {runtime.task['id']})" and context["source_available"] is True
    assert context["text"] == "[question rain-gauge] Choose for rain-gauge? — options: (1) First (2) Second; recommended (2)"
    assert "authored_source" not in context

    def valid(text, speaker="ouroboros", at=address):
        return check_quotes(runtime.root, [{"address": at, "speaker": speaker, "text": text}]) == (True, None)

    assert valid(origin_words, speaker="human", at=opening_address)
    assert not valid(origin_words) and not valid(opening_address) and not valid("[question rain-gauge]")
    assert valid("Choose for rain-gauge?")
    assert valid("First") and valid("Second")
    assert not valid("First (2) Second") and not valid("First", speaker="human")
    assert _answer(runtime, "rain-gauge", request_id="rain-gauge-choice", comment="Before noon.")[0] == 200
    [answer] = _facts(runtime)
    answer_address = format_address(row_address(answer))
    assert valid("Before noon.", speaker="human", at=answer_address)
    assert not valid("First", speaker="human", at=answer_address)


def test_task_mark_quotes_the_last_outgoing_quiz_one_field_at_a_time(runtime):
    from ouroboros.tools.chronicle import _memory_mark
    from ouroboros.tools.registry import ToolContext

    task_id = runtime.task["id"]
    message_bus.log_chat("out", 1, 0, "Earlier setup.", task_id=task_id, ts="2026-10-01T00:00:00Z")
    _ask(runtime, "rain-gauge")
    ctx = ToolContext(repo_dir=runtime.root, drive_root=runtime.root, task_id=task_id, current_chat_id=1)

    def mark(quote):
        return json.loads(_memory_mark(ctx, text="Remember this decision", task_id=task_id, quote=quote))

    for quote in ("Choose for rain-gauge?", "Second"):
        result = mark(quote)
        assert result["ok"], result
    for quote in ("Earlier setup.", "First (2) Second", "[question rain-gauge]", "recommended (2)"):
        assert mark(quote)["reason"] == "quote_mismatch"


# The words the host writes on the card that confirms a job on a named computer (delegate_start_claims), copied here
# so that a model's card can use exactly the same ones.
COMPUTER_QUESTION = "**Run this job once on the named computer?**\n\nSynthetic job for test-host."
COMPUTER_LABELS = ("Run once on this computer", "Do not start")
COMPUTER_WORDS = ("Run this job once on the named computer?", *COMPUTER_LABELS)


def _publish(runtime, quiz_id, question, labels, **asked):
    """A card as its writers publish it: the asking task's card (``record_asked``), then the bus's chat row."""
    from tests._dialogue import chat_rows

    block = record_asked(runtime.root, runtime.task["id"], quiz_id=quiz_id, chat_id=1, question=question,
                         options=list(labels), **asked)
    sent = [{"label": label} for label in labels]
    ok, detail = runtime.bridge.send_quiz(1, quiz_id, block["question"], sent, task_id=runtime.task["id"],
                                          wait_for_answer=bool(block.get("wait_for_answer")))
    assert ok, detail
    [row] = [row for row in chat_rows(runtime.root) if row.get("type") == "quiz" and row["quiz"]["quiz_id"] == quiz_id]
    return row


def _publish_legacy(task_id, quiz_id):
    """The fields an earlier bus wrote, without the provenance mark."""
    return message_bus.log_chat(
        "out", 1, 0, COMPUTER_QUESTION, task_id=task_id, record_type="quiz", feed=True, require_write=True,
        client_message_id=f"quiz_publication:{task_id}:{quiz_id}",
        quiz={"quiz_id": quiz_id, "wait_for_answer": False, "options": [{"label": label} for label in COMPUTER_LABELS],
              "stake": "", "assumption": "", "state": "open"},
    )


def _at(row):
    from ouroboros.chat_chain import format_address, row_address

    return format_address(row_address(row))


def _quotable(runtime, row, text, speaker="ouroboros"):
    """A memory write's quote of ``text`` as ``speaker``'s words at the row's address (``check_quotes``)."""
    from ouroboros.tools.chronicle import check_quotes

    return check_quotes(runtime.root, [{"address": _at(row), "speaker": speaker, "text": text}]) == (True, None)


def _mark(runtime, quote, **target):
    """``memory_mark`` with an exact quote of one target: a row's ``address`` or a ``task_id``'s last own words."""
    from ouroboros.tools.chronicle import _memory_mark
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=runtime.root, drive_root=runtime.root, task_id=runtime.task["id"], current_chat_id=1)
    return json.loads(_memory_mark(ctx, text="Remember this decision", quote=quote, **target))


def test_a_computer_card_row_alone_keeps_the_hosts_words_from_the_asking_task(runtime, monkeypatch):
    """The host publishes its Run once card under the asking task. The new row carries a neutral mark that decides
    without the task store; the fingerprint stays on the task's card, and the confirmation reads it as before."""
    from ouroboros import task_store
    from ouroboros.answer_facts import question_parts
    from ouroboros.owner_quiz import ComputerOffer

    task_id = runtime.task["id"]
    message_bus.log_chat("out", 1, 0, "Earlier setup.", task_id=task_id, ts="2026-10-01T00:00:00Z")
    card = _publish(runtime, "one-computer", COMPUTER_QUESTION, COMPUTER_LABELS, wait_for_answer=True,
                    _computer_offer=ComputerOffer("fingerprint-synthetic"))
    assert card["quiz"]["computer_offer"] is True and "fingerprint-synthetic" not in json.dumps(card)
    [frame] = [frame for frame in runtime.frames if frame.get("type") == "quiz"]
    assert "computer_offer" not in frame and "fingerprint-synthetic" not in json.dumps(frame)
    assert quiz_states(runtime.root, task_id)["one-computer"]["computer_offer"] == "fingerprint-synthetic"

    def unread(*_args, **_kwargs):
        raise AssertionError("a marked row needs no task store read")

    with monkeypatch.context() as patch:
        patch.setattr(task_store, "read_document", unread)
        assert question_parts(card, runtime.root) == ()
    for words in COMPUTER_WORDS:
        assert not _quotable(runtime, card, words) and not _quotable(runtime, card, words, speaker="human")
        for target in ({"address": _at(card)}, {"task_id": task_id}):
            assert _mark(runtime, words, **target)["reason"] == "quote_mismatch"
    assert _mark(runtime, "Earlier setup.", task_id=task_id)["ok"]  # the host's card is not the task's last words
    assert _answer(runtime, "one-computer", request_id="one-computer-run", index=0)[0] == 200
    [answer] = _facts(runtime)
    assert not _quotable(runtime, answer, COMPUTER_LABELS[0], speaker="human")  # a press is never the presser's words
    block = quiz_states(runtime.root, task_id)["one-computer"]
    assert ((block["computer_offer"], block["state"], block["answered_index"])
            == ("fingerprint-synthetic", "answered", 0))  # the confirmation's own card, as before


def test_an_unmarked_older_card_row_reads_the_asking_tasks_stored_offer(runtime, monkeypatch):
    """A row the bus published before the mark holds only the card's fields. It is read against the asking task's
    card: a kept offer makes its words the host's; an ordinary card, kept or evicted, keeps them the task's."""
    from ouroboros import task_store
    from ouroboros.answer_facts import question_parts
    from ouroboros.owner_quiz import ComputerOffer
    from ouroboros.store import StoreBusy
    from ouroboros.tools.chronicle import _task_final_quote_parts

    task_id = runtime.task["id"]
    record_asked(runtime.root, task_id, quiz_id="older-computer", chat_id=1, question=COMPUTER_QUESTION,
                 options=list(COMPUTER_LABELS), _computer_offer=ComputerOffer("fingerprint-older"))
    record_asked(runtime.root, task_id, quiz_id="older-model", chat_id=1, question=COMPUTER_QUESTION,
                 options=list(COMPUTER_LABELS))
    model, evicted, computer = (_publish_legacy(task_id, quiz_id)
                                for quiz_id in ("older-model", "older-gone", "older-computer"))
    reads, read = [], task_store.read_document

    def counted(*args, **kwargs):
        reads.append(args[1:2])
        return read(*args, **kwargs)

    monkeypatch.setattr(task_store, "read_document", counted)
    for words in COMPUTER_WORDS:
        assert not _quotable(runtime, computer, words)
        assert _quotable(runtime, model, words) and _quotable(runtime, evicted, words)
    assert (task_id,) in reads  # the unmarked rows were read against the asking task's card
    assert _task_final_quote_parts(runtime.root, task_id) == (COMPUTER_QUESTION, *COMPUTER_LABELS)

    def busy(*_args, **_kwargs):
        raise StoreBusy("synthetic")

    monkeypatch.setattr(task_store, "read_document", busy)
    assert question_parts(model, runtime.root) is None
    assert _task_final_quote_parts(runtime.root, task_id) == ()


@pytest.mark.parametrize("program", [False, True], ids=["same_words_by_task", "program"])
def test_addressed_and_retained_projections_share_the_program_choice_without_rewriting_history(runtime, program):
    from ouroboros.answer_facts import retained_card_input
    from ouroboros.chat_chain import resolve_row
    from ouroboros.owner_quiz import ComputerOffer, recorded_answer_frame
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    fingerprint = "synthetic-computer-fingerprint"
    task_id = runtime.task["id"]
    _publish(runtime, "computer-decision", COMPUTER_QUESTION, COMPUTER_LABELS, wait_for_answer=True,
             _computer_offer=ComputerOffer(fingerprint) if program else None)
    assert _answer(runtime, "computer-decision", request_id="computer-decision-press")[0] == 200
    [row] = _facts(runtime)
    address = _at(row)
    kept = json.dumps(row, sort_keys=True)
    assert row["text"] == recorded_answer_frame(row["quiz"], asker=task_id)

    ctx = ToolContext(repo_dir=runtime.root, drive_root=runtime.root, task_id=task_id, current_chat_id=1)
    shown = _memory_read(ctx, room_id="1", rows=True, **{"from": address, "to": address})
    assert ("the program's text" in shown) is program
    typed = retained_card_input(row, runtime.root)
    assert typed["reply_to"]["author"] == ("Host program" if program else f"Ouroboros, task {task_id}")
    assert typed["content"] == f"1. {COMPUTER_LABELS[0]}" and fingerprint not in shown + str(typed)
    found, _ = resolve_row(runtime.root, address)
    assert json.dumps(found, sort_keys=True) == kept


def test_missing_legacy_document_leaves_authorship_and_last_words_unknown(runtime):
    from ouroboros.answer_facts import question_parts
    from ouroboros.task_store import read_document

    task_id = "older-absent-task"
    previous = "Earlier setup."
    message_bus.log_chat("out", 1, 0, previous, task_id=task_id, ts="2026-10-01T00:00:00Z")
    assert _mark(runtime, previous, task_id=task_id)["ok"]
    card = _publish_legacy(task_id, "older-no-document")
    assert read_document(runtime.root, task_id) is None
    assert question_parts(card, runtime.root) is None
    assert not _quotable(runtime, card, COMPUTER_WORDS[0])
    for quote in (previous, *COMPUTER_WORDS):
        assert _mark(runtime, quote, task_id=task_id)["reason"] == "quote_mismatch"


def test_a_model_card_with_the_computer_cards_exact_words_stays_the_tasks(runtime, monkeypatch):
    """Wording proves nothing: a model may ask in the host card's very words, and they stay its own, field by
    field, by address and as its task's last words."""
    from ouroboros import task_store
    from ouroboros.dialogue_provenance import quote_parts

    card = _publish(runtime, "same-words", COMPUTER_QUESTION, COMPUTER_LABELS, wait_for_answer=True)
    assert card["quiz"]["computer_offer"] is False
    assert quote_parts(card) == (COMPUTER_QUESTION, *COMPUTER_LABELS)

    def unread(*_args, **_kwargs):
        raise AssertionError("a marked row needs no task store read")

    with monkeypatch.context() as patch:
        patch.setattr(task_store, "read_document", unread)
        assert quote_parts(card, runtime.root) == (COMPUTER_QUESTION, *COMPUTER_LABELS)
    for words in COMPUTER_WORDS:
        assert _quotable(runtime, card, words) and not _quotable(runtime, card, words, speaker="human")
        for target in ({"address": _at(card)}, {"task_id": runtime.task["id"]}):
            assert _mark(runtime, words, **target)["ok"]


def test_a_secret_requests_host_question_is_no_quote_of_the_asking_task(runtime):
    """The integration-secret request is the host's card too; its row already carries its own mark (no value)."""
    request = {"plugin_name": "fakeplug", "fields": [{"id": "botToken", "setting_key": "FAKEPLUG_BOT_TOKEN"}]}
    card = _publish(runtime, "secret-card", "Secret needed for fakeplug: botToken.", (), wait_for_answer=True,
                    secret_request=request)  # as tools/secret_hitl.py asks: no options, a required answer
    assert card["quiz"]["secret_request"]["plugin_name"] == "fakeplug"
    assert not _quotable(runtime, card, "Secret needed for fakeplug")
    for target in ({"address": _at(card)}, {"task_id": runtime.task["id"]}):
        assert _mark(runtime, "Secret needed for fakeplug", **target)["reason"] == "quote_mismatch"


def _read(runtime, quiz_id):
    """The live asker reads its answer: only this saved read settles the owed delivery."""
    from ouroboros.owner_mailbox import acknowledge_transcript_entry

    [entry] = [row for row in drain_owner_entries(runtime.root, runtime.task["id"])
               if row["msg_id"] == f"quiz_answer:{runtime.task['id']}:{quiz_id}"]
    assert not quiz_states(runtime.root, runtime.task["id"])[quiz_id].get("discharged_at")
    assert acknowledge_transcript_entry(runtime.root, runtime.task["id"], entry)
    assert quiz_states(runtime.root, runtime.task["id"])[quiz_id].get("discharged_at")
    return entry


def test_answers_survive_eighteen_quizzes_mailbox_gc_and_rotation(runtime):
    for index in range(18):
        quiz_id = f"q{index:02}"
        _ask(runtime, quiz_id)
        selected = 0 if index % 2 == 0 else None
        assert _answer(runtime, quiz_id, request_id=f"answer-{index}", index=selected,
                       comment=f"  Verbatim choice {index}\nsecond line  ")[0] == 200
        if index < 2:  # the asker reads these two; the other sixteen stay unread in its mailbox
            _read(runtime, quiz_id)
        if index == 8:
            state.rotate_jsonl_log_if_needed(runtime.root, "chat.jsonl", "chat", max_bytes=1)
    # Only read (settled) answers leave the projection; an owed one is never evicted.
    assert len(quiz_states(runtime.root, runtime.task["id"])) == 16
    assert {"q00", "q01"}.isdisjoint(quiz_states(runtime.root, runtime.task["id"]))
    # TZ-1 V10: an unread answer leaves the mailbox only into the settled row that holds it.
    assert not cleanup_task_mailbox(runtime.root, runtime.task["id"])
    from ouroboros.task_results import write_task_result

    held = write_task_result(runtime.root, runtime.task["id"], "completed", result="done")["unread_mailbox"]
    assert held["total"] == 16 and held["read_complete"] is True
    assert cleanup_task_mailbox(runtime.root, runtime.task["id"])
    state.rotate_jsonl_log_if_needed(runtime.root, "chat.jsonl", "chat", max_bytes=1)
    assert not drain_owner_entries(runtime.root, runtime.task["id"], include_acknowledged=True)
    facts = _facts(runtime)
    assert len(facts) == 18
    for index, row in enumerate(facts):
        quiz = row["quiz"]
        assert row["source"] == "owner_quiz_answer"
        assert row["client_message_id"] == f"quiz_answer:task-quiz:q{index:02}"
        assert row["ts"] == quiz["answered_at"] and quiz["asked_at"] <= quiz["answered_at"]
        assert quiz["question"] == f"Choose for q{index:02}?"
        assert quiz["options"] == ["First", "Second"]
        assert quiz["option_details"] == ["First benefit and cost", "Second benefit and cost"]
        assert quiz["recommended_index"] == 1
        assert quiz["comment"] == f"  Verbatim choice {index}\nsecond line  "
        assert quiz["request_id"] == f"answer-{index}"
        if index % 2:
            assert "answered_index" not in quiz and (
                "answered in their own words without choosing an offered option" in row["text"])
            assert "rejected" not in row["text"]
        else:
            assert quiz["answered_index"] == 0 and "pressed option 1 («First», the text of task task-quiz)" in row["text"]
    assert len([frame for frame in runtime.frames if frame.get("type") == "quiz"]) == 18
    assert len([frame for frame in runtime.frames if frame.get("type") == "quiz_state"]) == 18
    assert not [frame for frame in runtime.frames if frame.get("type") == "chat"]


def test_a_late_answer_keeps_its_evidence_row_and_also_enters_dialogue(healthy_main, runtime, monkeypatch):
    """В17a=A sibling: a card answered after its task finished keeps the SAME
    durable quiz_answer evidence row, and because no mailbox will be drained the
    answer additionally becomes the owner's own message in the card's chat."""
    from ouroboros.owner_quiz import reconcile_terminal

    _ask(runtime, "late")
    monkeypatch.setattr(queue, "RUNNING", {})  # the author is gone
    assert reconcile_terminal(runtime.root, runtime.task["id"]) == ["late"]
    status, body = _answer(runtime, "late", request_id="late-1", index=1,
                           comment="  After the fact  ")
    assert status == 200, body
    assert body["answered_after_terminal"] is True and body["forwarded"] is True

    [fact] = [row for row in _facts(runtime) if row["quiz"]["quiz_id"] == "late"]
    assert fact["client_message_id"] == "quiz_answer:task-quiz:late"
    assert fact["source"] == "owner_quiz_answer"
    assert fact["quiz"]["answered_after_terminal"] is True
    assert fact["quiz"]["comment"] == "  After the fact  "

    rows, coverage = Memory(runtime.root).read_chat_generations()
    assert coverage["snapshot_stable"]
    inbound = [row for row in rows
               if row.get("client_message_id") == "quiz_late_answer:task-quiz:late"]
    assert len(inbound) == 1 and inbound[0]["direction"] == "in"
    assert inbound[0]["chat_id"] == 1 and inbound[0]["source"] == "web"
    # The accepted comment keeps its edge spaces in the room, at broadcast and on replay.
    comment = fact["quiz"]["comment"]
    assert inbound[0]["text"] == comment
    assert "[Owner quiz answer]" not in inbound[0]["text"]
    chats = [frame for frame in runtime.frames if frame.get("type") == "chat"]
    assert [frame["role"] for frame in chats] == ["user"]
    assert chats[0]["content"] == comment

    # Reload: history replays the late answer as an ordinary user row carrying
    # the owner's words; no path re-injects the frame into the bubble.
    from ouroboros.gateway.history import make_chat_history_endpoint

    _readable_by_the_chain_reader(runtime.root)
    response = asyncio.run(make_chat_history_endpoint(runtime.root)(
        SimpleNamespace(query_params={"n_human": "100", "thread": "1"})))
    messages = json.loads(response.body)["messages"]
    replayed = [row for row in messages
                if row.get("client_message_id") == "quiz_late_answer:task-quiz:late"]
    assert len(replayed) == 1 and replayed[0]["role"] == "user"
    assert replayed[0]["text"] == comment
    assert not [row for row in messages if row.get("role") == "user"
                and "[Owner quiz answer]" in str(row.get("text") or "")]


@pytest.mark.parametrize("initial_index", [0, None])
def test_same_request_retry_after_rotation_preserves_winning_source(runtime, initial_index):
    _ask(runtime, "retry")
    assert _answer(runtime, "retry", request_id="one", index=initial_index,
                   comment="  Winning words  ")[0] == 200
    state.rotate_jsonl_log_if_needed(runtime.root, "chat.jsonl", "chat", max_bytes=1)
    before = _facts(runtime)
    status, result = _answer(runtime, "retry", request_id="one", index=1, comment="Changed retry")
    assert status == 200 and result["duplicate"] is True
    assert _facts(runtime) == before
    assert len(before) == 1 and before[0]["quiz"]["comment"] == "  Winning words  "
    assert before[0]["quiz"].get("answered_index") == initial_index


@pytest.mark.parametrize("force_overlap", [False, True])
def test_competing_answers_preserve_only_the_recorded_winner(healthy_main, runtime, monkeypatch, force_overlap):
    from ouroboros.dialogue_evidence import read_room_source
    from ouroboros.gateway.history import make_chat_history_endpoint

    _ask(runtime, "race")
    if force_overlap:
        original = message_bus.log_chat
        barrier = threading.Barrier(2, timeout=10)

        def append_after_both_history_checks(*args, **kwargs):
            if kwargs.get("record_type") == "quiz_answer":
                barrier.wait()
            return original(*args, **kwargs)

        monkeypatch.setattr(message_bus, "log_chat", append_after_both_history_checks)
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda index: _answer(
            runtime, "race", request_id=f"request-{index}", index=index,
            comment=f"Owner choice {index}",
        ), [0, 1]))
    assert sorted(status for status, _ in outcomes) == [200, 409]
    # Concurrent healing may append the same source twice; the dialogue reader
    # owns identity deduplication, while every physical row must keep the winner.
    facts = _facts(runtime)
    # The decision bytes are exact; discharge is later delivery bookkeeping, recorded only
    # after this immutable evidence row, the mailbox write and the asker's saved read.
    decision = lambda block: {key: value for key, value in block.items() if key not in {"discharged_at", "delivery"}}
    _read(runtime, "race")
    winner = quiz_states(runtime.root, runtime.task["id"])["race"]
    assert winner.get("discharged_at")
    assert facts and all(decision(fact["quiz"]) == decision(winner) for fact in facts)
    assert {fact["client_message_id"] for fact in facts} == {"quiz_answer:task-quiz:race"}
    if force_overlap:
        assert len(facts) == 2
    source = read_room_source(runtime.root, 1, task_id=runtime.task["id"])
    [fact] = [row for row in source["rows"] if row.get("type") == "quiz_answer"]
    assert decision(fact["quiz"]) == decision(winner)
    assert fact["quiz"]["comment"] == f"Owner choice {winner['answered_index']}"
    _readable_by_the_chain_reader(runtime.root)
    response = asyncio.run(make_chat_history_endpoint(runtime.root)(
        SimpleNamespace(query_params={"n_human": "100", "thread": "1"})))
    messages = json.loads(response.body)["messages"]
    [card] = [row for row in messages if row.get("msg_type") == "quiz"]
    assert card["quiz"]["answered_index"] == winner["answered_index"]
    assert card["quiz"]["comment"] == winner["comment"]
    assert not [row for row in messages if row.get("system_type") == "quiz_answer"]
    assert len([frame for frame in runtime.frames if frame.get("type") == "quiz_state"]) == 1
    [delivery] = drain_owner_entries(runtime.root, runtime.task["id"], include_acknowledged=True)
    assert delivery["text"] == _letter(fact)  # only the letter states its route
    assert MAILBOX_ROUTE_FACT not in fact["text"]


def test_history_reconciles_only_rewrites_of_the_same_immutable_quiz_answer(runtime):
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.dialogue_evidence import read_room_source
    from ouroboros.owner_quiz import recorded_answer_frame

    _ask(runtime, "evidence")
    assert _answer(runtime, "evidence", request_id="winner", comment="  Keep these words.  ")[0] == 200
    [winner] = _facts(runtime)
    block = winner["quiz"]
    # Old history can hold distinct physical records under a reused client id. Same words are not proof
    # of sameness: a different recorded request or a different immutable choice must still be shown.
    replay, other_request, other_choice = [
        message_bus.log_chat("system", 1, 0, recorded_answer_frame(answer, asker=runtime.task["id"]),
                             ts=block["answered_at"], source="owner_quiz_answer", task_id=runtime.task["id"],
                             client_message_id=winner["client_message_id"], record_type="quiz_answer", quiz=answer,
                             require_write=True)
        for answer in ({**block, "delivery": {**block["delivery"], "attempts": 100}},
                       {**block, "request_id": "another"}, {**block, "answered_index": 1})]
    address = lambda row: format_address(row_address(row))
    assert len({address(row) for row in (winner, replay, other_request, other_choice)}) == len(_facts(runtime)) == 4
    facts = [row for row in read_room_source(runtime.root, 1)["rows"] if row.get("type") == "quiz_answer"]
    assert [row["row_address"] for row in facts] == [address(row) for row in (winner, other_request, other_choice)]
    assert [row["quiz"]["comment"] for row in facts] == [block["comment"]] * 3


def test_retry_heals_history_write_failure_from_the_winning_block(runtime, monkeypatch):
    _ask(runtime, "heal")
    real = message_bus.log_chat

    def fail_answer(*args, **kwargs):
        if kwargs.get("record_type") == "quiz_answer":
            raise OSError("simulated history write failure")
        return real(*args, **kwargs)

    monkeypatch.setattr(message_bus, "log_chat", fail_answer)
    status, result = _answer(runtime, "heal", request_id="same", index=0, comment="Accepted")
    assert status == 503 and result["reason_code"] == "quiz_history_write_failed"
    assert quiz_states(runtime.root, runtime.task["id"])["heal"]["answered_index"] == 0
    assert not _facts(runtime)
    monkeypatch.setattr(message_bus, "log_chat", real)
    status, result = _answer(runtime, "heal", request_id="same", index=1, comment="Retry payload")
    assert status == 200 and result["duplicate"] is True
    [fact] = _facts(runtime)
    assert fact["quiz"]["answered_index"] == 0 and fact["quiz"]["comment"] == "Accepted"
    [mailbox] = drain_owner_entries(runtime.root, runtime.task["id"], include_acknowledged=True)
    assert mailbox["text"] == _letter(fact) and MAILBOX_ROUTE_FACT not in fact["text"]


def test_answer_history_retry_keeps_the_same_physical_row_after_a_lost_receipt(runtime, monkeypatch):
    from ouroboros import dialogue_store, owner_quiz
    from ouroboros.chat_chain import row_address
    from ouroboros.gateway.task_decision import _record_quiz_answer_history

    _ask(runtime, "stable-block")
    task_id = runtime.task["id"]
    comment = "  Do it on Saturday.\nAfter lunch.  "
    accepted = owner_quiz.record_answered(runtime.root, task_id, quiz_id="stable-block", option_index=0,
                                         request_id="one-winner", comment=comment)
    assert accepted["ok"]
    block = accepted["block"]  # both calls use this exact snapshot, not a later POST's delivery fields

    def lost_receipt(*_args, **_kwargs):
        raise OSError("Lost the history receipt after append")

    with monkeypatch.context() as patch:
        patch.setattr(owner_quiz, "mark_quiz_history_written", lost_receipt)
        with pytest.raises(OSError, match="Lost the history receipt"):
            _record_quiz_answer_history(runtime.root, task_id, runtime.task, block, duplicate=False)
    client_id = f"quiz_answer:{task_id}:stable-block"
    [before] = dialogue_store.rows_by_client_id(runtime.root, client_id, chat_id=1)
    original = row_address(before.row)
    assert f"The owner pressed option 1 («First», the text of task {task_id}) and wrote: {comment}" in before.row["text"]
    assert "First benefit and cost" not in before.row["text"]  # pin the pre-change stored sentence, not its new renderer
    _record_quiz_answer_history(runtime.root, task_id, runtime.task, block, duplicate=True)
    [after] = dialogue_store.rows_by_client_id(runtime.root, client_id, chat_id=1)
    assert after.row == before.row and row_address(after.row) == original


def test_answer_history_uses_canonical_root_and_project_binding(runtime):
    from ouroboros.dialogue_evidence import read_room_source
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(runtime.root, "quiz-room", name="Quiz room")
    bind_task_to_project(runtime.root, runtime.task["id"], project["id"], origin={"absent": "system"})
    child = runtime.root / "child-drive"
    runtime.task["drive_root"] = str(child)
    _ask(runtime, "project", chat_id=project["chat_id"])
    assert _answer(runtime, "project", request_id="project-answer", comment="Keep the room")[0] == 200
    [fact] = _facts(runtime)
    assert fact["chat_id"] == project["chat_id"]
    assert not dialogue_test.log_rows(child / "logs" / "chat.jsonl")
    [mailbox] = drain_owner_entries(child, runtime.task["id"], include_acknowledged=True)
    assert mailbox["text"] == _letter(fact) and MAILBOX_ROUTE_FACT not in fact["text"]

    # A council's source of either room: the letter in the task's own store rides under the Project's one answer; Main
    # keeps no row of it and reads the same answer as the host's word about the task that asked.
    def told(chat):
        source = read_room_source(runtime.root, chat, task_id=runtime.task["id"], mailbox_root=child)
        return [row for row in source["rows"] if "Keep the room" in json.dumps(row)]

    [answer], [letter] = told(project["chat_id"]), told(1)
    assert answer["type"] == "quiz_answer"
    assert [sent["msg_id"] for sent in answer["mailbox_deliveries"]] == [mailbox["msg_id"]]
    assert letter["author"] == "host" and "Task task-quiz did not wait for this answer" in letter["text"]
    assert "You continued" not in letter["text"] and MAILBOX_ROUTE_FACT not in letter["text"]


def test_history_recovers_evicted_answer_without_an_extra_bubble(healthy_main, runtime):
    import json
    from ouroboros.gateway.history import make_chat_history_endpoint

    for index in range(18):
        qid = f"history-{index}"
        _ask(runtime, qid)
        assert _answer(runtime, qid, request_id=qid, index=1, comment=f"choice-{index}")[0] == 200
        _read(runtime, qid)  # only settled answers can leave the projection
    assert "history-0" not in quiz_states(runtime.root, runtime.task["id"])  # history must recover it
    cleanup_task_mailbox(runtime.root, runtime.task["id"])
    _readable_by_the_chain_reader(runtime.root)
    response = asyncio.run(make_chat_history_endpoint(runtime.root)(
        SimpleNamespace(query_params={"n_human": "100", "thread": "1"})))
    messages = json.loads(response.body)["messages"]
    cards = [row for row in messages if row.get("msg_type") == "quiz"]
    assert len(cards) == 18
    assert not [row for row in messages if row.get("system_type") == "quiz_answer"]
    first = next(row["quiz"] for row in cards if row["quiz"]["quiz_id"] == "history-0")
    assert first["state"] == "answered" and first["answered_index"] == 1
    assert first["comment"] == "choice-0" and first["options"][1]["recommended"] is True


def test_recent_room_and_history_share_parent_root_and_origin_membership(runtime):
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.gateway.history import _make_thread_filter
    from ouroboros.memory_inventory import open_room_rows
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, create_project

    project = create_project(runtime.root, "membership", name="Membership")
    bind_task_to_project(runtime.root, "parent", project["id"], origin={"absent": "system"})
    ChronicleStore(runtime.root).ensure_activated()
    for field in ("parent_task_id", "root_task_id"):
        message_bus.log_chat("out", 1, 0, field, task_id="child-" + field,
                             message_meta={field: "parent"}, drive_root=runtime.root)
    # The memory view's open rows of the Project's room (``memory_inventory``): the lineage of both rows.
    rows = [meta for _address, meta, _pos in open_room_rows(runtime.root, project["chat_id"])]
    assert {row["task_id"] for row in rows} == {"child-parent_task_id", "child-root_task_id"}
    assert open_room_rows(runtime.root, 1) == []  # bound by lineage: not Main's
    project_filter = _make_thread_filter(project["chat_id"], {project["chat_id"]}, [], RoomResolver(runtime.root))
    main_filter = _make_thread_filter(1, {project["chat_id"]}, [], RoomResolver(runtime.root))
    assert all(project_filter(row["chat_id"], row) and not main_filter(row["chat_id"], row) for row in rows)


def test_new_request_heals_committed_answer_before_projection_eviction(runtime):
    from ouroboros.owner_quiz import record_answered

    _ask(runtime, 'crash')
    # Exact crash boundary: projection committed, canonical history not written.
    assert record_answered(runtime.root, runtime.task['id'], quiz_id='crash', option_index=0,
                           request_id='winner', comment='Original owner answer')['ok']
    status, reply = _answer(runtime, 'crash', request_id='new-browser-request', index=1, comment='Losing payload')
    assert status == 409 and reply['answered_index'] == 0
    healed = _read(runtime, 'crash')  # the asker reads the healed winner, which settles it
    assert 'Original owner answer' in healed['text'] and 'Losing payload' not in healed['text']
    for i in range(16):
        _ask(runtime, f'following-{i}')
        assert _answer(runtime, f'following-{i}', request_id=f'following-{i}')[0] == 200
    cleanup_task_mailbox(runtime.root, runtime.task['id'])
    state.rotate_jsonl_log_if_needed(runtime.root, 'chat.jsonl', 'chat', max_bytes=1)
    assert 'crash' not in quiz_states(runtime.root, runtime.task['id'])
    [fact] = [row for row in _facts(runtime) if row['quiz']['quiz_id'] == 'crash']
    assert fact['quiz']['comment'] == 'Original owner answer'


def test_competing_request_history_failure_is_retryable_without_changing_winner(runtime, monkeypatch):
    from ouroboros.owner_quiz import record_answered

    _ask(runtime, 'recover-new-id')
    record_answered(runtime.root, runtime.task['id'], quiz_id='recover-new-id', option_index=0,
                    request_id='winner', comment='Winning choice')
    real = message_bus.log_chat
    def fail(*args, **kwargs):
        if kwargs.get('record_type') == 'quiz_answer':
            raise OSError('unavailable history')
        return real(*args, **kwargs)
    monkeypatch.setattr(message_bus, 'log_chat', fail)
    status, response = _answer(runtime, 'recover-new-id', request_id='loser', index=1)
    assert status == 503 and response['reason_code'] == 'quiz_history_write_failed'
    monkeypatch.setattr(message_bus, 'log_chat', real)
    status, response = _answer(runtime, 'recover-new-id', request_id='another-retry', index=1)
    assert status == 409 and response['answered_index'] == 0
    [fact] = _facts(runtime)
    assert fact['quiz']['comment'] == 'Winning choice'


@pytest.mark.parametrize('new_request_id', [False, True])
def test_history_failure_retry_delivers_winner_to_task(runtime, monkeypatch, new_request_id):
    _ask(runtime, 'redelivery')
    original = message_bus.log_chat
    def fail(*args, **kwargs):
        if kwargs.get('record_type') == 'quiz_answer':
            raise OSError('history unavailable')
        return original(*args, **kwargs)
    monkeypatch.setattr(message_bus, 'log_chat', fail)
    status, result = _answer(runtime, 'redelivery', request_id='winner', index=0, comment='Winning words')
    assert status == 503 and result['reason_code'] == 'quiz_history_write_failed'
    assert not drain_owner_entries(runtime.root, runtime.task['id'], include_acknowledged=True)
    monkeypatch.setattr(message_bus, 'log_chat', original)
    status, result = _answer(runtime, 'redelivery', request_id='new-id' if new_request_id else 'winner',
                             index=1, comment='Losing retry payload')
    assert status == (409 if new_request_id else 200)
    [message] = drain_owner_entries(runtime.root, runtime.task['id'], include_acknowledged=True)
    assert 'Winning words' in message['text'] and 'Losing retry payload' not in message['text']
    assert _answer(runtime, 'redelivery', request_id='another-competitor', index=1)[0] == 409
    assert len(drain_owner_entries(runtime.root, runtime.task['id'], include_acknowledged=True)) == 1


def test_new_request_delivery_failure_keeps_retryable_winning_answer(runtime, monkeypatch):
    from ouroboros.owner_quiz import record_answered
    from ouroboros import owner_mailbox

    _ask(runtime, 'mailbox-heal')
    record_answered(runtime.root, runtime.task['id'], quiz_id='mailbox-heal', option_index=0,
                    request_id='winner', comment='Only this answer')
    original = owner_mailbox.write_owner_message
    monkeypatch.setattr(owner_mailbox, 'write_owner_message', lambda *a, **kw: False)
    status, result = _answer(runtime, 'mailbox-heal', request_id='new-id', index=1)
    assert status == 503 and result['reason_code'] == 'mailbox_write_failed'
    monkeypatch.setattr(owner_mailbox, 'write_owner_message', original)
    assert _answer(runtime, 'mailbox-heal', request_id='another-id', index=1)[0] == 409
    [message] = drain_owner_entries(runtime.root, runtime.task['id'], include_acknowledged=True)
    assert 'Only this answer' in message['text']


def test_questions_by_one_asker_share_one_display_load_per_page(runtime, monkeypatch):
    from ouroboros.gateway.history import _collect_chat_rows
    from ouroboros.task_reads import TaskReads

    _ask(runtime, "first")
    _ask(runtime, "second")
    loads = []
    original = TaskReads.load

    def counted(reader, root, task_id):
        loads.append(task_id)
        return original(reader, root, task_id)

    def page():
        rows, _quota, gaps = _collect_chat_rows(
            runtime.root / "logs/chat.jsonl", runtime.root / "archive", 10, lambda *_: True, {},
            selected_entries=dialogue_test.chat_rows(runtime.root), replay_evidence=[], include_gaps=True)
        assert not gaps
        return {row["quiz"]["quiz_id"]: row["quiz"]["state"] for row in rows if row.get("msg_type") == "quiz"}

    monkeypatch.setattr(TaskReads, "load", counted)
    assert page() == {"first": "open", "second": "open"}
    assert loads == [runtime.task["id"]]
    assert _answer(runtime, "first", request_id="first-choice")[0] == 200
    loads.clear()
    assert page() == {"first": "answered", "second": "open"}
    assert loads == [runtime.task["id"]]


def test_an_answer_arriving_after_its_question_carries_its_delivery_as_it_is_now(runtime):
    """A room that already shows the question learns the answer from the arrival read alone (its live state frame
    missed): the evidence row is the recorded answer with the question's current delivery, never the answer-time
    snapshot that still says owed; the stored row keeps its own bytes."""
    from ouroboros.gateway.history import make_chat_history_endpoint
    from tests._dialogue import chat_rows

    def read(**params):
        response = asyncio.run(make_chat_history_endpoint(runtime.root)(
            SimpleNamespace(query_params={"thread": "1", **params})))
        return json.loads(response.body)

    _ask(runtime, "arrival")
    cursor = read()["after_cursor"]
    assert _answer(runtime, "arrival", request_id="arrival", index=0)[0] == 200
    [stored] = [row for row in _facts(runtime) if row["quiz"]["quiz_id"] == "arrival"]
    assert stored["quiz"]["delivery"]["state"] == "owed"  # what the answer row froze when it was written
    [owed] = [row["quiz"] for row in read(cursor=cursor)["messages"] if row.get("system_type") == "quiz_answer"]
    assert owed["question_delivery"]["state"] == "owed"  # unread by its task yet: still owed, said so
    _read(runtime, "arrival")
    [now] = [row["quiz"] for row in read(cursor=cursor)["messages"] if row.get("system_type") == "quiz_answer"]
    assert now["state"] == "answered" and now["question_delivery"] == {"kind": "answer", "state": "delivered"}
    assert [row for row in chat_rows(runtime.root) if row.get("type") == "quiz_answer"] == _facts(runtime)
    assert _facts(runtime)[-1] == stored  # the source row is unchanged


@pytest.mark.parametrize("block", [True, False], ids=["retained", "evicted"])
@pytest.mark.parametrize("selected", [False, True], ids=["home", "selected_project"])
def test_far_answer_navigation_keeps_exact_evidence_outside_page_coverage(runtime, block, selected):
    """An exact C answer stays readable after lifecycle eviction and after C starts another Project.
    Its question lives only at home; replay keeps C's evidence without claiming the intervening 200 rows."""
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chat_references import resolve_history_row
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.projects_registry import bind_task_to_project, create_project

    home = create_project(runtime.root, "question-home", name="Question home")
    _ask(runtime, "far", chat_id=home["chat_id"])
    for index in range(200):
        message_bus.log_chat("in", home["chat_id"], 0, f"Intervening {index}", drive_root=runtime.root)
    assert _answer(runtime, "far", request_id="far", index=1, comment="Keep this exact comment")[0] == 200
    _read(runtime, "far")
    [answer] = _facts(runtime)
    address = format_address(row_address(answer))
    answer_seq = resolve_history_row(runtime.root, address)[1]["seq"]
    if not block:
        for index in range(17):
            qid = f"evict-{index}"
            _ask(runtime, qid, chat_id=home["chat_id"])
            assert _answer(runtime, qid, request_id=qid)[0] == 200
            _read(runtime, qid)
        assert "far" not in quiz_states(runtime.root, runtime.task["id"])
    requested = home["chat_id"]
    if selected:
        project = create_project(runtime.root, "selected-answer", name="Selected answer")
        ref, words = owner_row_source(answer)
        bind_task_to_project(runtime.root, "new-work", project["id"], origin={"ref": ref, "text": words})
        requested = project["chat_id"]

    def read(chat, **params):
        response = asyncio.run(make_chat_history_endpoint(runtime.root)(SimpleNamespace(
            query_params={"chat_id": str(chat), "n_human": "20", "n_progress": "0", **params})))
        assert response.status_code == 200, response.body
        return json.loads(response.body)

    page = read(requested, around=address)
    if selected:
        assert page["anchor"] == {"state": "moved", "chat_id": home["chat_id"], "row_address": address}
        page = read(home["chat_id"], around=address)
    assert page["anchor"]["state"] == "found" and page["anchor"]["row_address"] == address
    replay = read(home["chat_id"], cursor=page["page_cursor"])
    for result in (page, replay):
        [card] = [row["quiz"] for row in result["messages"] if row.get("msg_type") == "quiz"
                  and row["quiz"]["quiz_id"] == "far"]
        assert card["state"] == "answered" and card["answered_index"] == 1
        assert card["comment"] == "Keep this exact comment" and card["answer_row_address"] == address
        assert not any(row.get("system_type") == "quiz_answer" for row in result["messages"])
        assert result["coverage"]["spans"]["chat"]["to"] <= answer_seq
    assert page["coverage"] == replay["coverage"]
    # The opaque cursor may name only one frozen, readable answer of this room, never an arbitrary row.
    from ouroboros.gateway.history_paging import decode_cursor, encode_cursor
    cursor = decode_cursor(page["page_cursor"], home["chat_id"], page["coverage"]["view"])
    for invalid in (-1, True, cursor["upper"]["chat"], str(answer_seq), answer_seq - 1):
        response = asyncio.run(make_chat_history_endpoint(runtime.root)(SimpleNamespace(query_params={
            "chat_id": str(home["chat_id"]), "cursor": encode_cursor({**cursor, "answer_seq": invalid})})))
        assert response.status_code == 400 and json.loads(response.body)["error"] == "history_cursor_invalid"


def test_selected_garden_answer_and_its_comment_survive_a_competing_page_row(runtime):
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.owner_quiz import quiz_answer_frame
    from ouroboros.projects_registry import create_project
    from ouroboros.utils import utc_now_iso

    room = create_project(runtime.root, "garden", name="Garden")["chat_id"]
    _ask(runtime, "garden-legend", chat_id=room)
    assert _answer(runtime, "garden-legend", request_id="garden", index=0, comment="Blue for peas")[0] == 200
    _read(runtime, "garden-legend")
    [nearby] = _facts(runtime)
    for index in range(20):
        message_bus.log_chat("in", room, 0, f"Garden bed {index}", drive_root=runtime.root)
    quiz = {**nearby["quiz"], "answered_index": 1, "comment": "Gold for beans"}
    selected = {**nearby, "ts": utc_now_iso(), "quiz": quiz, "text": quiz_answer_frame(quiz, 1, quiz["comment"])}
    entry = ds.append(runtime.root, "chat", selected)
    address = format_address(row_address(entry.row))

    def read(**params):
        response = asyncio.run(make_chat_history_endpoint(runtime.root)(SimpleNamespace(
            query_params={"chat_id": str(room), "n_human": "4", "n_progress": "0", **params})))
        assert response.status_code == 200, response.body
        return json.loads(response.body)

    page = read(around=address)
    assert page["anchor"]["state"] == "found"
    replay = read(cursor=page["page_cursor"])
    assert replay["coverage"] == page["coverage"]
    for result in (page, replay):
        [card] = [m["quiz"] for m in result["messages"] if m.get("msg_type") == "quiz"]
        assert (card["state"], card["answer_row_address"], card["answered_index"], card["comment"]) == (
            "answered", address, 1, "Gold for beans")
        assert result["coverage"]["spans"]["chat"]["to"] < entry.seq
        assert not any(m.get("system_type") == "quiz_answer" for m in result["messages"])


@pytest.mark.parametrize("room", ["main", "project"])
def test_settled_cards_show_no_saved_delivery_once_their_blocks_are_evicted(runtime, room):
    """Reviews of the question quote, on the production path: ``send_quiz`` stores its card while the publication is
    still owed (``mark_published`` follows the write), and the answer and closure rows freeze the delivery they still
    owed. While a block holds the question, its card and Main's pointer to a Project's card show that block's delivery,
    an unread answer's real owed included. Once the asker reads its answer and later questions evict both settled
    blocks, the cards keep the recorded answer and closure and name no delivery, nor does the evidence those rows
    replay."""
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.owner_quiz import OWNER_CLOSE_REASON
    from ouroboros.projects_registry import create_project

    chat = create_project(runtime.root, "planning", name="Planning")["chat_id"] if room == "project" else 1

    def read(chat_id, **params):
        response = asyncio.run(make_chat_history_endpoint(runtime.root)(
            SimpleNamespace(query_params={"chat_id": str(chat_id), **params})))
        assert response.status_code == 200, response.body
        return json.loads(response.body)

    def shown():  # the room's cards, and Main's pointers to them when the room is a Project
        cards = {row["quiz"]["quiz_id"]: row["quiz"] for row in read(chat)["messages"] if row.get("msg_type") == "quiz"}
        return cards, {row["quiz_id"]: row for row in read(1)["messages"]
                       if row.get("system_type") == "project_question_pointer"}

    _ask(runtime, "answered", chat_id=chat)
    _ask(runtime, "closed", chat_id=chat)
    published = [row["quiz"] for row in dialogue_test.chat_rows(runtime.root) if row.get("type") == "quiz"]
    assert [quiz["question_delivery"] for quiz in published] == [{"kind": "publication", "state": "owed"}] * 2
    assert shown()[0]["answered"]["question_delivery"] == {"kind": "publication", "state": "delivered"}  # the block's
    cursor = read(chat)["after_cursor"]
    assert _answer(runtime, "answered", request_id="pick", index=1)[0] == 200
    owed = {"kind": "answer", "state": "owed", "reason_code": "awaiting_recipient_read"}
    cards, pointers = shown()
    assert cards["answered"]["question_delivery"] == owed  # its asker has not read it yet
    if room == "project":
        assert pointers["answered"]["question_delivery"] == owed
    status, closed = asyncio.run(answer_decision(runtime.root, {
        "request_id": "close", "decision_id": f"quiz:{runtime.task['id']}:closed", "action": "close"}))
    assert status == 200, closed
    _read(runtime, "answered")
    for index in range(16):  # the asker asks on: the cap evicts both settled blocks
        record_asked(runtime.root, runtime.task["id"], quiz_id=f"later-{index}", question=f"Later {index}?",
                     options=["Yes"])
    assert {"answered", "closed"}.isdisjoint(quiz_states(runtime.root, runtime.task["id"]))
    decisions = {row["quiz"]["quiz_id"]: row for row in dialogue_test.chat_rows(runtime.root)
                 if row.get("type") in {"quiz_answer", "quiz_closed"}}
    assert {quiz_id: row["quiz"]["delivery"]["state"] for quiz_id, row in decisions.items()} == {
        "answered": "owed", "closed": "owed"}  # what each row froze when it was written
    cards, pointers = shown()
    assert (cards["answered"]["state"], cards["answered"]["answered_index"], cards["answered"]["answer_row_address"]) == (
        "answered", 1, format_address(row_address(decisions["answered"])))
    assert (cards["closed"]["state"], cards["closed"]["closed_reason"]) == ("closed", OWNER_CLOSE_REASON)
    evidence = [row["quiz"] for row in read(chat, cursor=cursor)["messages"]
                if row.get("system_type") in {"quiz_answer", "quiz_closed"}]
    assert sorted(quiz["quiz_id"] for quiz in evidence) == ["answered", "closed"]
    for quiz in (cards["answered"], cards["closed"], *evidence):
        assert not {"question_delivery", "delivery"} & set(quiz), quiz
    if room == "project":
        assert {quiz_id: row["quiz_state"] for quiz_id, row in pointers.items()} == {"answered": "answered", "closed": "closed"}
        assert not any("question_delivery" in row for row in pointers.values()), pointers
