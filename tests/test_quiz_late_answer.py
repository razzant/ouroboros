"""The LATE owner quiz answer (owner decision В17a=A, retiring 30=A).

A card no longer dies with its author: after the task-done seam has flipped the
block to ``expired_terminal``, the ingress still ACCEPTS an answer, stamps
``answered_after_terminal`` for audit, and — because no mailbox will ever be
drained — delivers the recorded answer into the card's own chat as the owner's
own message through the NAMED ingress ``message_bus.accept_local_message``
(idempotent per ``client_message_id``). The ingress-side siblings of these
invariants live in ``tests/test_quiz_answer.py``; the durable evidence half is
``tests/test_quiz_history_evidence.py``.
"""

from __future__ import annotations

from tests import _dialogue as dialogue_test

import json

import pytest

from ouroboros.owner_quiz import (
    LATE_ANSWER_ROUTE_FACT,
    STATE_ANSWERED,
    quiz_states,
    reconcile_terminal,
    record_asked,
)
from tests.test_quiz_answer import _decision_app, _post

# TZ-2 B3: the model-facing first line of every late answer (never the owner's row).
LATE_HEAD = "[Late answer to a question asked by task {}, which had finished]"


def _late_bridge(tmp_path, monkeypatch):
    """A real bridge and explicit fixture publication witnesses for named late delivery."""
    import supervisor.message_bus as mb
    from ouroboros.owner_quiz import record_publication
    from ouroboros.task_store import task_facts

    for task_id in task_facts(tmp_path):
        for quiz_id, block in quiz_states(tmp_path, task_id).items():
            if "chat_id" in block:
                record_publication(tmp_path, task_id, quiz_id, block["chat_id"])

    bridge = mb.LocalChatBridge()
    frames = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(mb, "DATA_DIR", tmp_path)
    monkeypatch.setattr(mb, "_BRIDGE", bridge)
    return bridge, frames


def _inbox(bridge):
    queued = []
    while True:
        try:
            queued.append(bridge._inbox.get_nowait())
        except Exception:
            return queued


def _accepted_rows(tmp_path, client_message_id):
    return [row for row in (json.loads(line) for line in
                            dialogue_test.log_text(tmp_path / "logs" / "chat.jsonl").splitlines())
            if row.get("client_message_id") == client_message_id]



def _assert_host_snapshot(ref, task_id, quiz_id):
    assert set(ref) == {"task_id", "quiz_id", "answer_snapshot"}
    assert (ref["task_id"], ref["quiz_id"]) == (task_id, quiz_id)
    snapshot = ref["answer_snapshot"]
    assert snapshot["task_id"] == task_id
    assert snapshot["quiz"]["quiz_id"] == quiz_id
    assert snapshot["quiz"]["state"] == STATE_ANSWERED
    assert snapshot["quiz"]["answered_after_terminal"] is True

def test_ingress_late_answer_is_accepted_and_delivered_as_an_owner_message(tmp_path, monkeypatch):
    """Owner decision В17a=A (retiring 30=A): the card outlives its author.

    A late answer is RECORDED on the expired block (with the audit flag) and,
    because no mailbox will ever be drained, delivered into the card's own chat
    as the owner's own message through the NAMED ingress — whose canonical row
    is the acceptance receipt and whose client_message_id makes a retry rejoin
    instead of enqueueing a second time."""
    record_asked(tmp_path, "task-1", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=1)
    reconcile_terminal(tmp_path, "task-1")  # the task settled
    bridge, frames = _late_bridge(tmp_path, monkeypatch)
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1",
                       "option_index": 1, "comment": "prod parity"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["state"] == STATE_ANSWERED and body["answered_index"] == 1
    assert body["answered_after_terminal"] is True and body["forwarded"] is True
    block = quiz_states(tmp_path, "task-1")["q1"]
    assert block["state"] == STATE_ANSWERED and block["answered_after_terminal"] is True

    source_id = "quiz_late_answer:task-1:q1"
    [queued] = _inbox(bridge)
    assert queued["chat_id"] == 1 and queued["user_id"] == 1 and queued["source"] == "web"
    assert queued["client_message_id"] == source_id
    # The owner's row and bubble are the HUMAN's words (the verbatim comment),
    # never the host frame; provenance is its own field and the real
    # transport's client_surface is never substituted.
    assert queued["text"] == "prod parity"
    assert "[Owner quiz answer]" not in queued["text"]
    _assert_host_snapshot(queued["task_metadata"]["late_answer"], "task-1", "q1")
    assert "client_surface" not in queued["task_metadata"]
    # The same user bubble the owner's own typing produces.
    echo = [f for f in frames if f.get("type") == "chat" and f.get("role") == "user"]
    assert len(echo) == 1 and echo[0]["client_message_id"] == source_id
    assert echo[0]["chat_id"] == 1 and echo[0]["content"] == queued["text"]
    [row] = _accepted_rows(tmp_path, source_id)
    assert row["text"] == echo[0]["content"] == "prod parity"
    # The live echo states the same durable-acceptance fact as the canonical row
    # (history replays it), so the bubble says `Input saved` before a reload too.
    assert row["ingress_accepted"] is True and echo[0]["ingress_accepted"] is True

    # A retry of the SAME request re-enters delivery; the named ingress rejoins.
    again = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1",
                        "option_index": 1, "comment": "prod parity"})
    assert again.status_code == 200 and again.json()["duplicate"] is True
    assert again.json()["forwarded"] is True
    assert _inbox(bridge) == [] and len(_accepted_rows(tmp_path, source_id)) == 1
    assert len([f for f in frames if f.get("type") == "chat"]) == 1


def test_a_late_file_alone_is_the_owners_message_with_its_file_and_no_invented_words(tmp_path, monkeypatch):
    """A Telegram Reply's file answering a finished task's card: the named ingress records the owner's row with that
    file and the host placeholder (no words of theirs), and the late consumer reads it as their input with its file,
    never as an answer that is unavailable."""
    import asyncio

    from ouroboros import chat_uploads
    from ouroboros.answer_facts import card_input
    from ouroboros.gateway import task_decision as td

    record_asked(tmp_path, "task-1", quiz_id="q1", question="Which screen?", options=["A", "B"],
                 assumption="A meanwhile", chat_id=1)
    reconcile_terminal(tmp_path, "task-1")
    bridge, frames = _late_bridge(tmp_path, monkeypatch)
    monkeypatch.setattr(td, "_live_root_task", lambda task_id, **_: (None, "task_not_live"))
    _path, ref = chat_uploads.store_upload(b"\x89PNG\r\n\x1a\nshot", "shot.png", data_dir=tmp_path)

    status, body = asyncio.run(td.answer_decision(tmp_path, {"request_id": "tg:9:m:1:5", "decision_id": "quiz:task-1:q1"},
                                                  source="skill:telegram", attachments=[ref]))

    assert status == 200 and body["forwarded"] is True and body["attachments"][0]["name"] == "shot.png"
    [queued] = _inbox(bridge)
    # The queue carries the host's placeholder for a wordless message; the turn's model text is the rebuilt card.
    assert queued["text"] == "(image attached)" and queued["task_metadata"]["chat_attachments"] == [ref]
    _assert_host_snapshot(queued["task_metadata"]["late_answer"], "task-1", "q1")
    [row] = _accepted_rows(tmp_path, "quiz_late_answer:task-1:q1")
    assert row["text"] == "(image attached)" and row["text_placeholder"] is True
    assert [item["upload"] for item in row["attachments"]] == [ref["upload"]]
    [echo] = [f for f in frames if f.get("type") == "chat" and f.get("role") == "user"]
    assert echo["text_placeholder"] is True and [item["name"] for item in echo["attachments"]] == ["shot.png"]
    fact = card_input(queued["task_metadata"], tmp_path)
    assert (fact["source"], fact["content"], fact["attachments"]) == ("owner_mailbox", "", [ref])


def test_an_answer_the_live_task_received_is_not_forwarded_when_retried_after_it_ended(tmp_path, monkeypatch):
    """A lost HTTP response and the UI's retry of the SAME request after the task ended
    must not turn an answer the task already received into a second owner turn: delivery
    follows the persisted acceptance route (answered_after_terminal), not liveness now."""
    record_asked(tmp_path, "task-2", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=1)
    bridge, frames = _late_bridge(tmp_path, monkeypatch)
    live = _decision_app(tmp_path, monkeypatch, live_task={"id": "task-2"})
    first = _post(live, {"request_id": "r2", "decision_id": "quiz:task-2:q1", "option_index": 0})
    assert first.status_code == 200, first.text
    assert first.json()["duplicate"] is False and not first.json().get("forwarded")
    assert "answered_after_terminal" not in quiz_states(tmp_path, "task-2")["q1"]
    from ouroboros.owner_mailbox import drain_owner_entries, acknowledge_transcript_entry
    [entry] = drain_owner_entries(tmp_path, "task-2", set())
    assert acknowledge_transcript_entry(tmp_path, "task-2", entry)
    reconcile_terminal(tmp_path, "task-2")  # the task ended after reading the answer
    gone = _decision_app(tmp_path, monkeypatch, live_task=None)
    again = _post(gone, {"request_id": "r2", "decision_id": "quiz:task-2:q1", "option_index": 0})
    assert again.status_code == 200 and again.json()["duplicate"] is True
    assert not again.json().get("forwarded")
    assert _inbox(bridge) == [] and not [f for f in frames if f.get("type") == "chat"]


def test_a_relayed_late_answer_keeps_the_relaying_skill_as_its_source(tmp_path, monkeypatch):
    """A late answer relayed by a transport skill (Telegram) is the owner's message from THAT
    transport, never a web message (astra round 3)."""
    import asyncio

    from ouroboros.gateway import task_decision as td

    record_asked(tmp_path, "task-3", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=1)
    reconcile_terminal(tmp_path, "task-3")
    bridge, frames = _late_bridge(tmp_path, monkeypatch)
    _decision_app(tmp_path, monkeypatch, live_task=None)  # binds the ingress's task lookup
    status, body = asyncio.run(td.answer_decision(
        tmp_path, {"request_id": "r3", "decision_id": "quiz:task-3:q1", "option_index": 1},
        source="skill:telegram"))
    assert status == 200 and body["forwarded"] is True
    [queued] = _inbox(bridge)
    assert queued["source"] == "skill:telegram" and queued["chat_id"] == 1
    echo = [f for f in frames if f.get("type") == "chat" and f.get("role") == "user"]
    assert echo and echo[0].get("source") == "skill:telegram"
    # Only a web acceptance row carries the typed fact; the echo never invents it.
    [row] = _accepted_rows(tmp_path, "quiz_late_answer:task-3:q1")
    assert "ingress_accepted" not in row and "ingress_accepted" not in echo[0]


def test_ingress_heals_an_unreconciled_quiz_of_a_dead_task(tmp_path, monkeypatch):
    """Crash window: the author died before the task-done seam expired its open
    quiz. The ingress still heals the lifecycle first — so the accepted late
    answer carries answered_after_terminal — and no mailbox control is written
    for a task nobody will drain."""
    from ouroboros.owner_mailbox import drain_owner_entries

    record_asked(tmp_path, "task-1", quiz_id="q1", question="?", options=["A", "B"],
                 assumption="a", chat_id=1)
    _late_bridge(tmp_path, monkeypatch)
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1",
                       "option_index": 0})
    assert resp.status_code == 200, resp.text
    assert resp.json()["answered_after_terminal"] is True
    block = quiz_states(tmp_path, "task-1")["q1"]
    assert block["state"] == STATE_ANSWERED and block["reconciled_at"]
    assert not drain_owner_entries(tmp_path, "task-1", set())


def test_legacy_late_answer_without_publication_proof_retains_a_routing_gap(tmp_path, monkeypatch):
    """Today's task chat does not prove where an older card was published."""
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "task-1", "completed", chat_id=1)
    record_asked(tmp_path, "task-1", quiz_id="q1", question="?", options=["A", "B"],
                 assumption="a")
    assert "chat_id" not in quiz_states(tmp_path, "task-1")["q1"]
    bridge, _frames = _late_bridge(tmp_path, monkeypatch)
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1",
                       "option_index": 0})
    assert resp.status_code == 200 and resp.json()["forwarded"] is False
    assert resp.json()["reason_code"] == "publication_address_unknown"
    assert resp.json()["question_delivery"]["state"] == "owed"
    assert _inbox(bridge) == []


@pytest.mark.parametrize("chat_id,reason", [(-1001, "a2a_chat"), (0, "hidden_chat")])
def test_late_answer_to_a_machine_or_hidden_chat_is_recorded_but_not_forwarded(
    tmp_path, monkeypatch, chat_id, reason,
):
    """Canonical chat-id policy: synthetic A2A traffic has no owner turn to
    start and the hidden partition is a destination no surface reads. The answer
    is still recorded; the reply says honestly that nothing was delivered."""
    record_asked(tmp_path, "task-1", quiz_id="q1", question="?", options=["A", "B"],
                 assumption="a", chat_id=chat_id)
    reconcile_terminal(tmp_path, "task-1")
    bridge, frames = _late_bridge(tmp_path, monkeypatch)
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1",
                       "option_index": 0})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["answered_after_terminal"] is True and body["forwarded"] is False
    assert body["reason_code"] == reason
    assert quiz_states(tmp_path, "task-1")["q1"]["state"] == STATE_ANSWERED
    assert _inbox(bridge) == [] and not [f for f in frames if f.get("type") == "chat"]


def test_a_second_answer_to_a_settled_card_is_still_a_first_wins_409(tmp_path, monkeypatch):
    """First-wins is untouched by the late path: only the transition from
    expired to answered delivers, and a competing request learns the winner."""
    record_asked(tmp_path, "task-1", quiz_id="q1", question="?", options=["A", "B"],
                 assumption="a", chat_id=1)
    reconcile_terminal(tmp_path, "task-1")
    bridge, _frames = _late_bridge(tmp_path, monkeypatch)
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    assert _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1",
                       "option_index": 1}).status_code == 200
    _inbox(bridge)
    loser = _post(app, {"request_id": "r2", "decision_id": "quiz:task-1:q1",
                        "option_index": 0})
    assert loser.status_code == 409
    # Never a fabricated expiry: the true state is what the card settles on.
    assert loser.json()["state"] == STATE_ANSWERED
    assert loser.json()["answered_index"] == 1
    assert _inbox(bridge) == []


def _real_liveness_app(tmp_path, monkeypatch):
    """The decision app with the REAL queue-backed liveness read (no lambda stub)."""
    from starlette.applications import Starlette
    from starlette.routing import Route

    from ouroboros.gateway import task_decision as td

    monkeypatch.setattr(td, "request_drive_root", lambda request: tmp_path)
    return Starlette(routes=[Route("/api/decisions", endpoint=td.api_decision_answer, methods=["POST"])])


@pytest.mark.parametrize("settled", [True, False])
def test_an_answer_during_settled_post_work_takes_the_late_path_not_the_dead_mailbox(
    tmp_path, monkeypatch, settled,
):
    """TZ-2 D15 at quiz ingress: a root whose result settled while its worker still
    runs paid post-work is still in RUNNING, but its solve loop no longer drains
    the mailbox — terminal cleanup would erase an answer written there unread.
    The same actor-drive settlement fact the owner-mail routing guard reads sends
    the answer through the late path instead: accepted with the audit flag and
    delivered into the card's chat as the owner's own message. A root whose
    result has not settled still receives the answer as its mailbox control."""
    import supervisor.queue as q

    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, drain_owner_entries
    from ouroboros.task_results import write_task_result

    task = {"id": "task-3", "chat_id": 1, "root_task_id": "task-3", "delegation_role": "root",
            "metadata": {}, "drive_root": str(tmp_path)}
    monkeypatch.setattr(q, "RUNNING", {"task-3": {"task": task}}, raising=False)
    monkeypatch.setattr(q, "PENDING", [], raising=False)
    record_asked(tmp_path, "task-3", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=1)
    record_asked(tmp_path, "task-3", quiz_id="q2", question="Which cache?",
                 options=["redis", "none"], assumption="none meanwhile", chat_id=1)
    write_task_result(tmp_path, "task-3", "completed" if settled else "running", result="answer",
                      root_phase_checkpoint={"post_task_synthesis": "running" if settled else "pending_once"})
    bridge, frames = _late_bridge(tmp_path, monkeypatch)
    app = _real_liveness_app(tmp_path, monkeypatch)
    resp = _post(app, {"request_id": "r3", "decision_id": "quiz:task-3:q1", "option_index": 1})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    block = quiz_states(tmp_path, "task-3")["q1"]
    mailbox = drain_owner_entries(tmp_path, "task-3")
    if settled:
        assert body["answered_after_terminal"] is True and body["forwarded"] is True
        assert block["state"] == STATE_ANSWERED and block["answered_after_terminal"] is True
        assert mailbox == []  # nothing is labelled delivered into a mailbox nobody drains
        [queued] = _inbox(bridge)
        assert queued["client_message_id"] == "quiz_late_answer:task-3:q1"
        _assert_host_snapshot(queued["task_metadata"]["late_answer"], "task-3", "q1")
        # The sibling card healed here is told now: the task-done seam announces
        # only what it expires itself.
        assert quiz_states(tmp_path, "task-3")["q2"]["state"] == "expired_terminal"
        states = [(f["quiz_id"], f["state"]) for f in frames if f.get("type") == "quiz_state"]
        assert states == [("q2", "expired_terminal"), ("q1", STATE_ANSWERED)]
    else:
        assert "answered_after_terminal" not in body and "answered_after_terminal" not in block
        assert [row["kind"] for row in mailbox] == [KIND_QUIZ_ANSWER]
        assert _inbox(bridge) == []
        assert quiz_states(tmp_path, "task-3")["q2"]["state"] == "open"
def test_a_button_only_late_answer_speaks_the_pressed_option_as_the_owner(tmp_path, monkeypatch):
    """No comment: the owner's row, queued text and bubble are the pressed
    option exactly as the button showed it (the ingress refuses empty text),
    and still never the English host frame."""
    record_asked(tmp_path, "task-1", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=1)
    reconcile_terminal(tmp_path, "task-1")
    bridge, frames = _late_bridge(tmp_path, monkeypatch)
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1", "option_index": 1})
    assert resp.status_code == 200 and resp.json()["forwarded"] is True
    [queued] = _inbox(bridge)
    assert queued["text"] == "2. postgres"
    [echo] = [f for f in frames if f.get("type") == "chat" and f.get("role") == "user"]
    [row] = _accepted_rows(tmp_path, "quiz_late_answer:task-1:q1")
    assert echo["content"] == row["text"] == "2. postgres"
    assert "[Owner quiz answer]" not in row["text"]


def test_a_retry_of_a_late_answer_accepted_with_the_old_frame_text_rejoins(tmp_path, monkeypatch):
    """A late answer accepted before the row carried only the owner's words has
    the host frame under the same id; a retry now rejoins that delivery instead
    of failing forever on the text mismatch or enqueueing a second owner turn."""
    import supervisor.message_bus as mb

    record_asked(tmp_path, "task-1", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=1)
    reconcile_terminal(tmp_path, "task-1")
    bridge, frames = _late_bridge(tmp_path, monkeypatch)
    mb.log_chat("in", 1, 1, "[Owner quiz answer] quiz q1 -- old frame", source="web",
                client_message_id="quiz_late_answer:task-1:q1", drive_root=tmp_path,
                require_write=True)
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1", "option_index": 1})
    assert resp.status_code == 200, resp.text
    assert resp.json()["forwarded"] is False
    assert resp.json()["reason_code"] == "late_answer_delivery_unknown"
    assert _inbox(bridge) == [] and not [f for f in frames if f.get("type") == "chat"]
    assert len(_accepted_rows(tmp_path, "quiz_late_answer:task-1:q1")) == 1


def _answered_late(tmp_path, *, option_index, comment="", reply_excerpt=None):
    from ouroboros.owner_quiz import record_answered

    record_asked(tmp_path, "task-1", quiz_id="q1", question="Which db for the pilot?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=1)
    reconcile_terminal(tmp_path, "task-1")
    outcome = record_answered(tmp_path, "task-1", quiz_id="q1", option_index=option_index,
                              request_id="r1", comment=comment, reply_excerpt=reply_excerpt, allow_expired=True)
    assert outcome["ok"] is True
    return outcome["block"]


def test_the_drained_late_answer_gives_the_model_the_rebuilt_frame_while_the_row_stays_human(tmp_path):
    """Project-room mailbox delivery: the entry (and the owner's row) carry only
    the owner's words; the drain rebuilds the FULL card frame from the stored
    block for the model and records the owner directive with that frame."""
    import queue as queue_mod
    from types import SimpleNamespace

    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message

    block = _answered_late(tmp_path, option_index=None, comment="neither -- use duckdb",
                           reply_excerpt={"text": "for the pilot", "start_utf16": None})
    assert write_owner_message(
        tmp_path, "neither -- use duckdb", "live-root", msg_id="quiz_late_answer:task-1:q1:live-root",
        client_message_id="quiz_late_answer:task-1:q1",
        late_answer={"task_id": "task-1", "quiz_id": "q1"},
    )
    [entry] = drain_owner_entries(tmp_path, "live-root", set(), include_acknowledged=True)
    assert entry["text"] == "neither -- use duckdb"
    assert entry["late_answer"] == {"task_id": "task-1", "quiz_id": "q1"}

    ctx = SimpleNamespace()
    messages = [{"role": "user", "content": "Initial requirement"}]
    _drain_incoming_messages(messages, queue_mod.Queue(), tmp_path, "live-root", None, set(),
                             owner_ctx=ctx)
    delivered = str(messages[-1]["content"])
    assert f"{LATE_HEAD.format('task-1')}\n[Owner quiz answer] quiz q1" in delivered
    assert f"asked {block['asked_at']}" in delivered and f"answered {block['answered_at']}" in delivered
    assert ("Question was: Which db for the pilot?\n(host record: the owner's Reply quotes this part of the card, as their client "
            'reports it: "for the pilot")\n') in delivered
    assert ("The owner answered in their own words without choosing an offered option. "
            "Verbatim: neither -- use duckdb") in delivered
    assert delivered.count(LATE_ANSWER_ROUTE_FACT) == 1  # at delivery the host states its own route
    [directive] = [row for row in ctx._owner_directives if row["source"] == "owner_mailbox"]
    assert directive["content"] == "neither -- use duckdb"
    # The steer relay's delivery fact stays the owner's own message.
    assert ctx.last_owner_delivery["text"] == "neither -- use duckdb"


def test_the_namer_of_a_late_answers_work_reads_the_part_it_quotes_between_the_question_and_the_words(tmp_path):
    from ouroboros.project_naming import late_input_names

    quoting = _answered_late(tmp_path, option_index=None, comment="this one, today", reply_excerpt={"text": "for the pilot", "start_utf16": None})
    plain = {key: value for key, value in quoting.items() if key != "reply_excerpt"}
    for quiz, between in ((quoting, ["for the pilot"]), (plain, [])):
        late = {"late_answer": {"task_id": "task-1", "quiz_id": "q1", "answer_snapshot": {"task_id": "task-1", "quiz": quiz}}}
        name, naming = late_input_names(tmp_path, late, "this one, today")
        assert naming.split("\n") == ["Which db for the pilot?", *between, "this one, today"]
        assert "for the pilot" not in name.removeprefix("Which db for the pilot?"), "the admission name stays the question's"


def test_an_ordinary_mailbox_message_is_not_reframed(tmp_path):
    """The still-working case: a mailbox message without late_answer provenance
    reaches the model as the owner's words, unchanged."""
    import queue as queue_mod
    from types import SimpleNamespace

    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import write_owner_message

    _answered_late(tmp_path, option_index=1)
    assert write_owner_message(tmp_path, "please also fix the test", "live-root", msg_id="m1")
    ctx = SimpleNamespace()
    messages = [{"role": "user", "content": "Initial requirement"}]
    _drain_incoming_messages(messages, queue_mod.Queue(), tmp_path, "live-root", None, set(),
                             owner_ctx=ctx)
    delivered = str(messages[-1]["content"])
    assert "please also fix the test" in delivered and "[Owner quiz answer]" not in delivered


def test_an_unreadable_card_is_disclosed_with_the_owners_words(tmp_path):
    """The block is gone (evicted, or the task result unreadable): the model
    gets the owner's words plus one host line naming the quiz, never silence."""
    import queue as queue_mod
    from types import SimpleNamespace

    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import write_owner_message

    assert write_owner_message(
        tmp_path, "2. postgres", "live-root", msg_id="late-1",
        late_answer={"task_id": "task-gone", "quiz_id": "q9"},
    )
    ctx = SimpleNamespace()
    messages = [{"role": "user", "content": "Initial requirement"}]
    _drain_incoming_messages(messages, queue_mod.Queue(), tmp_path, "live-root", None, set(),
                             owner_ctx=ctx)
    delivered = str(messages[-1]["content"])
    assert "[Late answer to a question asked by task task-gone, which is not reading]\n2. postgres\n" in delivered
    assert "answers quiz q9; that card could not be read" in delivered
    assert "[Owner quiz answer]" not in delivered and delivered.count(LATE_ANSWER_ROUTE_FACT) == 1


def test_a_late_answer_direct_turn_starts_with_the_rebuilt_frame(tmp_path, monkeypatch):
    """Main / no live root: the late answer starts an ordinary owner turn whose
    task carries the late_answer provenance; the carrier's first step rebuilds the
    frame, so the model's first user content (and therefore the run's initial owner
    directive) is the rebuilt frame, while the owner's row stays their words. A turn
    without that provenance is unchanged."""
    from ouroboros.context import build_user_content
    from tests.test_attachment_staging import carried_turn

    block = _answered_late(tmp_path, option_index=1, comment="prod parity")

    class _Agent:
        task = None

        def handle_task(self, task):
            self.task = task
            return []

    agent = _Agent()
    carried_turn(monkeypatch, tmp_path, agent, 1, "prod parity", None, task_metadata={
        "client_message_id": "quiz_late_answer:task-1:q1",
        "late_answer": {"task_id": "task-1", "quiz_id": "q1"},
    })
    content = str(build_user_content(agent.task))
    assert agent.task["text"].startswith(LATE_HEAD.format("task-1") + "\n[Owner quiz answer] quiz q1")
    assert LATE_HEAD.format("task-1") in content
    assert f"answered {block['answered_at']}" in content
    assert "The owner pressed option 2 («postgres», the text of task task-1) and wrote: prod parity" in content

    plain = _Agent()
    carried_turn(monkeypatch, tmp_path, plain, 1, "prod parity", None, task_metadata={"client_message_id": "m-2"})
    assert plain.task["text"] == "prod parity"


def test_a_late_answer_bypasses_an_unrelated_project_reader(tmp_path, monkeypatch):
    """End to end through the real bridge intake: a late answer in a Project room whose
    one live root is unrelated work is never that root's addressed mail (it hears the room's
    words as context only); a fresh head receives the answer with its typed late_answer provenance."""
    from types import SimpleNamespace

    import server
    import supervisor.message_bus as mb
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import ROUTED_BY_HEAD
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "racer")
    chat_id = int(project["chat_id"])
    record_asked(tmp_path, "task-1", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=chat_id)
    reconcile_terminal(tmp_path, "task-1")
    bridge, _frames = _late_bridge(tmp_path, monkeypatch)
    monkeypatch.setattr(mb, "load_state", lambda: {"session_id": "s-1"})
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1",
                       "option_index": 1, "comment": "prod parity"})
    assert resp.status_code == 200 and resp.json()["forwarded"] is True

    heads = []
    pending = [{"id": "pending-root", "chat_id": chat_id, "root_task_id": "pending-root",
                "delegation_role": "root", "drive_root": str(tmp_path), "project_id": project["id"]}]
    ctx = SimpleNamespace(
        DRIVE_ROOT=tmp_path, PENDING=[], RUNNING={"pending-root": {"task": pending[0]}},
        load_state=lambda: {"owner_id": 1, "owner_chat_id": 1, "session_id": "s-1"},
        update_state=lambda fn: fn({"owner_id": 1, "owner_chat_id": 1}),
        consciousness=SimpleNamespace(inject_observation=lambda _text: None),
        get_chat_agent=lambda: SimpleNamespace(_busy=False),
        handle_chat_direct=lambda *a, **k: heads.append((a, k)),
        send_with_budget=lambda *a, **k: None,
    )
    monkeypatch.setattr(bridge, "send_routing_ack", lambda *a, **k: None, raising=False)
    server._process_bridge_updates(bridge, 0, ctx)

    [context] = drain_owner_entries(tmp_path, "pending-root", set())
    assert context["msg_id"].startswith("relay:carry-context:") and "late_answer" not in context
    assert context["host_carried"] == {"went_to": ROUTED_BY_HEAD}
    assert LATE_ANSWER_ROUTE_FACT not in str(context)  # the room's other root hears my human's words only
    assert len(heads) == 1
    metadata = heads[0][1]["task_metadata"]
    _assert_host_snapshot(metadata["late_answer"], "task-1", "q1")
    from ouroboros.owner_quiz import late_answer_model_text
    assert LATE_ANSWER_ROUTE_FACT in late_answer_model_text(tmp_path, metadata["late_answer"], "prod parity")


def _late_answer_head(head_id, asker, chat_id, *, project_id="", started=1000.0, accepting=True):
    """A live direct head that a late answer to ``asker`` started, as agent.py leaves it mid-turn."""
    import threading
    from types import SimpleNamespace

    from supervisor.active_activity import get_direct_activity_registry

    head = SimpleNamespace(
        _busy=True, _accepting_owner_messages=accepting, _current_task_id=head_id, _current_chat_id=chat_id,
        _current_task_metadata={**({"project_id": project_id} if project_id else {}),
                                "late_answer": {"task_id": asker, "quiz_id": "q0"}},
        _current_task_text="1. sqlite", _task_started_ts=started, _last_activity_ts=started,
        _owner_message_admission_lock=threading.Lock())
    get_direct_activity_registry().register(head_id, chat_id=chat_id, actor=head)
    return head


def _late_answered(tmp_path, monkeypatch, chat_id):
    """task-1 asked q1 in ``chat_id`` and finished; the owner's late answer waits at bridge intake."""
    import supervisor.message_bus as mb

    record_asked(tmp_path, "task-1", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=chat_id)
    reconcile_terminal(tmp_path, "task-1")
    bridge, _frames = _late_bridge(tmp_path, monkeypatch)
    monkeypatch.setattr(mb, "load_state", lambda: {"session_id": "s-1"})
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1", "option_index": 1})
    assert resp.status_code == 200 and resp.json()["forwarded"] is True
    return bridge


def _intake(tmp_path, monkeypatch, bridge, *, running=None):
    """One pass of the real bridge intake; returns the fresh heads it started."""
    import threading
    from types import SimpleNamespace

    import server
    from tests.test_v6730_origin_invariant import _ImmediateThread

    started = []
    ctx = SimpleNamespace(
        DRIVE_ROOT=tmp_path, PENDING=[], RUNNING=dict(running or {}),
        load_state=lambda: {"owner_id": 1, "owner_chat_id": 1, "session_id": "s-1"},
        update_state=lambda fn: fn({"owner_id": 1, "owner_chat_id": 1}),
        consciousness=SimpleNamespace(inject_observation=lambda _t: None, pause=lambda: None, resume=lambda: None),
        get_chat_agent=lambda: SimpleNamespace(_busy=False),
        handle_chat_direct=lambda *a, **k: started.append((a, k)),
        send_with_budget=lambda *a, **k: None,
    )
    monkeypatch.setattr(bridge, "send_routing_ack", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(threading, "Thread", _ImmediateThread)
    server._process_bridge_updates(bridge, 0, ctx)
    return started


@pytest.mark.parametrize(("head_asker", "room"), [("task-1", "project"), ("task-other", "main")])
def test_a_late_answer_reaches_the_head_its_askers_earlier_answer_started(tmp_path, monkeypatch, room, head_asker):
    """One asker's answers are one thread: through the real bridge intake, a late answer reads the
    live head that an earlier late answer to the SAME asker started, beside an unrelated reader, in
    a Project or in Main; a head holding another asker's answer is unrelated, and a fresh head starts."""
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import ROUTED_BY_HEAD
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "racer") if room == "project" else {}
    chat_id = int(project["chat_id"]) if project else 1
    bridge = _late_answered(tmp_path, monkeypatch, chat_id)
    _late_answer_head("head-1", head_asker, chat_id, project_id=str(project.get("id") or ""))
    unrelated = {"id": "busy-root", "chat_id": chat_id, "root_task_id": "busy-root",
                 "delegation_role": "root", "drive_root": str(tmp_path)}
    if project:
        unrelated["project_id"] = project["id"]
    started = _intake(tmp_path, monkeypatch, bridge, running={"busy-root": {"task": unrelated}})

    # The unrelated reader is never addressed; in a Project it hears the room's words as context, naming the head.
    heard = drain_owner_entries(tmp_path, "busy-root", set())
    assert [(e["msg_id"].split(":")[1], e["host_carried"]["went_to"]) for e in heard] == (
        [("carry-context", "head-1" if head_asker == "task-1" else ROUTED_BY_HEAD)] if room == "project" else [])
    if head_asker == "task-1":
        assert started == []
        [entry] = drain_owner_entries(tmp_path, "head-1", set())
        assert (entry["late_answer"]["task_id"], entry["late_answer"]["quiz_id"]) == ("task-1", "q1")
    else:
        [(_args, kwargs)] = started
        _assert_host_snapshot(kwargs["task_metadata"]["late_answer"], "task-1", "q1")
        assert drain_owner_entries(tmp_path, "head-1", set()) == []


def test_two_heads_of_one_askers_answers_give_the_next_one_to_the_earliest(tmp_path, monkeypatch):
    """A start race left two heads of one asker's late answers: the next answer goes to the
    earliest of them instead of starting a third; the later head gets no answer, only the room's context."""
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "racer")
    chat_id = int(project["chat_id"])
    bridge = _late_answered(tmp_path, monkeypatch, chat_id)
    _late_answer_head("head-late", "task-1", chat_id, project_id=project["id"], started=1002.0)
    _late_answer_head("head-early", "task-1", chat_id, project_id=project["id"], started=1001.0)

    assert _intake(tmp_path, monkeypatch, bridge) == []
    assert [e["late_answer"]["quiz_id"] for e in drain_owner_entries(tmp_path, "head-early", set())] == ["q1"]
    assert [(e["msg_id"].split(":")[1], e["host_carried"]["went_to"], "late_answer" in e)
            for e in drain_owner_entries(tmp_path, "head-late", set())] == [("carry-context", "head-early", False)]


def test_a_late_answer_head_running_as_queued_work_still_holds_its_askers_thread(tmp_path, monkeypatch):
    """A head that continued in the background runs as a queue row; its typed late-answer
    provenance still makes it the reader of the next answer to the same asker."""
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "racer")
    chat_id = int(project["chat_id"])
    bridge = _late_answered(tmp_path, monkeypatch, chat_id)
    pooled = {"id": "pooled-head", "chat_id": chat_id, "root_task_id": "pooled-head", "delegation_role": "root",
              "drive_root": str(tmp_path), "metadata": {"late_answer": {"task_id": "task-1", "quiz_id": "q0"}}}

    assert _intake(tmp_path, monkeypatch, bridge, running={"pooled-head": {"task": pooled, "started_at": 1000.0}}) == []
    assert [e["late_answer"]["quiz_id"] for e in drain_owner_entries(tmp_path, "pooled-head", set())] == ["q1"]


@pytest.mark.parametrize("late", [False, True], ids=["live-quiz-mail", "late-owner-text"])
def test_quiz_reply_file_is_selectable_only_on_the_late_owner_text_route(tmp_path, monkeypatch, late):
    import asyncio
    from pathlib import Path

    from ouroboros.chat_uploads import store_upload
    from ouroboros.delegate_documents import DocumentSelectionError, retained_inputs, select_inputs
    from ouroboros.gateway.task_decision import answer_decision
    from ouroboros.owner_mailbox import KIND_OWNER_TEXT, KIND_QUIZ_ANSWER, drain_owner_entries

    asker, quiz = "task-1", "q1"
    record_asked(tmp_path, asker, quiz_id=quiz, question="Any evidence?", options=["Attached"], chat_id=1)
    if late:
        reconcile_terminal(tmp_path, asker)
    bridge, _ = _late_bridge(tmp_path, monkeypatch)
    _decision_app(tmp_path, monkeypatch, live_task=None if late else {"id": asker, "chat_id": 1})
    content = b"Evidence from the owner."
    _, upload = store_upload(content, "evidence.txt", data_dir=tmp_path)
    status, body = asyncio.run(answer_decision(tmp_path, {
        "request_id": "reply-file", "decision_id": f"quiz:{asker}:{quiz}",
    }, attachments=[upload]))
    assert status == 200 and body["state"] == STATE_ANSWERED
    reader = asker
    if late:
        reader = "late-head"
        _late_answer_head(reader, asker, 1)
        assert _intake(tmp_path, monkeypatch, bridge) == []
    [mail] = drain_owner_entries(tmp_path, reader, set())
    assert mail["kind"] == (KIND_OWNER_TEXT if late else KIND_QUIZ_ANSWER)
    [row] = mail["attachment_manifest"]
    inputs = retained_inputs(tmp_path, reader, {})
    if late:
        [selected] = select_inputs(inputs, [row["relpath"]])
        assert Path(selected["abs_path"]).read_bytes() == content
    else:
        with pytest.raises(DocumentSelectionError, match="no staged retained input"):
            select_inputs(inputs, [row["relpath"]])


def test_a_late_answer_head_that_stopped_reading_leaves_the_next_answer_to_a_fresh_head(tmp_path, monkeypatch):
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "racer")
    chat_id = int(project["chat_id"])
    bridge = _late_answered(tmp_path, monkeypatch, chat_id)
    _late_answer_head("head-1", "task-1", chat_id, project_id=project["id"], accepting=False)

    assert len(_intake(tmp_path, monkeypatch, bridge)) == 1
    assert drain_owner_entries(tmp_path, "head-1", set()) == []


def test_an_ordinary_main_message_never_joins_a_late_answer_head(tmp_path, monkeypatch):
    """Main keeps one head per owner message: only a late answer follows its asker's head."""
    import supervisor.message_bus as mb
    from ouroboros.owner_mailbox import drain_owner_entries

    bridge, _frames = _late_bridge(tmp_path, monkeypatch)
    monkeypatch.setattr(mb, "load_state", lambda: {"session_id": "s-1"})
    _late_answer_head("head-1", "task-1", 1)
    mb.accept_local_message(bridge, tmp_path, "what else is open?", chat_id=1, user_id=1,
                            source="web", client_message_id="m-1")

    assert len(_intake(tmp_path, monkeypatch, bridge)) == 1
    assert drain_owner_entries(tmp_path, "head-1", set()) == []


def test_a_late_web_answer_passes_the_supervisor_consumer_seam(tmp_path, monkeypatch):
    """The queued late answer is dequeued like any owner message: the supervisor's
    one ingress writer (``record_inbound_message``) validates a web item against
    the row the named ingress accepted, so that row must ride the queue item as
    its in-process witness. The queue's EMPTY default is not a witness — treated
    as one it raised, and a raise there is a supervisor loop crash that drops the
    answer instead of delivering it."""
    from supervisor.message_bus import record_inbound_message

    record_asked(tmp_path, "task-1", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=1)
    reconcile_terminal(tmp_path, "task-1")
    bridge, _frames = _late_bridge(tmp_path, monkeypatch)
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1", "option_index": 1})
    assert resp.status_code == 200 and resp.json()["forwarded"] is True, resp.text
    source_id = "quiz_late_answer:task-1:q1"
    [accepted] = _accepted_rows(tmp_path, source_id)
    [update] = bridge.get_updates(offset=0, timeout=0)
    msg = update["message"]
    assert msg["source"] == "web" and msg["client_message_id"] == source_id
    ref = record_inbound_message(  # the supervisor's call, verbatim arguments
        bridge, msg, chat_id=1, user_id=1, client_message_id=source_id, text=msg["text"], ts="dequeued-later",
    )
    assert ref == msg["accepted_source_ref"] and ref["ts"] == accepted["ts"]
    assert len(_accepted_rows(tmp_path, source_id)) == 1  # validated, never re-minted
    witness = msg.get("accepted_source_row") or {}
    assert witness.get("client_message_id") == source_id and witness.get("ts") == accepted["ts"]


def test_supervisor_tick_delivers_a_late_web_answer_as_an_owner_turn(tmp_path, monkeypatch):
    """The real supervisor intake (``server._process_bridge_updates``) drains the
    late answer without raising and starts the ordinary owner turn with the
    accepted row's identity threaded in — the delivery the 2xx's ``forwarded``
    promised. A raise here counted as a supervisor loop crash and the failing
    update was never handed back."""
    import threading
    from types import SimpleNamespace

    import server
    from tests.test_v6730_origin_invariant import _ImmediateThread

    record_asked(tmp_path, "task-1", quiz_id="q1", question="Which db?",
                 options=["sqlite", "postgres"], assumption="sqlite meanwhile", chat_id=1)
    reconcile_terminal(tmp_path, "task-1")
    bridge, _frames = _late_bridge(tmp_path, monkeypatch)
    app = _decision_app(tmp_path, monkeypatch, live_task=None)
    resp = _post(app, {"request_id": "r1", "decision_id": "quiz:task-1:q1", "option_index": 1})
    assert resp.status_code == 200 and resp.json()["forwarded"] is True, resp.text
    source_id = "quiz_late_answer:task-1:q1"
    [accepted] = _accepted_rows(tmp_path, source_id)

    captured = {}

    def _direct(chat_id, text, image_data=None, *, task_constraint=None, task_metadata=None):
        captured.update(chat_id=chat_id, text=text, metadata=task_metadata)

    live_state = {"owner_id": 1, "owner_chat_id": 1}
    ctx = SimpleNamespace(
        DRIVE_ROOT=tmp_path, PENDING=[], RUNNING={},
        load_state=lambda: dict(live_state), update_state=lambda fn: fn(live_state),
        consciousness=SimpleNamespace(inject_observation=lambda _t: None, pause=lambda: None, resume=lambda: None),
        get_chat_agent=lambda: SimpleNamespace(_busy=False),
        handle_chat_direct=_direct, send_with_budget=lambda *_a, **_k: None,
    )
    monkeypatch.setattr(threading, "Thread", _ImmediateThread)
    assert server._process_bridge_updates(bridge, 0, ctx) == 2
    # The turn starts with the owner's own words (the pressed option); the host
    # frame is rebuilt for the model from the late_answer provenance below.
    assert captured["chat_id"] == 1 and captured["text"] == "2. postgres"
    ref = captured["metadata"]["origin_message_ref"]
    assert ref["client_message_id"] == source_id and ref["ts"] == accepted["ts"]
    _assert_host_snapshot(captured["metadata"]["late_answer"], "task-1", "q1")
    assert len(_accepted_rows(tmp_path, source_id)) == 1
    assert bridge.get_updates(offset=0, timeout=0) == []  # consumed, nothing handed back
