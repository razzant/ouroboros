"""The waiting turn reads verified Replies under the question's original address, not display-room chatter."""

import json
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from ouroboros.answer_facts import AFTER_ANSWER, WAITING_ANSWER_SEQ, waiting_answer_context
from ouroboros.chat_chain import format_address, row_address
from ouroboros.dialogue_store import accepted_row, inbound_since
from ouroboros.gateway import host_service
from ouroboros.owner_quiz import reconcile_terminal, record_answered, record_asked, record_publication
from ouroboros.owner_relay import owner_row_source
from ouroboros.projects_registry import bind_task_to_project, create_project
from supervisor import message_bus
from supervisor.update_quiz_turn import post_answer_context
from tests._dialogue import confirm_first_use


def _address(row):
    return format_address(row_address(row))


@pytest.fixture
def ingress(tmp_path, monkeypatch):
    confirm_first_use(tmp_path)
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "interval-test"})
    monkeypatch.setattr("ouroboros.chat_references.bundled_bridge", lambda _root: False)
    return message_bus.LocalChatBridge()


def _web(root, bridge, room, name, text, reply=""):
    bridge.handle_web_message(text, chat_id=room, client_message_id=name,
                              task_metadata={"reply_to": reply} if reply else {})
    return accepted_row(root, room, name).row


def _waiting(root, bridge, publication):
    asker = "asker"
    request = _web(root, bridge, publication, "request", "Draft a report.")
    questions = []
    for quiz in ("chosen", "unrelated"):
        record_asked(root, asker, quiz_id=quiz, question="Share the report?", options=["Yes"], chat_id=publication)
        record_publication(root, asker, quiz, publication)
        questions.append(_address(message_bus.log_chat("out", publication, 1, "Share the report?", task_id=asker,
            record_type="quiz", client_message_id=f"quiz_publication:{asker}:{quiz}", quiz={"quiz_id": quiz},
            require_write=True)))
    reconcile_terminal(root, asker)
    accepted = record_answered(root, asker, quiz_id="chosen", option_index=0, request_id="press", allow_expired=True)
    assert accepted["ok"]
    late = {"task_id": asker, "quiz_id": "chosen", "answer_snapshot": {"task_id": asker, "quiz": accepted["block"]}}
    opening_id = f"quiz_late_answer:{asker}:chosen"
    row, _ = message_bus.accept_local_message(bridge, root, "1. Yes", chat_id=publication, user_id=1,
        source="web", client_message_id=opening_id, task_metadata={"late_answer": late})
    origin, _ = owner_row_source(row)
    task = {"id": "waiting", "chat_id": publication, "origin_message_ref": origin,
            "metadata": {"late_answer": late, WAITING_ANSWER_SEQ: accepted_row(root, publication, opening_id).seq}}
    return task, questions, request


@pytest.mark.parametrize("moved", [None, "asker", "waiting"], ids=["project-mirror", "moved-asker", "moved-waiting-task"])
def test_cross_room_reply_to_displayed_question_keeps_only_its_chain(tmp_path, ingress, moved):
    root = tmp_path
    project = create_project(root, "reports")
    other = create_project(root, "other")["chat_id"]
    publication, display = (1, project["chat_id"]) if moved else (project["chat_id"], 1)
    task, (question, wrong_question), request = _waiting(root, ingress, publication)
    if moved:
        moved_opening = request if moved == "asker" else accepted_row(
            root, publication, task["origin_message_ref"]["client_message_id"],
        ).row
        ref, text = owner_row_source(moved_opening)
        bind_task_to_project(root, moved, project["id"], origin={"ref": ref, "text": text})

    def web(room, name, text, reply=""):
        return _web(root, ingress, room, name, text, reply)

    local = web(publication, "local", "A same-room correction.")
    web(display, "ambient", "Other room's unrelated discussion.")
    web(display, "ambient-chain", "Reply to ambient text only.", _address(local))
    wrong = web(display, "wrong-question", "Only for the other card.", wrong_question)
    web(publication, "wrong-chain", "Only for the same other card.", _address(wrong))
    web(other, "third-room", "Not an appearance of this card.", question)
    # The display card's ordinary Reply submits the publication row's address, not a synthesized mirror address.
    reply = web(display, "withdrawal", "Keep the report private.", question)
    assert reply["reply_to"]["address"] == question and reply["reply_to"]["chat_id"] == publication
    more = web(publication, "cross-back", "Use the redacted draft only.", _address(reply))
    web(display, "cross-again", "Do not share it today.", _address(more))
    notice = message_bus.log_chat("system", publication, 1, "Task saved", task_id=task["id"],
        record_type="restart_notice", client_message_id=f"update-quiz-queued:{task['id']}",
        message_meta={"role": "system", "system_type": "restart_notice", "about_work_task_id": task["id"]},
        require_write=True)
    unrelated_notice = message_bus.log_chat("system", publication, 1, "Uncertain status", task_id=task["id"],
        record_type="task_start_unconfirmed", message_meta={"role": "system", "system_type": "task_start_unconfirmed"},
        require_write=True)
    web(display, "uncertain-notice", "Not the saved notice.", _address(unrelated_notice))
    web(display, "named-notice", "Keep the queue entry but wait.", _address(notice))

    rows = post_answer_context(root, task)
    assert [(row["chat_id"], row["text"]) for row in rows] == [
        (publication, "A same-room correction."), (display, "Keep the report private."),
        (publication, "Use the redacted draft only."), (display, "Do not share it today."),
        (display, "Keep the queue entry but wait."),
    ]
    task["metadata"].update(origin_message_ref=task["origin_message_ref"])
    task["metadata"]["late_answer"][AFTER_ANSWER] = rows
    assert [row["content"] for row in waiting_answer_context(task["metadata"])] == [row["text"] for row in rows]


def test_named_owner_inject_in_publication_room_needs_no_command_binding(tmp_path, ingress, monkeypatch):
    room = create_project(tmp_path, "reports")["chat_id"]
    task, (question, _), _ = _waiting(tmp_path, ingress, room)

    async def authenticate(_ctx, token, permission, *, urgent=False):
        assert (token, permission) == ("test-token", "inject_chat")
        return "reviewed-connector", {}  # exercise the real route after its owner grant check

    monkeypatch.setattr(host_service, "_authenticated", authenticate)
    client = TestClient(host_service.create_host_service_app(tmp_path, bridge_getter=lambda: ingress))

    def inject(chat, text, name=None, **extra):
        result = client.post("/chat/inject", headers={"X-Skill-Token": "test-token"}, json={
            "chat_id": chat, "user_id": 28, "text": text, **({"client_message_id": name} if name else {}), **extra,
        })
        return result.status_code

    assert inject(room, "Do not publish the report.", "owner-correction") == 202
    assert inject(1, "Main ambient input.", "unaddressed-main") == 202
    assert inject(1, "I meant a private draft.", "addressed-main", reply_to=question) == 202
    assert inject(room, "Uncorrelated injection.") == 202
    assert inject(room, "A host control, not words.", "host-control", ui_control={"name": "control"}) == 400
    message_bus.accept_local_message(ingress, tmp_path, "Transcript, not an owner inject.", chat_id=room,
        user_id=1, source="live_call", client_message_id="asr")
    row = accepted_row(tmp_path, room, "owner-correction").row
    assert row["source"] == "skill:reviewed-connector" and row["ingress_process"]
    assert [row["text"] for row in post_answer_context(tmp_path, task)] == [
        "Do not publish the report.", "I meant a private draft.",
    ]


@pytest.mark.parametrize("forwarded", [True, False], ids=["forwarded", "typed"])
def test_a_forward_limits_nothing_while_the_answer_waits_and_a_reply_through_it_keeps_its_link(tmp_path, ingress, forwarded):
    """(#6637) Another writer's "send nothing" is no limit of the owner's, in the answer's own room or as a Reply to its
    question elsewhere. The owner's own Reply to that forward still reaches the answer: only the chain links it from there."""
    room = create_project(tmp_path, "reports")["chat_id"]
    task, (question, _), _ = _waiting(tmp_path, ingress, room)
    message = {"message": {"forward_origin": {"type": "hidden_user", "sender_user_name": "Quiet Writer"}}} if forwarded else {}

    def said(chat, name, text, reply="", **transport):
        return message_bus.accept_local_message(ingress, tmp_path, text, chat_id=chat, user_id=28, client_message_id=name,
            source="skill:reviewed-connector", transport={"kind": "messenger", **transport},
            task_metadata={"reply_to": reply} if reply else {})[0]

    said(room, "ambient", "Send nothing at all.", **message)
    linked = said(1, "linked", "Never publish it.", question, **message)
    said(1, "own", "This one applies here too.", _address(linked))
    assert [row["text"] for row in post_answer_context(tmp_path, task)] == [
        *([] if forwarded else ["Send nothing at all.", "Never publish it."]), "This one applies here too."]


def test_moved_waiting_work_card_anchors_only_its_exact_reply_chain(tmp_path, ingress):
    from ouroboros.task_results import write_task_result

    display = create_project(tmp_path, "reports")
    room = display["chat_id"]
    other = create_project(tmp_path, "other")["chat_id"]
    task, _, _ = _waiting(tmp_path, ingress, 1)
    origin = task["origin_message_ref"]
    bind_task_to_project(tmp_path, task["id"], display["id"], origin={"ref": origin, "text": "1. Yes"})
    write_task_result(tmp_path, task["id"], "scheduled", chat_id=room)
    write_task_result(tmp_path, "neighbor", "scheduled", chat_id=room)

    _web(tmp_path, ingress, room, "ambient", "Unaddressed in the moved Project.")
    wrong = _web(tmp_path, ingress, room, "neighbor", "For neighboring work.", "task:neighbor")
    assert wrong["reply_to"]["kind"] == "work_card"
    _web(tmp_path, ingress, other, "foreign", "Not from the moved Project.", "task:waiting")
    correction = _web(tmp_path, ingress, room, "correction", "Keep the report private.", "task:waiting")
    assert correction["reply_to"]["kind"] == "work_card" and "row_sha256" not in correction["reply_to"]
    _web(tmp_path, ingress, 1, "linked", "Use the redacted draft only.", _address(correction))

    rows = post_answer_context(tmp_path, task)
    assert [(row["chat_id"], row["text"]) for row in rows] == [
        (room, "Keep the report private."), (1, "Use the redacted draft only."),
    ]
    assert rows[0]["reply_to"]["address"] == "task:waiting"
    task["metadata"]["origin_message_ref"] = origin
    task["metadata"]["late_answer"][AFTER_ANSWER] = rows
    assert [row["content"] for row in waiting_answer_context(task["metadata"])] == [row["text"] for row in rows]


def test_unnamed_host_inject_counts_only_after_canonical_dequeue(tmp_path, ingress, monkeypatch):
    import server

    room = create_project(tmp_path, "reports")["chat_id"]
    unrelated = create_project(tmp_path, "unrelated")["chat_id"]
    task, (question, wrong_question), _ = _waiting(tmp_path, ingress, room)

    async def authenticate(_ctx, token, permission, *, urgent=False):
        assert (token, permission) == ("test-token", "inject_chat")
        return "reviewed-connector", {}

    monkeypatch.setattr(host_service, "_authenticated", authenticate)
    monkeypatch.setattr(server.display_projections, "record_owner_activity", lambda *_args, **_kwargs: None)
    routed = []
    monkeypatch.setattr(server, "_route_owner_message", lambda _bridge, _ctx, incoming: routed.append(incoming))

    with TestClient(host_service.create_host_service_app(tmp_path, bridge_getter=lambda: ingress)) as client:
        def inject(chat, text, **extra):
            response = client.post("/chat/inject", headers={"X-Skill-Token": "test-token"}, json={
                "chat_id": chat, "user_id": 28, "text": text, **extra,
            })
            assert response.status_code == 202 and response.json() == {"ok": True, "status": "queued"}

        inject(room, "Hold the report.")
        inject(1, "Keep the draft private.", reply_to=question)
        inject(1, "Unrelated Main conversation.")
        inject(room, "For a different question.", reply_to=wrong_question)
        inject(unrelated, "Reply from some other room.", reply_to=question)
        inject(room, "Run selected action", ui_control={"name": "button"})

    # A lookalike on the raw bus with the same source label and caller metadata is not the host's grant proof.
    ingress.enqueue_local_message("Raw queue text.", chat_id=room, user_id=28, source="skill:reviewed-connector",
                                  task_metadata={"_authenticated_inject": True, "dequeued_inject": True})
    assert post_answer_context(tmp_path, task) == []
    ctx = SimpleNamespace(load_state=lambda: {"owner_id": 1, "owner_chat_id": 1})
    server._process_bridge_updates(ingress, 0, ctx, timeout=0)
    records = {item.row["text"]: item for item in inbound_since(tmp_path, {room, 1, unrelated},
                                                              task["metadata"][WAITING_ANSWER_SEQ])}
    for text in ("Hold the report.", "Keep the draft private."):
        row = records[text]
        assert row.row["client_message_id"].startswith("host-")
        assert row.row["dequeued_inject"] is True and "ingress_process" not in row.row
        assert row.dispatch == "none"
    assert "dequeued_inject" not in records["Raw queue text."].row
    assert "Run selected action" not in records
    assert [row["text"] for row in post_answer_context(tmp_path, task)] == ["Hold the report.", "Keep the draft private."]
    assert {"Hold the report.", "Keep the draft private.", "Raw queue text."} <= {row["text"] for row in routed}


def test_unnamed_inject_replay_rejoins_its_row_but_next_bridge_has_a_new_identity(tmp_path, ingress, monkeypatch):
    import server

    room = create_project(tmp_path, "reports")["chat_id"]
    text = "Keep the report private."

    async def authenticate(_ctx, token, permission, *, urgent=False):
        assert (token, permission) == ("test-token", "inject_chat")
        return "reviewed-connector", {}

    monkeypatch.setattr(host_service, "_authenticated", authenticate)
    monkeypatch.setattr(server.display_projections, "record_owner_activity", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(server, "_route_owner_message", lambda *_args: None)
    ctx = SimpleNamespace(load_state=lambda: {"owner_id": 1, "owner_chat_id": 1})

    def drain_and_replay(bridge):
        with TestClient(host_service.create_host_service_app(tmp_path, bridge_getter=lambda: bridge)) as client:
            response = client.post("/chat/inject", headers={"X-Skill-Token": "test-token"},
                                   json={"chat_id": room, "user_id": 28, "text": text})
            assert response.status_code == 202
        [update] = bridge.get_updates(offset=0, timeout=0)
        assert update["update_id"] == 1  # the counter restarts, the stored identity must not
        for _ in range(2):
            assert bridge.requeue_updates([update]) == 1
            server._process_bridge_updates(bridge, 0, ctx, timeout=0)

    drain_and_replay(ingress)
    task, _, _ = _waiting(tmp_path, ingress, room)
    assert post_answer_context(tmp_path, task) == []
    drain_and_replay(message_bus.LocalChatBridge())
    first, second = [item for item in inbound_since(tmp_path, {room}, 0) if item.row["text"] == text]
    assert first.row["client_message_id"] != second.row["client_message_id"]
    assert first.seq < task["metadata"][WAITING_ANSWER_SEQ] < second.seq
    [limit] = post_answer_context(tmp_path, task)
    assert limit["row_sha256"] == row_address(second.row)["row_sha256"]


def _external_binding(root, publication, unknown=None, *, primary=False):
    from supervisor import state_initialization
    from supervisor.state import mark_unconfirmed

    path = root / "state" / "state.json"
    identity = state_initialization.mark_pending(root, origin="first_boot")
    state = dict(initialization_id=identity, owner_id=1, owner_chat_id=1,
                 owner_external_id=36, owner_external_chat_id=publication)
    if primary:
        state.update(owner_id=36, owner_chat_id=publication, owner_external_id=None, owner_external_chat_id=None)
    if unknown:
        mark_unconfirmed(state, unknown)
    path.write_text(json.dumps(state), encoding="utf-8")
    assert state_initialization.complete(root, identity, adopted=False)


@pytest.mark.parametrize("known", [True, False], ids=["bound-main", "unconfirmed-binding"])
def test_non_telegram_main_publication_can_receive_unquoted_web_withdrawal(tmp_path, ingress, known):
    publication = 83
    _external_binding(tmp_path, publication, None if known else "owner_external_chat_id")
    project = create_project(tmp_path, "unrelated")["chat_id"]
    task, (question, wrong_question), _ = _waiting(tmp_path, ingress, publication)
    _web(tmp_path, ingress, 1, "withdrawal", "Withdraw the publication.")
    _web(tmp_path, ingress, 1, "wrong", "For the wrong question.", wrong_question)
    _web(tmp_path, ingress, project, "other-project", "For a different project.", question)
    message_bus.accept_local_message(ingress, tmp_path, "Wrong Telegram chat identity.", chat_id=publication,
        user_id=publication, source="skill:telegram", client_message_id="tg:fake")
    rows = post_answer_context(tmp_path, task)
    assert [(row["chat_id"], row["text"]) for row in rows] == ([(1, "Withdraw the publication.")] if known else [])


@pytest.mark.parametrize("mode", ["linked-main", "unknown-chat", "unknown-sender", "project", "primary-main",
                                  "primary-unconfirmed", "primary-external-unknown", "primary-project-room"])
def test_web_main_accepts_only_linked_reply_of_bound_external_owner(tmp_path, ingress, monkeypatch, mode):
    external = create_project(tmp_path, "collision")["chat_id"] if mode == "primary-project-room" else 83
    _external_binding(tmp_path, external, {
        "unknown-chat": "owner_external_chat_id", "unknown-sender": "owner_external_id",
        "primary-unconfirmed": "owner_id", "primary-external-unknown": "owner_external_chat_id",
    }.get(mode), primary=mode.startswith("primary-"))
    publication = create_project(tmp_path, "reports")["chat_id"] if mode == "project" else 1
    task, (question, other_question), _ = _waiting(tmp_path, ingress, publication)

    async def authenticate(_ctx, token, permission, *, urgent=False):
        assert (token, permission) == ("test-token", "inject_chat")
        return "reviewed-connector", {}

    monkeypatch.setattr(host_service, "_authenticated", authenticate)
    with TestClient(host_service.create_host_service_app(tmp_path, bridge_getter=lambda: ingress)) as client:
        def inject(room, user, name, text, reply=""):
            response = client.post("/chat/inject", headers={"X-Skill-Token": "test-token"}, json={
                "chat_id": room, "user_id": user, "client_message_id": name, "text": text,
                **({"reply_to": reply} if reply else {}),
            })
            assert response.status_code == 202
            return accepted_row(tmp_path, room, name).row

        inject(82, 36, "other-room", "Different room.", question)
        inject(external, 37, "other-user", "Different sender.", question)
        inject(external, 36, "ambient", "No reply at all.")
        inject(external, 36, "other-question", "Not this question.", other_question)
        correction = inject(external, 36, "correct-reply", "Keep it private.", question)
    assert correction["reply_to"]["address"] == question
    _web(tmp_path, ingress, publication, "linked", "Use redactions.", _address(correction))

    assert [(row["chat_id"], row["text"]) for row in post_answer_context(tmp_path, task)] == (
        [(external, "Keep it private."), (1, "Use redactions.")] if mode in {"linked-main", "primary-main"} else [])
