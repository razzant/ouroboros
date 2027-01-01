"""A Project room is read at the message that ARRIVED last, not the newest ``ts``.

The history window is ordered and tailed by event time, while the unread
revision advances when a standalone message arrives. A terminal answer the
outbox delivers late keeps its original ``ts``: the event-time tail can leave
it out of the recent window entirely, or sort it above messages that arrived
before it. A recent Project read therefore names the physically newest
standalone message it read (``window.latest_message``) without moving or adding
a row, and names nothing it cannot vouch for (DESIGN "Unread").

Deliveries run the real ``events_chat_delivery`` seam into a real registered
Project, so every counted row is one the sidebar revision counted; reads run the
real history endpoint.
"""

from __future__ import annotations

import asyncio
import json
from collections import deque
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_import, dialogue_store as ds
from ouroboros.gateway import history, history_paging
from ouroboros.projects_registry import create_project, get_project
from ouroboros.store import StoreError
from ouroboros.utils import append_jsonl
from supervisor import events_chat_delivery as delivery
from supervisor import message_bus
from tests._store_shared import result_exists

CHILD = {"id": "kid-1", "delegation_role": "subagent", "parent_task_id": "root-1",
         "root_task_id": "root-1", "subagent_role": "researcher"}


def ts(minute: int) -> str:
    return f"2026-09-28T12:{minute:02d}:00.000000+00:00"


@pytest.fixture
def room(tmp_path, monkeypatch):
    from supervisor import queue, state

    for module, names in ((state, ("DRIVE_ROOT", "STATE_PATH", "STATE_LAST_GOOD_PATH", "STATE_LOCK_PATH")),
                          (queue, ("DRIVE_ROOT", "QUEUE_SNAPSHOT_PATH"))):
        for name in names:
            monkeypatch.setattr(module, name, getattr(module, name))
    state.init(tmp_path)
    queue.init(tmp_path)
    monkeypatch.setattr(history, "_active_lifecycle_row", lambda _filter, _data_dir: None)
    project = create_project(tmp_path, "racer")
    chat_id = int(project["chat_id"])
    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = lambda _frame: None
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7, "session_id": "s"})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    host = SimpleNamespace(
        DRIVE_ROOT=tmp_path, append_jsonl=append_jsonl, bridge=bridge,
        send_with_budget=message_bus.send_with_budget,
        RUNNING={"root-1": {"task": {"id": "root-1"}}, "kid-1": {"task": dict(CHILD)}},
    )
    chat_log = tmp_path / "logs" / "chat.jsonl"

    def deliver(text: str, minute: int, task_id: str = "root-1", **fields) -> None:
        # A replayed outbox row carries its original ``ts`` exactly like this one.
        delivery._handle_send_message({"type": "send_message", "chat_id": chat_id, "task_id": task_id,
                                       "text": text, "ts": ts(minute), **fields}, host)

    def read(**params) -> dict:
        response = asyncio.run(history.make_chat_history_endpoint(tmp_path)(
            SimpleNamespace(query_params={"chat_id": str(chat_id), **params})))
        assert response.status_code == 200, response.body
        return json.loads(response.body)

    def row_id(text: str) -> str:
        """The stored identity of the one row carrying ``text``."""
        for stored in ds.newest(tmp_path, "chat", limit=1 << 40):
            if stored.row.get("text") == text:
                return stored.history_id
        raise AssertionError(f"no stored row {text!r}")

    def torn() -> None:
        """A line nobody can read, left in ``logs/chat.jsonl`` by a store-unaware body after the
        cutover: the next boot's cutover imports what follows it and records the line as a skipped
        interval at its chain place -- a gap the readers disclose, never a row."""
        chat_log.parent.mkdir(parents=True, exist_ok=True)
        with chat_log.open("ab") as stream:
            stream.write(b'{"direction": "out", "text": "torn\n')
        dialogue_import.cutover(tmp_path)

    return SimpleNamespace(
        chat_id=chat_id, deliver=deliver, read=read, row_id=row_id, torn=torn, host=host, root=tmp_path,
        revision=lambda: int(get_project(tmp_path, "racer")["visible_revision"]),
    )


def texts(payload: dict) -> list[str]:
    return [row["text"] for row in payload["messages"] if not row.get("is_progress") and row.get("text")]


def test_a_late_answer_below_the_window_is_named_not_moved(room):
    for minute in (10, 11, 12):
        room.deliver(f"reply {minute}", minute)
    room.deliver("late final", 1)
    assert room.revision() == 4, "the late answer is a new conversation message"

    recent = room.read(n_human="3")
    assert texts(recent) == ["reply 10", "reply 11", "reply 12"], "the event-time window is unchanged"
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("late final"), "out_of_order": True}
    older = room.read(cursor=recent["next_cursor"])
    assert "late final" in texts(older), "the first older page shows the named message"
    assert "latest_message" not in older["window"], "only a recent read names the newest arrival"


def test_ordinary_truncation_names_the_bottom_message(room):
    """Old rows leaving the window is no reason to withhold the newest message."""
    for minute in range(1, 6):
        room.deliver(f"reply {minute}", minute)
    recent = room.read(n_human="2")
    assert "quota" in recent["window"]["truncated_by"]
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("reply 5"), "out_of_order": False}


def test_a_late_answer_inside_the_window_sorts_above_messages_that_arrived_first(room):
    room.deliver("reply 5", 5)
    message_bus.log_chat("in", room.chat_id, 7, "owner asks", ts=ts(9))
    room.deliver("late final", 3)
    recent = room.read()
    assert texts(recent) == ["late final", "reply 5", "owner asks"], "placement stays chronological"
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("late final"), "out_of_order": True}


def test_card_content_and_progress_after_the_answer_are_never_the_newest_message(room):
    room.deliver("root answer", 5)
    before = room.revision()
    room.deliver("child final", 6, task_id="kid-1")
    room.deliver("custody", 7, role="system", system_type="custody_notice", progress_meta={
        "card_row": "timeline", "card_row_id": "final:root-1:x:custody_notice"})
    room.deliver("late review", 1, role="system", system_type="acceptance_late_settlement",
                 progress_meta={"card_row": "reviews", "card_row_id": "acceptance-late:k"})
    room.deliver("narration", 8, is_progress=True)
    assert room.revision() == before, "none of these is a conversation message"
    assert room.read()["window"]["latest_message"] == {
        "history_id": room.row_id("root answer"), "out_of_order": False}


def salvage_receipt(room, task: dict, minute: int) -> str:
    """Deliver the real host-salvage ``terminal_incident`` receipt; answer its text."""
    from supervisor.terminal_delivery import project_terminal_result_event

    event = project_terminal_result_event(
        room.root, task, task["id"], result_text=f"raw output of {task['id']}", terminal_origin="host_salvage",
        provider_notice=f"{task['id']} stopped by an outage.",
        base_event={"type": "send_message", "chat_id": room.chat_id, "task_id": task["id"],
                    "text": f"raw output of {task['id']}", "ts": ts(minute)})
    assert event["system_type"] == "terminal_incident"
    delivery._handle_send_message(event, room.host)
    return event["text"]


def test_a_root_terminal_incident_is_a_standalone_message_and_the_newest_arrival(room):
    room.deliver("root answer", 5)
    before = room.revision()
    receipt = salvage_receipt(room, {"id": "root-1"}, 6)
    assert room.revision() == before + 1
    recent = room.read()
    (row,) = [row for row in recent["messages"] if row.get("system_type") == "terminal_incident"]
    assert row["role"] == "system" and not row.get("card_row"), "shown alone in the feed"
    assert recent["window"]["latest_message"] == {"history_id": room.row_id(receipt), "out_of_order": False}


def test_a_childs_terminal_incident_and_a_progress_incident_are_never_the_newest_message(room):
    room.deliver("root answer", 5)
    before = room.revision()
    salvage_receipt(room, CHILD, 6)
    room.deliver("worker lost", 7, is_progress=True, progress_meta={
        "task_incident": "worker_lost", "toast_once": "root-1:worker_lost"})
    assert room.revision() == before, "both change a card, not the conversation"
    assert room.read()["window"]["latest_message"] == {
        "history_id": room.row_id("root answer"), "out_of_order": False}


def test_an_unreadable_row_after_the_newest_readable_one_leaves_its_arrival_unknown(room):
    room.deliver("reply 1", 1)
    room.torn()
    recent = room.read()
    assert "chat_malformed_jsonl" in recent["window"]["truncated_by"]
    assert recent["window"]["latest_message"] is None
    room.deliver("reply 2", 2)
    assert room.read()["window"]["latest_message"] == {"history_id": room.row_id("reply 2"), "out_of_order": False}, \
        "an unreadable row before the newest message does not hide it"


def test_a_projection_that_fails_part_way_leaves_the_arrival_unknown_and_discloses_the_gap(room, monkeypatch):
    """The row at fault alone is missing, never the ones after it; it may be the newest arrival, and the page says so."""
    for n in (1, 2, 3):
        room.deliver(f"reply {n}", n)
    copy = history._copy_task_summary_metadata

    def fault(rec, entry):
        if entry.get("text") == "reply 2":
            raise RuntimeError("injected projection fault")
        return copy(rec, entry)

    monkeypatch.setattr(history, "_copy_task_summary_metadata", fault)
    partial = room.read()
    assert texts(partial) == ["reply 1", "reply 3"], "the row after the fault is in the response"
    assert "chat_projection_failed" in partial["window"]["truncated_by"]
    assert partial["coverage"]["spans"]["chat"]["gaps"] == ["projection_failed"], "the span is not clean"
    assert partial["window"]["latest_message"] is None, "the missing row may be the message that arrived last"
    monkeypatch.setattr(history, "_copy_task_summary_metadata", copy)
    healed = room.read()
    assert "chat_projection_failed" not in healed["window"]["truncated_by"]
    assert healed["window"]["latest_message"] == {"history_id": room.row_id("reply 3"), "out_of_order": False}


def test_a_move_missing_from_the_display_map_invalidates_arrival_and_filtered_reads(room, monkeypatch):
    from ouroboros import chat_chain, store_bindings
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.store import StoreBusy

    room.deliver("old answer", 1)
    ds.append(room.root, "chat", {"chat_id": 1, "ts": ts(2), "direction": "out",
                                  "task_id": "moved", "text": "latest answer"})
    before = store_bindings.projection(room.root)
    with monkeypatch.context() as writer:  # an independent worker moved the task
        writer.setattr(store_bindings, "_HELD", {})
        bind_task_to_project(room.root, "moved", "racer", origin={"absent": "system"})
    assert store_bindings.last_known(room.root) is before and "moved" not in before

    def busy(*_args):
        raise StoreBusy("busy", reason="contention")

    with monkeypatch.context() as fault:
        fault.setattr(store_bindings, "_current", busy)
        gaps = set()
        rows = chat_chain.room_rows(room.root, 1, only_tasks=["moved"], gaps=gaps)
        assert next(rows).row["text"] == "latest answer"
        assert "rooms_unreadable_bindings" in gaps, "a caller may stop at the first hit"
        partial = room.read()
        assert "chat_projection_failed" in partial["window"]["truncated_by"] and "after_cursor" not in partial
        assert partial["window"]["latest_message"] is None
        assert not {"latest_absent", "latest_before"} & partial["window"].keys()
    assert not list(chat_chain.room_rows(room.root, 1, only_tasks=["moved"]))
    assert room.read()["window"]["latest_message"]["history_id"] == room.row_id("latest answer")


def test_a_stale_map_cannot_continue_a_search_for_the_latest_arrival(room, narrow_recent, monkeypatch):
    from ouroboros import store_bindings
    from ouroboros.store import StoreBusy

    child_words(room, 8)
    monkeypatch.setattr(history_paging, "_READ_CEILING_ROWS", 1)
    complete = room.read(n_human="2")
    assert complete["window"]["latest_before"] > 0
    tail = follow(room, complete["next_cursor"])[-1]
    assert tail["window"]["latest_absent"]

    def busy(*_args):
        raise StoreBusy("busy", reason="contention")

    monkeypatch.setattr(store_bindings, "_current", busy)
    for page in (room.read(n_human="2"), room.read(cursor=tail["page_cursor"])):
        assert page["window"]["latest_message"] is None
        assert not {"latest_absent", "latest_before"} & page["window"].keys()
        assert "chat_projection_failed" in page["window"]["truncated_by"]
        assert not page.get("after_cursor") and not page.get("next_cursor")


def test_an_unfinished_appearance_pass_interrupts_a_quiet_search_at_its_actual_range(room, narrow_recent, monkeypatch):
    child_words(room, 8)
    monkeypatch.setattr(history_paging, "_READ_CEILING_ROWS", 1)
    recent = room.read(n_human="2")
    tail = follow(room, recent["next_cursor"])[-1]
    assert tail["window"]["latest_absent"]
    # The oldest range is still waiting for the older writer's cross-room Reply keys.
    upper = tail["coverage"]["spans"]["chat"]["to"]
    with ds.transaction(room.root, write=True) as conn:
        ds._set_meta(conn, ds.APPEARANCES_CONTACT_REPLIES, {"next": 0, "upper": upper})
    retry = room.read(cursor=tail["page_cursor"])["window"]
    assert "chat_appearances_deriving" in retry["truncated_by"]
    assert retry["latest_message"] is None and "latest_absent" not in retry
    # A fresh, independently proved arrival above that gap can still be named.
    room.deliver("newer", 55)
    assert room.read(n_human="1")["window"]["latest_message"]["history_id"] == room.row_id("newer")


def test_a_progress_row_that_fails_hides_no_other_and_a_busy_store_is_asked_again(room, monkeypatch):
    from ouroboros.store import StoreBusy

    for n in (1, 2, 3):
        room.deliver(f"step {n}", n, is_progress=True)
    view, fault = history.notice_view, {"is": RuntimeError("injected projection fault")}

    def failing(entry, *args, **kwargs):
        if "step 2" in (entry.get("text"), entry.get("content")):
            raise fault["is"]
        return view(entry, *args, **kwargs)

    monkeypatch.setattr(history, "notice_view", failing)
    partial = room.read()
    assert [row["text"] for row in partial["messages"] if row.get("is_progress")] == ["step 1", "step 3"]
    assert "progress_projection_failed" in partial["window"]["truncated_by"]
    fault["is"] = StoreBusy("another writer")
    response = asyncio.run(history.make_chat_history_endpoint(room.root)(
        SimpleNamespace(query_params={"chat_id": str(room.chat_id)})))
    assert response.status_code == 503, "a store that answers later: the read is asked again, never a page without the row"


def test_an_unreadable_store_answers_the_whole_read_as_unavailable(room, monkeypatch):
    """One store holds both streams: when it cannot be read nothing is known, the read answers
    503 with the cursor it was sent (never a page without its newest arrival)."""
    room.deliver("reply 1", 1)

    def refuse(*_args, **_kwargs):
        raise StoreError("dialogue store unreadable")

    monkeypatch.setattr(ds, "probe_rows", refuse)
    response = asyncio.run(history.make_chat_history_endpoint(room.root)(
        SimpleNamespace(query_params={"chat_id": str(room.chat_id)})))
    payload = json.loads(response.body)
    assert response.status_code == 503 and payload["reason_code"] == "history_source_unavailable"
    assert payload["messages"] == [] and payload["has_more"] is True and "latest_message" not in payload["window"]


def deliver_main(room, text: str, minute: int | None, task_id: str = "root-1", **fields) -> None:
    """A Main delivery through the real send seam (``minute=None``: written now, as a live row is)."""
    delivery._handle_send_message({"type": "send_message", "chat_id": 1, "task_id": task_id, "text": text,
                                   **({"ts": ts(minute)} if minute is not None else {}), **fields}, room.host)


def main_window(room, **params) -> dict:
    response = asyncio.run(history.make_chat_history_endpoint(room.root)(SimpleNamespace(query_params=params)))
    assert response.status_code == 200, response.body
    return json.loads(response.body)["window"]


def test_main_names_its_newest_arrival_as_a_project_does(room):
    """Main lands on what arrived last too (owner 06.11, DESIGN "Unread"): a late answer that keeps its earlier ``ts``
    is named out of order, and a child's own words are card content, never Main's arrival."""
    for minute in (10, 11):
        deliver_main(room, f"main reply {minute}", minute)
    deliver_main(room, "late main final", 1)
    assert main_window(room)["latest_message"] == {"history_id": room.row_id("late main final"), "out_of_order": True}
    deliver_main(room, "a child's own words", 12, task_id="kid-1")
    assert main_window(room)["latest_message"]["history_id"] == room.row_id("late main final"), "card content is never it"


def project_row(room, kind: str, minute: int, project_id: str = "racer") -> str:
    """A Project lifecycle row in Main as the host writes it; ``project_id=""``: a row written before it carried one."""
    text = f"Racer task · {kind} {minute}"
    deliver_main(room, text, minute, role="system", system_type=kind, delivery_id=f"{kind}:{minute}", progress_meta={
        "project_name": "Racer", "target_label": "Racer task", "task_name": "Racer task",
        **({"project_id": project_id} if project_id else {})})
    return text


@pytest.mark.parametrize("kind", ["project_started", "project_handoff"])
def test_a_started_or_handed_over_project_main_shows_as_its_portal_is_never_mains_arrival(room, kind):
    """Main draws such a row as the work's portal (work_portal.js ``row``), never a node of its own: it never makes
    Main unread (the producer), and named, Main would stay unread for good (DESIGN "Unread"). The same row with no
    Project id is drawn as text, counts and is named; a completion summary is the author's final bubble, the same."""
    from ouroboros.gateway.ui_preferences import main_room_revision

    deliver_main(room, "main reply", 10)
    counted = main_room_revision(room.root)
    project_row(room, kind, 11)
    assert main_room_revision(room.root) == counted, "a portal is a card: Main is not made unread by it"
    assert main_window(room)["latest_message"]["history_id"] == room.row_id("main reply")
    legacy = project_row(room, kind, 12, project_id="")
    assert main_room_revision(room.root) == counted + 1, "drawn as text, it is a message"
    assert main_window(room)["latest_message"] == {"history_id": room.row_id(legacy), "out_of_order": False}
    final = project_row(room, "project_completion_summary", 13)
    assert main_room_revision(room.root) == counted + 2
    assert main_window(room)["latest_message"] == {"history_id": room.row_id(final), "out_of_order": False}


def refusal_in_main(room, about: str, minute: int) -> None:
    """A model refusal the host queues for Main, as ``llm_substitution._enqueue_owner_route_notice`` writes it:
    a Main System row naming the work that waits on it (``about``), or none."""
    deliver_main(room, f"the model refused its request ({minute})", minute, task_id="", role="system",
                 system_type="model_capability_notice", delivery_id=f"api-connection:test-{minute}",
                 progress_meta={"about_work_task_id": about} if about else {})


def test_a_refusal_a_main_work_waits_on_is_said_in_its_card_and_never_makes_main_unread(room):
    """DESIGN "Unread": where a row is shown decides. A refusal a Main work waits on is said whole by that work's
    card — the page folds the line into it (web/modules/chat_row_placement.js) — so it never makes Main unread.
    The same line for a Project work, whose card stands in its room and not in Main, stays Main's System line and
    counts, as does a refusal that names no work. Every row is stored and shown either way: only the count yields."""
    from ouroboros.gateway.ui_preferences import main_room_revision
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    write_task_result(room.root, "main-work", STATUS_RUNNING, chat_id=1)  # a work Main holds: its card is here
    bind_task_to_project(room.root, "racer-work", "racer", origin={"absent": "system"})  # its card is in its room
    deliver_main(room, "main reply", 10)
    counted = main_room_revision(room.root)

    refusal_in_main(room, "main-work", 11)
    assert main_room_revision(room.root) == counted, "shown in the card: Main is not made unread by it"

    refusal_in_main(room, "racer-work", 12)
    assert main_room_revision(room.root) == counted + 1, "its card is in another room: the System line counts"

    refusal_in_main(room, "", 13)
    assert main_room_revision(room.root) == counted + 2, "a refusal that names no work is Main's System line"

    main = json.loads(asyncio.run(history.make_chat_history_endpoint(room.root)(SimpleNamespace(query_params={}))).body)
    notices = [row for row in main["messages"] if row.get("system_type") == "model_capability_notice"]
    assert [row.get("about_work_task_id") for row in notices] == ["main-work", "racer-work", None], \
        "the row is stored and shown whatever the count"


def test_the_bounded_search_passes_a_portal_row_on_to_mains_own_reply(room, narrow_recent):
    deliver_main(room, "main reply", 5)
    project_row(room, "project_started", 6)
    for index in range(6):
        deliver_main(room, f"child note {index}", 20 + index, task_id="kid-1")
    message_bus.log_chat("in", 1, 7, "owner asks", ts=ts(40))
    recent = main_window(room, n_human="2")
    assert recent["latest_message"] == {"history_id": room.row_id("main reply"), "out_of_order": True}


def ask_from_project(room, monkeypatch):
    """A question the Project's work asks: Main shows it as a copy of the room's (a pointer) and never counts it."""
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from tests.test_quiz_answer import _escalate, _tool_ctx

    write_task_result(room.root, "task-1", STATUS_RUNNING, project_id="racer", chat_id=room.chat_id)
    ctx = _tool_ctx(room.root, task_id="task-1", chat_id=room.chat_id)
    ctx.owner_wait_callback = lambda *_: None
    assert _escalate(ctx, question="Which storage?", wait_for_answer=True,
                     options=[{"label": "Local"}, {"label": "Shared"}]).startswith("OK:")
    event = ctx.pending_events[0]
    assert room.host.bridge.send_quiz(room.chat_id, **{key: event[key] for key in (
        "quiz_id", "question", "options", "stake", "assumption", "state", "task_id", "wait_for_answer")})[0]
    return event["quiz_id"]


def test_a_project_question_main_mirrors_is_never_its_arrival_open_or_answered(room, monkeypatch):
    from ouroboros.gateway.ui_preferences import main_room_revision
    from tests.test_quiz_answer import _decision_app, _post

    deliver_main(room, "main reply", None)
    counted = main_room_revision(room.root)
    quiz_id = ask_from_project(room, monkeypatch)
    assert main_room_revision(room.root) == counted, "a Project's question never counts in Main"
    main_read = json.loads(asyncio.run(history.make_chat_history_endpoint(room.root)(
        SimpleNamespace(query_params={}))).body)
    assert any(row.get("system_type") == "project_question_pointer" for row in main_read["messages"]), "Main shows it"
    assert main_read["window"]["latest_message"]["history_id"] == room.row_id("main reply")
    answered = _post(_decision_app(room.root, monkeypatch, live_task={"id": "task-1", "chat_id": room.chat_id}),
                     {"request_id": "answer-1", "decision_id": f"quiz:task-1:{quiz_id}", "option_index": 1})
    assert answered.status_code == 200, answered.text
    assert main_window(room)["latest_message"]["history_id"] == room.row_id("main reply"), "answered, still not it"


def test_mains_own_question_is_its_arrival_in_the_recent_read_and_the_bounded_search(room, narrow_recent, monkeypatch):
    """The other direction: only a Project's copy is passed over; a question Main's own work asks is Main's message."""
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from tests.test_quiz_answer import _escalate, _tool_ctx

    deliver_main(room, "main reply", None)
    write_task_result(room.root, "main-task", STATUS_RUNNING, chat_id=1)
    ctx = _tool_ctx(room.root, task_id="main-task", chat_id=1)
    ctx.owner_wait_callback = lambda *_: None
    assert _escalate(ctx, question="Which storage, Main?", wait_for_answer=True,
                     options=[{"label": "Local"}, {"label": "Shared"}]).startswith("OK:")
    event = ctx.pending_events[0]
    assert room.host.bridge.send_quiz(1, **{key: event[key] for key in (
        "quiz_id", "question", "options", "stake", "assumption", "state", "task_id", "wait_for_answer")})[0]
    question = next(s.history_id for s in ds.newest(room.root, "chat", limit=1 << 40) if s.row.get("type") == "quiz")
    assert main_window(room)["latest_message"]["history_id"] == question
    for index in range(6):
        deliver_main(room, f"child note {index}", None, task_id="kid-1")
    message_bus.log_chat("in", 1, 7, "owner asks")
    assert main_window(room, n_human="2")["latest_message"] == {"history_id": question, "out_of_order": True}


def test_the_bounded_search_passes_a_project_question_on_to_mains_own_reply(room, narrow_recent, monkeypatch):
    deliver_main(room, "main reply", None)
    ask_from_project(room, monkeypatch)
    for index in range(6):
        deliver_main(room, f"child note {index}", None, task_id="kid-1")
    message_bus.log_chat("in", 1, 7, "owner asks")
    recent = main_window(room, n_human="2")
    assert recent["latest_message"] == {"history_id": room.row_id("main reply"), "out_of_order": True}


def test_a_room_read_while_the_project_registry_is_unreadable_names_no_arrival_and_main_refuses(room):
    """Unclassified, the room is read through Main's lens: its arrival is unknown, never absent
    (which the bottom would decide). Main, "every room that is not a Project", refuses (#3067)."""
    room.deliver("root answer", 5)
    registry = room.root / "state" / "projects.json"
    intact = registry.read_bytes()
    registry.write_bytes(intact[: len(intact) // 2])
    try:
        assert room.read()["window"]["latest_message"] is None
        main = asyncio.run(history.make_chat_history_endpoint(room.root)(SimpleNamespace(query_params={})))
        assert main.status_code == 503 and json.loads(main.body)["reason_code"] == "history_source_unavailable"
    finally:
        registry.write_bytes(intact)
    assert room.read()["window"]["latest_message"] == {"history_id": room.row_id("root answer"), "out_of_order": False}


def test_one_malformed_registry_row_leaves_only_the_room_it_may_hold_unknown(room):
    """A row the strict read refuses cannot unclassify the rooms the readable rows name."""
    room.deliver("root answer", 5)
    registry = room.root / "state" / "projects.json"
    data = json.loads(registry.read_text(encoding="utf-8"))
    registry.write_text(json.dumps({**data, "projects": [*data["projects"], {"chat_id": room.chat_id + 1}]}),
                        encoding="utf-8")
    recent = room.read()
    assert "root answer" in texts(recent)
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("root answer"), "out_of_order": False}
    other = asyncio.run(history.make_chat_history_endpoint(room.root)(
        SimpleNamespace(query_params={"chat_id": str(room.chat_id + 1)})))
    assert json.loads(other.body)["window"]["latest_message"] is None, "the malformed row's room is unknown"


@pytest.fixture
def narrow_recent(monkeypatch):
    """A recent read that stops as soon as its quota is met (a large chat's window)."""
    monkeypatch.setattr(history_paging, "_RECENT_WINDOW_BYTES", 1)


def child_words(room, count: int, minute: int = 20) -> None:
    for index in range(count):
        room.deliver(f"child note {index}", minute + index, task_id="kid-1")


def test_a_message_before_a_recent_quota_of_card_rows_is_named_from_one_bounded_read(room, narrow_recent):
    """A child's words and the owner's own messages fill the quota; the answer before them is still the newest."""
    room.deliver("root answer", 5)
    child_words(room, 6)
    message_bus.log_chat("in", room.chat_id, 7, "owner asks", ts=ts(40))
    assert room.revision() == 1, "only the root answer is a conversation message"
    recent = room.read(n_human="2")
    assert "root answer" not in texts(recent), "the answer lies before the recent selection"
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("root answer"), "out_of_order": True}, \
        "named, and read only on screen: this read cannot place it relative to the bottom"


def test_latest_arrival_search_ignores_the_older_byte_cap(room, narrow_recent, monkeypatch):
    room.deliver("root answer", 5)
    child_words(room, 3)
    monkeypatch.setattr(history_paging, "_PAGE_BYTES", 1)
    recent = room.read(n_human="1")
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("root answer"), "out_of_order": True}


def test_a_room_whose_chat_holds_no_standalone_message_names_nothing(room, narrow_recent):
    child_words(room, 6)
    message_bus.log_chat("in", room.chat_id, 7, "owner asks", ts=ts(40))
    recent = room.read(n_human="2")
    assert recent["has_more"], "the recent selection did not reach the start of the chat"
    assert "latest_message" not in recent["window"], "proven: no standalone message exists to read"


def test_a_bound_reached_before_the_newest_message_leaves_its_arrival_unknown(room, narrow_recent, monkeypatch):
    room.deliver("root answer", 5)
    child_words(room, 8)
    monkeypatch.setattr(history_paging, "_READ_CEILING_ROWS", 1)
    assert room.read(n_human="2")["window"]["latest_message"] is None


def test_an_unreadable_row_between_the_newest_message_and_the_recent_read_leaves_it_unknown(room, narrow_recent):
    room.deliver("root answer", 5)
    room.torn()
    child_words(room, 6)
    assert room.read(n_human="2")["window"]["latest_message"] is None


def test_a_skill_review_after_a_late_answer_does_not_stand_in_for_it(room):
    """Skill reviews are appended beside the conversation and never count as unread."""
    room.deliver("reply 5", 5)
    room.deliver("late final", 1)
    ds.append(room.root, "chat", {"ts": ts(9), "direction": "system", "type": "skill_review", "chat_id": room.chat_id,
                                  "skill": "weather", "status": "pass", "text": "Skill review: `weather` — status=pass"})
    assert room.revision() == 2
    assert room.read()["window"]["latest_message"] == {
        "history_id": room.row_id("late final"), "out_of_order": True}


def legacy_child_final(room, text: str, minute: int, task_id: str = "kid-old") -> None:
    """A child's final written before chat rows carried lineage: only its task result names the child."""
    from ouroboros.task_results import write_task_result

    write_task_result(room.root, task_id, "completed", delegation_role="subagent", parent_task_id="root-1",
                      root_task_id="root-1", role="researcher")
    ds.append(room.root, "chat", {"ts": ts(minute), "direction": "out", "chat_id": room.chat_id,
                                  "text": text, "task_id": task_id})


def test_a_legacy_child_final_its_task_result_names_is_never_the_newest_message(room):
    """History recovers the child's lineage from its task result and shows the final in the child's card."""
    room.deliver("root answer", 5)
    legacy_child_final(room, "legacy child final", 6)
    recent = room.read()
    (child,) = [row for row in recent["messages"] if row.get("text") == "legacy child final"]
    assert child["delegation_role"] == "subagent" and child["parent_task_id"] == "root-1", "shown in the child's card"
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("root answer"), "out_of_order": False}


@pytest.mark.parametrize("older, missing", [(False, False), (True, False), (False, True)],
                         ids=["recent", "bounded-search", "document-missing"])
def test_a_failed_speaker_read_cannot_make_a_legacy_child_the_latest_message(
        room, narrow_recent, monkeypatch, older, missing):
    from ouroboros import task_reads, task_store

    room.deliver("root answer", 5)
    legacy_child_final(room, "child report", 6)
    if older:
        child_words(room, 3)
    read, failures = task_store.display_documents, []

    def unavailable(root, task_ids, *args, **kwargs):
        tasks = list(task_ids)
        if "kid-old" in tasks:
            failures.append(tasks)
            if missing:
                return read(root, set(tasks) - {"kid-old"}, *args, **kwargs)
            raise StoreError("speaker unavailable")
        return read(root, tasks, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(task_store, "display_documents", unavailable)
        if getattr(task_reads, "display_documents", None) is read:
            fault.setattr(task_reads, "display_documents", unavailable)
        page = room.read(n_human="2")
        assert failures and page["window"]["latest_message"] is None
        assert "chat_projection_failed" in page["window"]["truncated_by"]
        assert not {"latest_absent", "latest_before"} & page["window"].keys()
        assert not page.get("after_cursor") and not page.get("next_cursor")
    recovered = room.read(n_human="2")
    assert recovered["window"]["latest_message"] == {"history_id": room.row_id("root answer"), "out_of_order": older}


@pytest.mark.parametrize("old_result", [False, True], ids=["missing-result", "pre-upgrade-result"])
def test_a_legacy_child_final_uses_the_progress_lineage_the_client_reads(room, old_result):
    """A pre-upgrade result file never enters the store; the page still knows the child's parent."""
    room.deliver("root answer", 5)
    lineage = {"delegation_role": "subagent", "parent_task_id": "root-1",
               "root_task_id": "root-1", "subagent_task_id": "kid-old"}
    ds.append(room.root, "chat", {"ts": ts(6), "direction": "out", "chat_id": room.chat_id,
                                  "text": "legacy child final", "task_id": "kid-old"})
    ds.append(room.root, "progress", {
        "ts": ts(4), "chat_id": room.chat_id, "task_id": "root-1", "content": "Child scheduled",
        "subagent_event": "scheduled", **lineage})
    if old_result:  # an unstamped file beside the store: the import quarantines it, the store never lists it
        path = room.root / "task_results" / "kid-old.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"id": "kid-old", "status": "completed", **lineage}), encoding="utf-8")
        from ouroboros.store_import import ensure_current_store
        ensure_current_store(room.root)  # the boot door's real import judges it; a page read never imports
    recent = room.read()
    assert any(row.get("subagent_task_id") == "kid-old" for row in recent["messages"])
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("root answer"), "out_of_order": False}
    if old_result:
        assert not result_exists(room.root, "kid-old"), "the unstamped result is not current lineage"
    # The scheduling row's task_id names the parent, and a delivery from that
    # same child still stands alone. Neither may be mistaken for child speech.
    assert room.host.bridge.send_photo(room.chat_id, b"\x89PNG\r\n\x1a\n", caption="child photo", task_id="kid-old")[0]
    recent = room.read()
    photo = next(row for row in recent["messages"] if row.get("system_type") == "photo")
    assert recent["window"]["latest_message"] == {"history_id": photo["history_id"], "out_of_order": False}


def test_a_quiet_older_read_does_not_name_a_legacy_child_final_split_from_its_scheduling_evidence(
        room, narrow_recent, monkeypatch):
    """The cut between two older reads can separate a legacy child's final (no lineage on its row, no task
    result) from the progress row that names the child. One batch delivered whole showed the schedule
    beside the final and the final was never named; the read that holds the final without that evidence
    must not name it either: it names nothing and keeps the search open for the pages below."""
    room.deliver("root answer", 5)
    ds.append(room.root, "chat", {"ts": ts(6), "direction": "out", "chat_id": room.chat_id,
                                  "text": "legacy child final", "task_id": "kid-old"})
    for index in range(4):
        message_bus.log_chat("in", room.chat_id, 7, f"owner asks {index}", ts=ts(20 + index))
    ds.append(room.root, "progress", {
        "ts": ts(3), "chat_id": room.chat_id, "task_id": "root-1", "content": "Child scheduled",
        "subagent_event": "scheduled", "delegation_role": "subagent", "parent_task_id": "root-1",
        "root_task_id": "root-1", "subagent_task_id": "kid-old"})
    for index in range(2):
        ds.append(room.root, "progress", {"ts": ts(30 + index), "chat_id": room.chat_id, "task_id": "kid-9",
                                         "content": f"other child step {index}", "type": "review_reference"})
    for index in range(2):
        ds.append(room.root, "progress", {"ts": ts(40 + index), "chat_id": room.chat_id, "task_id": "root-1",
                                         "content": f"ordinary step {index}"})
    monkeypatch.setattr(history_paging, "_ARRIVAL_SEARCH_ROWS", 1)
    whole = follow(room, room.read(n_human="2", n_progress="1")["next_cursor"])
    together = next(page for page in whole if "legacy child final" in texts(page))
    assert any(row.get("subagent_task_id") == "kid-old" for row in together["messages"])
    answer = {"history_id": room.row_id("root answer"), "out_of_order": True}
    assert together["window"]["latest_message"] == answer
    monkeypatch.setattr(history_paging, "_PAGE_ROWS", 2)
    recent = room.read(n_human="2", n_progress="1")
    assert recent["window"]["latest_message"] is None and recent["window"]["latest_before"] > 0
    pages = follow(room, recent["next_cursor"])
    split = next(page for page in pages if "legacy child final" in texts(page))
    assert not any(row.get("subagent_task_id") == "kid-old" for row in split["messages"])
    assert any(row.get("subagent_task_id") == "kid-old" for page in pages[pages.index(split) + 1:]
               for row in page["messages"])
    assert [page["window"]["latest_message"] for page in pages if page["window"].get("latest_message")] == [answer]
    # What the child delivers is its own bubble and stays eligible, as on a page that knows the child.
    assert room.host.bridge.send_photo(room.chat_id, b"\x89PNG\r\n\x1a\n", caption="child photo", task_id="kid-old")[0]
    recent = room.read(n_human="2", n_progress="1")
    (photo,) = [row for row in recent["messages"] if row.get("system_type") == "photo"]
    assert recent["window"]["latest_message"] == {"history_id": photo["history_id"], "out_of_order": False}


def durable_child(room, task_id: str = "kid-1") -> None:
    """The child's lineage as its task result persists it, recovered for every row the child wrote."""
    from ouroboros.task_results import write_task_result

    write_task_result(room.root, task_id, "running", delegation_role="subagent", parent_task_id="root-1",
                      root_task_id="root-1", role="researcher")


def test_a_photo_a_child_delivers_is_shown_alone_and_is_the_newest_arrival(room):
    """A child's words are card content; what it delivers (a photo, a file, links, a question) is
    its own bubble in the conversation, which the producer counts."""
    durable_child(room)
    room.deliver("root answer", 5)
    room.deliver("child note", 6, task_id="kid-1")
    before = room.revision()
    assert room.host.bridge.send_photo(room.chat_id, b"\x89PNG\r\n\x1a\n", caption="child photo", task_id="kid-1")[0]
    assert room.revision() == before + 1, "the producer counts the child's photo"
    recent = room.read()
    (photo,) = [row for row in recent["messages"] if row.get("system_type") == "photo"]
    assert photo["delegation_role"] == "subagent", "its lineage is known, and it is still shown alone"
    assert recent["window"]["latest_message"] == {"history_id": photo["history_id"], "out_of_order": False}, \
        "the root answer on screen is not the photo that arrived after it"


def test_a_question_a_child_asked_before_the_recent_selection_is_named_by_the_bounded_search(room, narrow_recent):
    from ouroboros.owner_quiz import record_asked

    durable_child(room)
    room.deliver("root answer", 5)
    # Publication consumes the accepted canonical ask, as the escalation tool does.
    record_asked(room.root, "kid-1", quiz_id="q-kid", question="Ship it?", options=["Yes", "No"],
                 assumption="I ship after review", chat_id=room.chat_id)
    assert room.host.bridge.send_quiz(room.chat_id, "q-kid", "Ship it?", ["Yes", "No"],
                                      assumption="I ship after review", task_id="kid-1")[0]
    child_words(room, 6)
    message_bus.log_chat("in", room.chat_id, 7, "owner asks", ts=ts(40))
    recent = room.read(n_human="2")
    assert "Ship it?" not in texts(recent), "the question lies before the recent selection"
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("Ship it?"), "out_of_order": True}


def test_a_legacy_child_final_before_the_recent_selection_does_not_stand_in_for_the_root_answer(room, narrow_recent):
    room.deliver("root answer", 5)
    legacy_child_final(room, "legacy child final", 6)
    child_words(room, 6)
    message_bus.log_chat("in", room.chat_id, 7, "owner asks", ts=ts(40))
    recent = room.read(n_human="2")
    assert "legacy child final" not in texts(recent), "both lie before the recent selection"
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("root answer"), "out_of_order": True}


def follow(room, cursor):
    """Every older page from ``cursor`` down to the start of the chat."""
    pages = []
    while cursor:
        pages.append(room.read(cursor=cursor))
        cursor = pages[-1]["next_cursor"]
    return pages


def test_older_pages_carry_a_bounded_search_on_to_the_newest_message(room, narrow_recent, monkeypatch):
    """The recent read's bound came first. Its older pages continue the search: the one holding the
    newest standalone message names it, relative to the chain's frozen boundary; none other does."""
    room.deliver("first answer", 1)
    room.deliver("root answer", 5)
    child_words(room, 8)
    message_bus.log_chat("in", room.chat_id, 7, "owner asks", ts=ts(40))
    monkeypatch.setattr(history_paging, "_READ_CEILING_ROWS", 1)
    recent = room.read(n_human="2")
    answer = room.row_id("root answer")
    assert recent["window"]["latest_message"] is None, "unknown: the bound came before the answer"
    assert int(answer.split(":")[1]) < recent["window"]["latest_before"] < ds.stream_end(room.root, "chat"), \
        "but searched: nothing newer lies at or after latest_before"
    replay = room.read(cursor=recent["page_cursor"])
    assert replay["window"]["latest_message"] is None and "latest_before" not in replay["window"]

    pages = follow(room, recent["next_cursor"])
    named = [page["window"].get("latest_message", "nothing") for page in pages]
    holding = next(page for page in pages if page["window"].get("latest_message"))
    assert [name for name in named if name != "nothing"] == [{"history_id": answer, "out_of_order": True}], \
        ("the pages above it hold no standalone message, and the pages below it name nothing", named)
    assert named[0] == "nothing" and named[-1] == "nothing", named
    assert "root answer" in texts(holding) and holding["coverage"]["upper"] == recent["coverage"]["upper"]
    assert room.read(cursor=holding["page_cursor"])["window"]["latest_message"] == {
        "history_id": answer, "out_of_order": True}, "a restored page names it again"
    assert "first answer" in texts(pages[-1])


def test_an_unreadable_row_interrupts_the_continued_search(room, narrow_recent, monkeypatch):
    room.deliver("root answer", 5)
    room.torn()
    child_words(room, 8)
    monkeypatch.setattr(history_paging, "_READ_CEILING_ROWS", 1)
    recent = room.read(n_human="2")
    assert recent["window"]["latest_message"] is None and recent["window"]["latest_before"] > 0
    pages = follow(room, recent["next_cursor"])
    assert any("root answer" in texts(page) for page in pages)
    assert not any(page["window"].get("latest_message") for page in pages), \
        "past an unreadable row the answer may not be the newest message"


@pytest.mark.parametrize("torn", [False, True], ids=["clean", "unreadable"])
def test_a_continued_search_reaching_the_clean_start_of_the_chat_proves_no_message_is_there(
        room, narrow_recent, monkeypatch, torn):
    """A room holding only a child's words and the owner's own messages (a revision once counted a
    child's words): the older page that reaches the start of the chat with none says so, positively,
    so the bottom decides. Past an unreadable row nothing is proven."""
    if torn:
        room.torn()
    child_words(room, 8)
    message_bus.log_chat("in", room.chat_id, 7, "owner asks", ts=ts(40))
    monkeypatch.setattr(history_paging, "_READ_CEILING_ROWS", 1)
    recent = room.read(n_human="2")
    assert recent["window"]["latest_message"] is None and recent["window"]["latest_before"] > 0
    pages = follow(room, recent["next_cursor"])
    assert not any(page["window"].get("latest_message") for page in pages)
    assert [page["window"].get("latest_absent", False) for page in pages] == [False] * (len(pages) - 1) + [not torn]
    assert room.read(cursor=pages[-1]["page_cursor"])["window"].get("latest_absent", False) is not torn, \
        "a restored page says it again"


def test_a_search_that_found_the_newest_message_is_not_continued(room, narrow_recent, monkeypatch):
    room.deliver("first answer", 1)
    room.deliver("root answer", 5)
    child_words(room, 6)
    recent = room.read(n_human="2")
    assert recent["window"]["latest_message"] == {"history_id": room.row_id("root answer"), "out_of_order": True}
    assert "latest_before" not in recent["window"]
    monkeypatch.setattr(history_paging, "_PAGE_ROWS", 1)  # shrink the page, not the frozen batch's allowance
    assert not any("latest_message" in page["window"] for page in follow(room, recent["next_cursor"]))


def test_the_arrival_search_keeps_its_own_bound_below_the_page_ceiling(room, narrow_recent, monkeypatch):
    """Naming the newest arrival is paid on every recent read: it stops at its own small
    bound and passes the fact on, while the pages themselves read to their quota."""
    room.deliver("root answer", 5)
    child_words(room, 8)
    monkeypatch.setattr(history_paging, "_ARRIVAL_SEARCH_ROWS", 1)
    recent = room.read(n_human="2")
    assert recent["window"]["latest_message"] is None and recent["window"]["latest_before"] > 0
    older = room.read(cursor=recent["next_cursor"])
    assert len([text for text in texts(older) if text.startswith("child note")]) == 2, \
        "the page ceiling, not the arrival bound, governs an ordinary older page"


def test_a_cursor_carries_its_quiet_fact_as_a_boolean_and_older_cursors_still_read(room):
    import base64

    for minute in range(3):
        room.deliver(f"reply {minute}", minute)
    cursor = room.read(n_human="1")["next_cursor"]
    state = json.loads(base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4)))
    encode = lambda value: base64.urlsafe_b64encode(json.dumps(value).encode()).decode().rstrip("=")  # noqa: E731
    legacy = {key: value for key, value in state.items() if key != "quiet"}
    assert texts(room.read(cursor=encode(legacy))) == texts(room.read(cursor=cursor)), "a saved older cursor reads on"
    response = asyncio.run(history.make_chat_history_endpoint(room.root)(SimpleNamespace(query_params={
        "chat_id": str(room.chat_id), "cursor": encode({**state, "quiet": "yes"})})))
    assert response.status_code == 400
