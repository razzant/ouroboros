"""Projects ordered by their newest message (DESIGN Shell "Navigation"; ``ouroboros/room_messages.py``).

The rows come from their real producers (``message_bus``, the terminal delivery's event, the terminal
projection, a binding, the archive import) through the one writer seam into ``state/dialog.sqlite``; the
order is read where the sidebar reads it (``projects_registry.projects_summary``)."""
import contextlib
import json
import types

import pytest

from ouroboros import dialogue_store as ds, projects_registry as registry, room_messages
from supervisor import message_bus

PAST, T = "2020-11-07T{}:00+00:00".format, "2099-11-07T{}:00+00:00".format  # before and after the rooms' creation


@pytest.fixture
def bus(tmp_path, monkeypatch):
    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = lambda _frame: None
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s", "owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    ds.ensure(tmp_path)
    return types.SimpleNamespace(root=tmp_path, bridge=bridge)


def dated(root):
    """The history pass, as the first maintenance look after an update runs it; then the job rests."""
    from ouroboros import maintenance_jobs

    row = lambda: maintenance_jobs.job(root, room_messages.JOB) or {}  # noqa: E731
    assert room_messages.due(root, row(), {}, True)
    assert room_messages.run(root, lambda: False)["state"] == "done"
    assert not room_messages.due(root, row(), {}, True)


def time_of(root, room):
    return (room_messages.read(root)[0] or {}).get(room, "")


def forget_dating(root):
    """The store as a body without ``room_messages`` left it: its rows, revisions and cursors, no times."""
    with ds.transaction(root, write=True) as conn:
        conn.execute("DROP TABLE IF EXISTS room_messages")
        conn.execute("DELETE FROM meta WHERE key IN (?, ?)", (room_messages.GENERATION_KEY, room_messages.REVISION_KEY))


def test_dating_and_evidence_select_a_retained_opening_by_the_projects_reservation(bus):
    from ouroboros import chat_references, dialogue_evidence, owner_words
    from ouroboros.chat_chain import format_address
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.tools.tool_context import ToolContext
    from tests._bindings import save_bindings

    root = bus.root
    room = registry.create_project(root, "garden")["chat_id"]
    stale = registry.create_project(root, "shed")["chat_id"]
    ref, text = owner_row_source({"chat_id": 1, "ts": PAST("08:00"), "direction": "in",
                                  "client_message_id": "opening", "text": "Retained request"})
    save_bindings(root, {"bindings": {"first": {"project_id": "garden", "project_chat_id": stale,
                                               "source_ref": ref, "source_text": text, "source_projectable": True}}})
    reply = {"address": format_address(ref)}
    for chat, expected in ((stale, False), (room, True)):
        assert room_messages.newest(root, chat) == (ref["ts"] if expected else "")
        assert (text in dialogue_evidence.read_room_source(root, chat)["text"]) is expected
        ctx = ToolContext(repo_dir=root, drive_root=root, task_id="reader", current_chat_id=chat, task_metadata={})
        captured = dialogue_evidence.WorkRoom(chat, chat)
        assert (text in owner_words.owner_words_text(ctx, room=captured)) is expected
        assert bool(chat_references.visible_source_reply(root, ref, chat, reply=reply, visibility={})) is expected


def room_facts(root, room):
    return {key: value for key, value in (ds.room(root, room) or {}).items()}


@pytest.mark.parametrize("stale", [False, True])
def test_correction_uses_the_rooms_in_history_without_validating_unrelated_routing(bus, stale):
    from ouroboros import chat_chain
    from ouroboros.owner_relay import owner_row_source
    from tests._bindings import save_bindings

    root = bus.root
    room = registry.create_project(root, "alpha", name="Alpha")["chat_id"]
    other = registry.create_project(root, "other", name="Other")["chat_id"]
    opening = {"chat_id": 1, "direction": "in", "text": "Open", "ts": PAST("06:00")}
    ds.append(root, "chat", opening)
    ds.append(root, "chat", {"chat_id": other, "direction": "out", "text": "Reply",
                             "task_id": "work", "ts": PAST("07:00")})
    ref, _ = owner_row_source(opening)
    # A numeric string admits the physical opening but does not move the work's speech.
    held = str(other if stale else room)
    save_bindings(root, {"bindings": {"work": {"task_id": "work", "project_id": "alpha",
                                               "project_chat_id": held, "source_ref": ref}}})
    with pytest.raises(ValueError):
        registry.RoomResolver(root, current=True)("work")
    expected = {room: PAST("06:00"), other: PAST("07:00")}
    for chat, stamp in expected.items():
        assert [entry.row["ts"] for entry in chat_chain.room_rows(root, chat)] == [stamp]
    path = registry._registry_path(root)
    data = json.loads(path.read_text(encoding="utf-8"))
    next(row for row in data["projects"] if row["id"] == "other")["routing_generation"] = "broken"
    path.write_text(json.dumps(data), encoding="utf-8")

    forget_dating(root)
    dated(root)
    assert {chat: time_of(root, chat) for chat in expected} == expected


@pytest.mark.parametrize("remaining", ["", PAST("06:00")], ids=["empty", "earlier"])
def test_replacing_an_incorrect_date_advances_once_and_only_after_a_good_read(bus, monkeypatch, remaining):
    from ouroboros import project_dialogue, store_bindings
    from ouroboros.gateway.state_publication import _dialogue_revision
    from ouroboros.owner_relay import owner_row_source

    root = bus.root
    room = registry.create_project(root, "correct", name="Correct")["chat_id"]
    ref, text = owner_row_source({"direction": "in", "chat_id": 1, "text": "Missing", "ts": PAST("08:00")})
    registry.bind_task_to_project(root, "old", "correct", room, origin={"ref": ref, "text": text})
    dated(root)
    if remaining:
        message_bus.send_with_budget(room, "Original", ts=remaining)
    with ds.transaction(root, write=True) as conn:
        room_messages.note(conn, [(room, PAST("09:00"))])
    revision = ds.meta(root, room_messages.REVISION_KEY)
    key = _dialogue_revision(root)
    assert key is not None

    def missing(*_args, **_kwargs):
        raise ds.StoreBusy("unreadable")

    readers = [(registry, "reserved_rooms"), (store_bindings, "projection"), (store_bindings, "room_rows"),
               (project_dialogue, "resolve_owner_message_source")]
    if remaining:
        readers.append((ds, "rows_at"))
    for source, name in readers:
        with monkeypatch.context() as failed:
            failed.setattr(source, name, missing)
            with pytest.raises(ds.StoreBusy):
                room_messages.reread(root, room, replace=True)
        assert _dialogue_revision(root) == key and time_of(root, room) == PAST("09:00")
    for _ in range(2):
        assert room_messages.reread(root, room, replace=True)
        assert time_of(root, room) == remaining and _dialogue_revision(root) != key
        assert ds.meta(root, room_messages.REVISION_KEY) == revision + 1
        [project] = registry.projects_summary(root, by_message=True)
        assert project["last_message_source"] == ("message" if remaining else "created")


def test_an_unreadable_retained_opening_cannot_erase_its_date(bus):
    from ouroboros import store
    from ouroboros.owner_relay import owner_row_source

    root = bus.root
    room = registry.create_project(root, "copy", name="Copy")["chat_id"]
    dated(root)
    ref, text = owner_row_source({"direction": "in", "chat_id": 1, "text": "Open", "ts": PAST("08:00")})
    registry.bind_task_to_project(root, "copy", "copy", room,
                                  origin={"ref": ref, "text": text, "snapshot": {"projectable": True}})
    before = room_messages.read(root)
    assert before[0][room] == ref["ts"]
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE binding_texts SET text=x'ff'")
    with pytest.raises(ds.StoreError):
        room_messages.reread(root, room, replace=True)
    assert room_messages.read(root) == before
    forget_dating(root)
    dated(root)
    assert room not in room_messages.read(root)[0]


def test_a_damaged_opening_keeps_its_date_without_blocking_the_next_project(bus, monkeypatch, caplog):
    from ouroboros import project_dialogue, store
    from ouroboros.owner_relay import owner_row_source

    root = bus.root
    first, other = sorted((registry.create_project(root, name, name=name.title()) for name in ("copy", "other")),
                          key=lambda project: project["chat_id"])
    room, healthy = first["chat_id"], other["chat_id"]
    dated(root)
    ref, text = owner_row_source({"direction": "in", "chat_id": 1, "text": "Open", "ts": PAST("08:00")})
    registry.bind_task_to_project(root, "copy", first["id"], room,
                                  origin={"ref": ref, "text": text, "snapshot": {"projectable": True}})
    assert time_of(root, room) == ref["ts"]
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE binding_texts SET text=x'ff'")
    # A second opening still needs a lookup. Its read failure must win over the known gap.
    missing, words = owner_row_source({"direction": "in", "chat_id": 1, "text": "Missing", "ts": PAST("05:00")})
    registry.bind_task_to_project(root, "lookup", first["id"], room, origin={"ref": missing, "text": words})
    message_bus.send_with_budget(healthy, "Actual message", ts=PAST("07:00"))
    with ds.transaction(root, write=True) as conn:
        room_messages.note(conn, [(healthy, PAST("09:00"))])
        ds._set_meta(conn, room_messages.GENERATION_KEY, 1)
    revision = ds.meta(root, room_messages.REVISION_KEY)
    for failure in (ds.StoreBusy, ds.StoreMigrating, ds.StoreError, OSError):
        def unavailable(*_args, error=failure):
            raise error("lookup failed")

        with monkeypatch.context() as held:
            held.setattr(project_dialogue, "resolve_owner_message_source", unavailable)
            with pytest.raises(failure, match="lookup failed"):
                room_messages.run(root, lambda: False)
        assert room_messages.read(root) == (None, None) and room_messages.due(root, {}, {}, False)
    caplog.clear()
    dated(root)
    assert any(record.name == room_messages.__name__ and room in record.args for record in caplog.records)
    assert ds.meta(root, room_messages.REVISION_KEY) == revision + 1
    assert [(p["chat_id"], p["last_message_at"]) for p in registry.projects_summary(root, by_message=True)] == [
        (room, ref["ts"]), (healthy, PAST("07:00"))]


def test_replaced_bindings_keep_a_date_for_an_unknown_reply_but_retry_a_failed_probe(bus, monkeypatch, caplog):
    from ouroboros import room_appearances, room_membership
    from ouroboros.chat_references import reference_from_row
    from tests._dialogue import import_all, seed

    root = bus.root
    room = registry.create_project(root, "reply", name="Reply")["chat_id"]
    target = {"chat_id": room, "direction": "out", "text": "Target", "ts": PAST("06:00")}
    legacy = reference_from_row(target)
    legacy.pop("target_home")
    reply = {"chat_id": 1, "direction": "in", "text": "Answer", "ts": PAST("08:00"), "reply_to": legacy}
    seed(root, archives={"chat_20261001T000000.jsonl": [json.dumps(target)[:20] + "\n", reply]})
    import_all(root)
    room_appearances.run(root, lambda: False)
    dated(root)
    with ds.transaction(root, write=True) as conn:
        room_messages.note(conn, [(room, reply["ts"])])
        ds._set_meta(conn, room_messages.BINDINGS_KEY, ["replaced", 1])
    before = room_messages.read(root)

    def unavailable(*_args):
        raise ds.StoreBusy("held")

    with monkeypatch.context() as held:
        held.setattr(room_membership, "unknown_target_rooms", unavailable)
        with pytest.raises(ds.StoreBusy):
            room_messages.run(root, lambda: False)
    assert ds.meta(root, room_messages.BINDINGS_KEY) == ["replaced", 1]
    caplog.clear()
    dated(root)
    assert room_messages.read(root) == before
    assert any(record.name == room_messages.__name__ and room in record.args for record in caplog.records)


@pytest.mark.parametrize("during", [False, True])
def test_a_reply_index_rebuild_prevents_a_destructive_correction(bus, monkeypatch, during):
    from ouroboros import room_appearances

    root = bus.root
    room = registry.create_project(root, "reply", name="Reply")["chat_id"]
    dated(root)
    message_bus.send_with_budget(room, "Earlier", ts=PAST("06:00"))
    with ds.transaction(root, write=True) as conn:
        room_messages.note(conn, [(room, PAST("09:00"))])
    before, newest = room_messages.read(root), room_messages.newest

    def reopen():
        with ds.transaction(root, write=True) as conn:
            room_appearances.owe_restored_targets(conn)

    def change_coverage(*args, **kwargs):
        result = newest(*args, **kwargs)
        if during:
            reopen()  # a progress import can reopen the pass without moving the chat end
        else:
            room_appearances.run(root, lambda: False)
        return result

    if not during:
        reopen()
    with monkeypatch.context() as race:
        race.setattr(room_messages, "newest", change_coverage)
        with pytest.raises(ds.StoreError):
            room_messages.reread(root, room, replace=True)
    assert room_messages.read(root) == before
    if during:
        room_appearances.run(root, lambda: False)
    assert room_messages.reread(root, room, replace=True) and time_of(root, room) == PAST("06:00")


def test_an_incomplete_archive_allows_a_proven_increase_but_cannot_lower_a_date(bus, monkeypatch, caplog):
    from ouroboros import dialogue_import, maintenance, room_appearances
    from ouroboros.owner_relay import owner_row_source
    from tests._dialogue import seed

    root = bus.root
    first, second = sorted((registry.create_project(root, name, name=name.title()) for name in ("early", "busy")),
                           key=lambda project: project["chat_id"])
    room = second["chat_id"]
    segment = "chat_20261001T000000.jsonl"
    seed(root, archives={segment: [{"direction": "in", "chat_id": 1, "text": "Earlier", "ts": PAST("05:00")}]})
    dialogue_import.cutover(root)
    dated(root)
    message_bus.send_with_budget(1, "Work", ts=PAST("07:00"), task_id="late")
    seed(root, archives={segment: ["\n"]})
    dialogue_import._plan(root, "chat", dialogue_import.segment_plan(root, "chat"))
    assert ds.range_coverage(root, "chat")["mismatch"] == 1
    ref, text = owner_row_source({"direction": "in", "chat_id": 1, "text": "Missing", "ts": PAST("08:00")})
    held = ds.meta(root, room_messages.BINDINGS_KEY)
    binding = registry.bind_task_to_project(root, "early", first["id"], first["chat_id"],
                                            origin={"ref": ref, "text": text})
    assert binding["source_text"] == text and "source_projectable" not in binding
    assert ds.meta(root, room_messages.BINDINGS_KEY) == held
    with pytest.raises(ds.StoreError):
        room_messages.newest(root, first["chat_id"])
    with busy_store_and_job_row(monkeypatch):
        registry.bind_task_to_project(root, "late", second["id"], room, origin={"absent": "system"})
    caplog.clear()
    assert maintenance.run_job(root, room_messages.JOB)["items"] == 2
    assert any(record.name == room_messages.__name__ and first["chat_id"] in record.args for record in caplog.records)
    assert first["chat_id"] not in room_messages.read(root)[0]
    assert time_of(root, room) == PAST("07:00")
    with ds.transaction(root, write=True) as conn:
        room_messages.note(conn, [(room, PAST("09:00"))])
    before = room_messages.read(root)
    with pytest.raises(ds.StoreError):
        room_messages.reread(root, room, replace=True)
    assert room_messages.read(root) == before

    # An appearance job cannot start while this archive has a recorded mismatch.
    # A real pending import must still hold back the correction until it finishes.
    with ds.transaction(root, write=True) as conn:
        ds._set_meta(conn, room_messages.GENERATION_KEY, 1)
        room_appearances.owe_restored_targets(conn)
    assert not room_appearances.due(root, {}, {}, False)
    pending = "chat_20261002T000000.jsonl"
    seed(root, archives={pending: ["\n"]})
    dialogue_import._plan(root, "chat", dialogue_import.segment_plan(root, "chat"))
    assert ds.range_coverage(root, "chat")["pending"] == 1
    with pytest.raises(ds.StoreMigrating):
        room_messages.run(root, lambda: False)
    assert room_messages.read(root) == (None, None)
    assert dialogue_import.import_segment(root, "chat", pending)["status"] == "done"
    assert not room_appearances.due(root, {}, {}, False)
    caplog.clear()
    dated(root)
    assert room_messages.read(root) == before
    assert any(record.name == room_messages.__name__ and room in record.args for record in caplog.records)
    listed = {p["chat_id"]: p for p in registry.projects_summary(root, by_message=True)}
    assert listed[room]["last_message_at"] == PAST("09:00")
    assert listed[first["chat_id"]]["last_message_source"] == "created"


@pytest.mark.parametrize("race", ["caught-up", "behind", "resumed-history"])
def test_incremental_dating_moves_only_the_witness_it_read(bus, monkeypatch, race):
    root = bus.root
    room = registry.create_project(root, "race", name="Race")["chat_id"]
    dated(root)
    original = ds.meta(root, room_messages.BINDINGS_KEY)
    registry.bind_task_to_project(root, "first", "race", room, origin={"absent": "system"})
    assert ds.meta(root, room_messages.BINDINGS_KEY) != original
    deferred = []
    if race != "caught-up":
        with monkeypatch.context() as delayed:
            delayed.setattr(room_messages, "bound", lambda *args: deferred.append(args))
            registry.bind_task_to_project(root, "earlier", "race", room, origin={"absent": "system"})
        assert deferred
    catch_up = room_messages._catch_up

    def concurrent(*args):
        assert catch_up(*args)
        if race == "resumed-history":
            # A resumed full pass just published its original (earlier) input boundary.
            with ds.transaction(root, write=True) as conn:
                ds._set_meta(conn, room_messages.BINDINGS_KEY, original)
            return True
        for binding in deferred:
            room_messages.bound(*binding)
        registry.bind_task_to_project(root, "later", "race", room, origin={"absent": "system"})
        assert ds.meta(root, room_messages.BINDINGS_KEY) == room_messages.bindings_witness(root)
        return True

    monkeypatch.setattr(room_messages, "_catch_up", concurrent)
    assert room_messages.run(root, lambda: False)["state"] == "done"
    expected = original if race == "resumed-history" else room_messages.bindings_witness(root)
    assert ds.meta(root, room_messages.BINDINGS_KEY) == expected
    assert room_messages.due(root, {}, {}, False) == (race == "resumed-history")


def test_messages_results_and_questions_date_a_project_and_host_rows_do_not(bus):
    root, room = bus.root, registry.create_project(bus.root, "alpha", name="Alpha")["chat_id"]
    dated(root)
    message_bus.log_chat("in", room, 7, "Owner asks", ts=PAST("10:00"))
    assert time_of(root, room) == PAST("10:00")  # the owner's own words, before any answer
    message_bus.send_with_budget(room, "The reply", ts=PAST("10:01"), task_id="t1")
    assert time_of(root, room) == PAST("10:01")
    revision = room_messages.read(root)[1]
    # Housekeeping and the work's own motion: a closure, a pause, progress, a card's line, a child's words.
    message_bus.send_with_budget(room, "Ouroboros closed this project.", ts=PAST("11:00"), role="system",
                                 system_type="project_closure")
    message_bus.send_with_budget(room, "Paused for resources", ts=PAST("11:01"), task_id="t1", role="system",
                                 system_type="task_pause_notice")
    message_bus.send_with_budget(room, "Working on it", ts=PAST("11:02"), task_id="t1", is_progress=True)
    message_bus.send_with_budget(room, "Custody kept", ts=PAST("11:03"), task_id="t1", role="system",
                                 system_type="custody_notice", progress_meta={"card_row": "timeline", "card_row_id": "k"})
    message_bus.send_with_budget(room, "A helper's words", ts=PAST("11:04"), task_id="c1",
                                 progress_meta={"delegation_role": "subagent", "parent_task_id": "t1", "root_task_id": "t1"})
    assert time_of(root, room) == PAST("10:01") and room_messages.read(root)[1] == revision
    facts = room_facts(root, room)
    assert facts["activity_at"] == PAST("11:04") and facts["revision"] >= 2  # activity and unread move as before
    # A question is a message (``send_quiz``'s canonical row); closing an older one is not; the owner's answer is.
    quiz = {"quiz_id": "q1", "options": [{"label": "A"}, {"label": "B"}], "state": "open"}
    message_bus.log_chat("out", room, 7, "Which one?", ts=PAST("12:00"), task_id="t1", record_type="quiz", feed=True,
                         client_message_id="quiz_publication:t1:q1", require_write=True, quiz=quiz)
    assert time_of(root, room) == PAST("12:00") and room_messages.read(root)[1] != revision
    message_bus.log_chat("system", room, 0, "no longer needed", ts=PAST("12:30"), task_id="t0", record_type="quiz_closed",
                         quiz={**quiz, "quiz_id": "q0", "state": "closed"}, client_message_id="quiz_closed:t0:q0",
                         source="model_question_close", require_write=True)  # events_chat_delivery's row
    assert time_of(root, room) == PAST("12:00")
    message_bus.log_chat("system", room, 0, "A", ts=PAST("12:40"), source="owner_quiz_answer", task_id="t1",
                         record_type="quiz_answer", quiz={**quiz, "state": "answered"}, client_message_id="answer:q1",
                         require_write=True)  # gateway.task_decision's row
    assert time_of(root, room) == PAST("12:40")
    message_bus.send_with_budget(room, "Remember the release", ts="2099-01-01T00:00:00+00:00", role="system",
                                 system_type="reminder")
    assert time_of(root, room) == "2099-01-01T00:00:00+00:00"


def test_a_photo_without_words_and_a_late_answer(bus):
    root, room = bus.root, registry.create_project(bus.root, "beta", name="Beta")["chat_id"]
    dated(root)
    bus.bridge.send_photo(room, b"\x89PNG\r\n\x1a\n" + b"0" * 32, task_id="t1")
    photo = time_of(root, room)
    assert photo, "a delivered photo dates its room"
    message_bus.send_with_budget(room, "Late answer", ts=PAST("00:01"), task_id="t1")  # delivered late, written earlier
    assert time_of(root, room) == photo  # times only rise: an older event changes nothing


def test_a_roots_final_dates_its_project_and_its_done_card_does_not(bus):
    from ouroboros.project_dialogue import append_canonical_task_summary
    from ouroboros.terminal_projection import _project_row
    from supervisor.terminal_delivery import project_terminal_result_event

    root, room = bus.root, registry.create_project(bus.root, "gamma", name="Gamma")["chat_id"]
    dated(root)

    def deliver(task_id, origin, text, ts):
        """``events_chat_delivery._send_message``: the event's meta and its final id into the send seam."""
        event = project_terminal_result_event(root, {"id": task_id, "chat_id": room}, task_id, result_text=text,
                                              terminal_origin=origin, base_event={"chat_id": room, "text": text})
        meta = {**(event.get("progress_meta") or {}), "delivery_id": event["delivery_id"]}
        message_bus.send_with_budget(room, event["text"], ts=ts, task_id=task_id, role=str(event.get("role") or ""),
                                     system_type=str(event.get("system_type") or ""), progress_meta=meta,
                                     require_write=True)
        return event

    assert deliver("r1", "model_final", "Shipped", T("12:00"))["delivery_id"].startswith("final:r1:")
    assert time_of(root, room) == T("12:00")
    salvage = deliver("r2", "host_salvage", "partial output", T("12:05"))
    assert (salvage["role"], salvage["system_type"]) == ("system", "terminal_incident")
    assert time_of(root, room) == T("12:05")
    notice = deliver("r3", "host_notice", "The host ended this work", T("12:10"))
    assert notice["role"] == "system" and not notice.get("system_type")
    assert time_of(root, room) == T("12:10")
    # The Done card that follows a final is the work's summary row, never a second message.
    summary = _project_row("r1", {"task_id": "r1", "status": "completed", "chat_id": room, "result": "Shipped"},
                           {"ts": T("13:00"), "chat_id": room}, {"chat_id": room})
    assert summary["type"] == "task_summary" and summary["summary_kind"] == "terminal_root_projection"
    assert append_canonical_task_summary(root, {**summary, "ts": T("13:00")})
    assert time_of(root, room) == T("12:10")


def test_a_message_shown_in_a_project_dates_it_there_live_and_in_history(bus):
    from ouroboros.chat_references import reference_from_row

    root = bus.root
    alpha = registry.create_project(root, "alpha", name="Alpha")["chat_id"]
    registry.bind_task_to_project(root, "work", "alpha", alpha, origin={"absent": "system"})
    dated(root)
    target = message_bus.send_with_budget(alpha, "A finding", ts=T("09:00"), task_id="work")
    assert target and time_of(root, alpha) == T("09:00")
    stored = next(entry.row for entry in ds.iter_probes(root, "chat", [("chat_id", alpha)], newest_first=True))
    # The owner's direct Reply in Main to that message, and the work's own notice to Main: both shown in Alpha.
    message_bus.log_chat("in", 1, 7, "Good, go on", ts=T("09:30"), message_meta={"reply_to": reference_from_row(stored)})
    assert time_of(root, alpha) == T("09:30") and time_of(root, 1) == T("09:30")
    message_bus.send_with_budget(1, "Heads-up from Alpha", ts=T("09:45"), task_id="work", system_type="main_notice")
    assert time_of(root, alpha) == T("09:45")
    live = room_messages.read(root)[0]
    forget_dating(root)
    dated(root)
    assert room_messages.read(root)[0][alpha] == live[alpha]  # the history pass reads the same membership


def test_a_binding_dates_its_project_from_its_origin_and_earlier_rows(bus):
    from ouroboros.project_dialogue import build_owner_message_ref

    root = bus.root
    room = registry.create_project(root, "delta", name="Delta")["chat_id"]
    dated(root)
    asked = message_bus.log_chat("in", 1, 7, "Do it in Delta", ts=T("08:00"), client_message_id="m1")
    message_bus.send_with_budget(1, "On it", ts=T("08:05"), task_id="late")  # its task spoke in Main first
    assert time_of(root, room) == ""
    ref = build_owner_message_ref(chat_id=1, client_message_id="m1", text=asked["text"], ts=asked["ts"])
    registry.bind_task_to_project(root, "late", "delta", room, origin={"ref": ref, "text": asked["text"]})
    assert time_of(root, room) == T("08:05")
    registry.bind_task_to_project(root, "fresh", "delta", room, origin={"ref": ref, "text": asked["text"]})
    assert time_of(root, room) == T("08:05")  # the origin alone is older than what the room already shows


def test_history_is_dated_once_and_a_closure_no_longer_lifts_a_room(bus):
    root = bus.root
    jeff = registry.create_project(root, "jeff", name="Jeff")["chat_id"]
    other = registry.create_project(root, "other", name="Other")["chat_id"]
    message_bus.send_with_budget(jeff, "Interview notes", ts=T("06:00"), task_id="j")
    message_bus.send_with_budget(other, "Fresh result", ts=T("15:00"), task_id="o")
    message_bus.send_with_budget(jeff, "Ouroboros closed this project.", ts=T("18:00"), role="system",
                                 system_type="project_closure")  # today's memory cleanup
    before = (room_facts(root, jeff), ds.counts(root))
    forget_dating(root)  # an older body wrote all of it
    assert room_messages.read(root) == (None, None)  # pending, said so, never guessed
    pending = registry.projects_summary(root, by_message=True, limit=None)
    assert [row["id"] for row in pending] == ["jeff", "other"] and "last_message_at" not in pending[0]
    dated(root)
    assert time_of(root, jeff) == T("06:00") and time_of(root, other) == T("15:00")
    assert (room_facts(root, jeff), ds.counts(root)) == before  # rows, revision, cursor and activity kept
    listed = registry.projects_summary(root, by_message=True, limit=None)
    assert [row["id"] for row in listed] == ["other", "jeff"]
    assert all(row["last_active_at"] for row in listed) and listed[1]["last_message_at"] >= T("06:00")


def test_an_archive_import_dates_its_rooms_once(tmp_path):
    from ouroboros import dialogue_import
    from tests._dialogue import seed

    room = registry.create_project(tmp_path, "zeta", name="Zeta")["chat_id"]
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": [
        {"ts": T("05:00"), "direction": "in", "chat_id": room, "text": "archived question"},
        {"ts": T("05:30"), "direction": "system", "role": "system", "type": "project_closure", "chat_id": room,
         "text": "closed"}]})
    dialogue_import.cutover(tmp_path)
    dialogue_import.run_dialogue_import(tmp_path)
    dated(tmp_path)
    assert time_of(tmp_path, room) == T("05:00")
    with ds.transaction(tmp_path, write=True) as conn:  # a replayed import adds nothing
        room_messages.note(conn, [(room, T("05:00"))])
    assert time_of(tmp_path, room) == T("05:00")


@pytest.mark.parametrize("failed_batch", [False, True])
def test_import_places_notices_by_page_without_walking_ordinary_speakers(tmp_path, monkeypatch, failed_batch):
    from ouroboros import dialogue_import, store
    from tests._dialogue import seed
    from tests._store_shared import seed_result

    room = registry.create_project(tmp_path, "notices", name="Notices")["chat_id"]
    notices = [f"notice-{i}" for i in range(8)]
    replies = [f"reply-{i}" for i in range(8)]
    for tid in [*notices, *replies, "ordinary"]:
        seed_result(tmp_path, tid, {"chat_id": room, "status": "running", "delegation_role": "root"})
    rows = [{"ts": T(f"09:0{i}"), "direction": "out", "type": "main_notice", "chat_id": 1,
             "task_id": tid, "text": tid} for i, tid in enumerate(notices)]
    rows.append({"ts": T("08:00"), "direction": "out", "chat_id": room, "task_id": "ordinary", "text": "Hi"})
    for i, tid in enumerate(replies):
        ref = {"work_task_id": tid} if i % 2 else {"target_home": "work", "task_id": tid}
        if i == 0:
            ref = {"address": f"task:{tid}"}  # a card saved before the target_home stamp
        rows.append({"ts": T(f"10:0{i}"), "direction": "out", "chat_id": room, "task_id": tid, "text": tid})
        rows.append({"ts": T(f"11:0{i}"), "direction": "in", "chat_id": 1, "reply_to": ref, "text": "Reply"})
    for flag in ({"unresolved": True}, {"telegram_room_chat_id": 0}):
        rows.append({"ts": T("12:00"), "direction": "in", "chat_id": 1,
                     "reply_to": {"work_task_id": "ordinary", **flag}, "text": "Fixed"})
    seed(tmp_path, archives={"chat_20261001T000000.jsonl": rows})
    reads, read = [], registry._read_lineage

    def capture(root, ids, **kwargs):
        reads.append(set(ids))
        if failed_batch and len(reads) == 1:
            raise store.StoreError("batch unavailable")
        return read(root, ids, **kwargs)

    monkeypatch.setattr(registry, "_read_lineage", capture)
    dialogue_import.run_dialogue_import(tmp_path)
    assert reads[0] == set(notices + replies)
    assert reads[1:] == ([{tid} for tid in notices + replies] if failed_batch else [])
    with ds.transaction(tmp_path, write=False) as conn:
        assert conn.execute("SELECT at FROM room_messages WHERE chat_id=?", (room,)).fetchone()[0] == T("11:07")


def test_the_feed_and_the_complete_list_take_the_newest_message_beyond_fifty_technical_rooms(bus):
    """Opus o1: fifty-five rooms made technically newer after a room's real message never push it out."""
    root = bus.root
    noisy = [registry.create_project(root, f"noisy-{index:02d}", name=f"Noisy {index}") for index in range(55)]
    useful = registry.create_project(root, "useful", name="Useful")["chat_id"]
    message_bus.send_with_budget(useful, "A real answer", task_id="u")
    for index, project in enumerate(noisy):  # then housekeeping, progress and registry touches everywhere else
        if index % 3 == 0:
            message_bus.send_with_budget(project["chat_id"], "closed", role="system", system_type="project_closure")
        elif index % 3 == 1:
            message_bus.send_with_budget(project["chat_id"], "tick", task_id=f"n{index}", is_progress=True)
        registry.touch_project(root, project["id"])  # journal, digest, binding
    technical = registry.projects_summary(root, include_pinned=True)  # the agent's list keeps its activity order
    assert len(technical) == 50 and "useful" not in [row["id"] for row in technical]
    assert "last_message_at" not in technical[0]
    forget_dating(root)
    dated(root)
    feed = registry.projects_summary(root, include_pinned=True, by_message=True)
    assert feed[0]["id"] == "useful" and len(feed) == 50
    everything = registry.projects_summary(root, by_message=True, limit=None)
    assert everything[0]["id"] == "useful" and everything[0]["last_message_at"] > max(
        str(project["created_at"]) for project in noisy)
    assert [row["last_message_at"] for row in everything[1:]] == sorted(
        (str(project["created_at"]) for project in noisy), reverse=True)  # no message: their creation


def test_the_state_says_when_the_order_moved(bus):
    from ouroboros.gateway.state_publication import _dialogue_revision

    root = bus.root
    room = registry.create_project(root, "eta", name="Eta")["chat_id"]
    message_bus.send_with_budget(room, "Answer", ts=T("10:00"), task_id="e")
    forget_dating(root)
    before = _dialogue_revision(str(root))
    dated(root)  # the pass changes no room fact but the times: the publication key still moves
    assert _dialogue_revision(str(root)) != before
    assert json.dumps(room_messages.read(root)[1]) != "null"


# ---- the parent's counterexamples of 2026-11-07 (each failed on the first candidate) ----------------------------

def test_a_late_written_older_notice_never_hides_a_newer_one_on_binding_or_in_history(bus):
    """H1: the last row written is not the newest event: a binding and the history pass take the newest time."""
    root = bus.root
    room = registry.create_project(root, "theta", name="Theta")["chat_id"]
    dated(root)
    message_bus.send_with_budget(1, "Newer notice", ts=PAST("10:00"), task_id="w", system_type="main_notice")
    message_bus.send_with_budget(1, "Older notice, delivered late", ts=PAST("09:00"), task_id="w",
                                 system_type="main_notice")
    registry.bind_task_to_project(root, "w", "theta", room, origin={"absent": "system"})
    assert time_of(root, room) == PAST("10:00")
    forget_dating(root)
    dated(root)
    assert time_of(root, room) == PAST("10:00")


def test_a_reply_whose_rooms_the_appearance_job_derives_later_dates_its_project(bus, monkeypatch):
    """H2: a row written while the room rule could not be read joins its Project through the appearance job,
    which dates that Project too (the history pass already ran)."""
    from ouroboros import room_appearances
    from ouroboros.chat_references import reference_from_row

    root = bus.root
    alpha = registry.create_project(root, "alpha", name="Alpha")["chat_id"]
    registry.bind_task_to_project(root, "work", "alpha", alpha, origin={"absent": "system"})
    dated(root)
    message_bus.send_with_budget(alpha, "A finding", ts=PAST("09:00"), task_id="work")
    stored = next(entry.row for entry in ds.iter_probes(root, "chat", [("chat_id", alpha)], newest_first=True))
    rule = room_appearances._rule

    def unreadable(_root):
        raise OSError("the registry is being replaced")

    monkeypatch.setattr(room_appearances, "_rule", unreadable)
    message_bus.log_chat("in", 1, 7, "Go on", ts=PAST("09:30"), message_meta={"reply_to": reference_from_row(stored)})
    monkeypatch.setattr(room_appearances, "_rule", rule)
    assert time_of(root, alpha) == PAST("09:00")  # shown nowhere yet: its keys are the job's
    room_appearances.run(root, lambda: False)
    assert time_of(root, alpha) == PAST("09:30")


def test_a_room_registered_after_its_messages_keeps_its_last_message_time(bus):
    """H4: a registry row (re)made today does not make its old room new: creation stands in only without a message."""
    root = bus.root
    room = registry.project_chat_id("old")
    message_bus.send_with_budget(room, "Long ago", ts=PAST("08:00"), task_id="o")
    registry.create_project(root, "old", name="Old")  # as reconcile rebuilds a lost row: created now
    fresh = registry.create_project(root, "fresh", name="Fresh")
    dated(root)
    listed = {row["id"]: row for row in registry.projects_summary(root, by_message=True, limit=None)}
    assert listed["old"]["last_message_at"] == PAST("08:00")
    assert listed["fresh"]["last_message_at"] == fresh["created_at"]
    assert [row["id"] for row in registry.projects_summary(root, by_message=True, limit=None)][:2] == ["fresh", "old"]


def test_a_first_message_in_its_rooms_creation_second_moves_the_list_and_says_so(bus):
    """The list's time and what it is travel as one pair (owner 28.11, T3; the implementation council's finding): a
    room whose first message is stamped in its creation's very second keeps its time, yet its row now says it is a
    message, and the public revision an open browse reads moves with it, so a row beyond the feed takes the new words
    with no history read. An undated history names neither."""
    root = bus.root
    project = registry.create_project(root, "zeta", name="Zeta")
    created, room = str(project["created_at"]), project["chat_id"]
    rows = lambda: {row["id"]: row for row in registry.projects_summary(root, by_message=True, limit=None)}  # noqa: E731
    assert not {"last_message_at", "last_message_source"} & set(rows()["zeta"]), "undated: neither, never a guess"
    dated(root)
    listable = registry.list_sidebar_projects(root, require_readable=True)
    assert (rows()["zeta"]["last_message_at"], rows()["zeta"]["last_message_source"]) == (created, "created")
    assert room_messages.dated(project, {}) == (created, "created")
    before = room_messages.project_revision(root, listable)
    message_bus.send_with_budget(room, "First words", ts=created, task_id="z")  # in its creation's second
    assert time_of(root, room) == created
    assert (rows()["zeta"]["last_message_at"], rows()["zeta"]["last_message_source"]) == (created, "message")
    assert room_messages.project_revision(root, listable) != before, "the same time, another fact: a browse reads again"
    # Every reader of the row carries the pair whole: the feed, the complete list and an addressed row.
    feed = {row["id"]: row for row in registry.projects_summary(root, include_pinned=True, by_message=True)}
    addressed = registry.projects_summary(root, project_id="zeta", by_message=True)[0]
    for row in (feed["zeta"], addressed):
        assert (row["last_message_at"], row["last_message_source"]) == (created, "message")
    # Order is unchanged by the fact: a later message is newer, a room without one keeps its creation's place.
    other = registry.create_project(root, "theta", name="Theta")
    assert [row["id"] for row in registry.projects_summary(root, by_message=True, limit=None)][:2] == ["theta", "zeta"]
    assert rows()["theta"]["last_message_source"] == "created" and rows()["theta"]["last_message_at"] == other["created_at"]


@contextlib.contextmanager
def busy_store_and_job_row(monkeypatch):
    """Neither the dialogue store (without waiting) nor the job row can be written meanwhile."""
    from ouroboros import maintenance_jobs

    real_transaction, real_record = ds.transaction, maintenance_jobs.record

    def busy_store(root_, *, write, wait_sec=ds.WAIT_SEC, existing_only=False, strict_legacy=False):
        if write and wait_sec == 0:
            raise ds.StoreBusy("held")
        return real_transaction(root_, write=write, wait_sec=wait_sec, existing_only=existing_only,
                                strict_legacy=strict_legacy)

    def busy_job(*_args, **_kwargs):
        raise ds.StoreBusy("held")

    monkeypatch.setattr(ds, "transaction", busy_store)
    monkeypatch.setattr(maintenance_jobs, "record", busy_job)
    try:
        yield
    finally:
        monkeypatch.setattr(ds, "transaction", real_transaction)
        monkeypatch.setattr(maintenance_jobs, "record", real_record)


def test_a_binding_neither_store_could_take_is_dated_by_the_job(bus, monkeypatch):
    """H5 through the real admission chain: on a quiet store the server's own look (``maintenance.due``, not the
    child's) finds the job owed after a busy binding, and the job dates the room with no new
    message; the debt is the bindings file the store has not covered, no journal."""
    from ouroboros import maintenance

    root = bus.root
    room = registry.create_project(root, "eps", name="Eps")["chat_id"]
    dated(root)
    message_bus.send_with_budget(1, "Earlier words", ts=PAST("07:00"), task_id="busy")
    assert room_messages.JOB not in maintenance.due(root)
    with busy_store_and_job_row(monkeypatch):
        registry.bind_task_to_project(root, "busy", "eps", room, origin={"absent": "system"})
    assert time_of(root, room) == ""
    assert room_messages.JOB in maintenance.due(root)  # what MaintenanceChild._run spawns on
    maintenance.run_job(root, room_messages.JOB)
    assert time_of(root, room) == PAST("07:00")
    assert room_messages.JOB not in maintenance.due(root)


def refless_binding_with_a_newer_origin(root, name):
    """A Project dated by its own 06:00 words, holding a ref-less binding; the owner's 08:00 message in Main started
    that task, its ref as ingress captures it (``build_owner_message_ref``). Returns the room, the origin, the time."""
    from ouroboros.project_dialogue import build_owner_message_ref

    room = registry.create_project(root, name, name=name.title())["chat_id"]
    message_bus.send_with_budget(room, "Older words here", ts=PAST("06:00"), task_id="old")
    registry.bind_task_to_project(root, "late", name, room, origin={"absent": "system"})
    asked = message_bus.log_chat("in", 1, 7, f"Do it in {name}", ts=PAST("08:00"), client_message_id=f"m-{name}")
    dated(root)
    ref = build_owner_message_ref(chat_id=1, client_message_id=f"m-{name}", text=asked["text"], ts=asked["ts"])
    return room, {"ref": ref, "text": asked["text"]}, registry.project_task_bindings(root)["late"]["bound_at"]


def test_an_origin_a_ref_less_binding_gains_dates_its_project_at_once(bus):
    """The supported enrichment (a ref-less binding re-bound with its owner ref) makes a newer origin the room's:
    that save dates the room at once and moves the witness from exactly its own start; the binding keeps its time."""
    from ouroboros import maintenance

    root = bus.root
    room, origin, bound_at = refless_binding_with_a_newer_origin(root, "iota")
    assert time_of(root, room) == PAST("06:00")
    registry.bind_task_to_project(root, "late", "iota", room, origin=origin)
    binding = registry.project_task_bindings(root)["late"]
    assert binding["source_ref"] == origin["ref"] and binding["bound_at"] == bound_at
    assert time_of(root, room) == PAST("08:00")
    assert room_messages.JOB not in maintenance.due(root)


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("inner", [None, "late", "another"])
def test_enrichment_uses_the_registered_room_and_the_table_key(bus, numeric, inner):
    from ouroboros.owner_relay import owner_row_source
    from tests._bindings import load_bindings, save_bindings

    root = bus.root
    room = registry.create_project(root, "home")["chat_id"]
    former = registry.create_project(root, "other")["chat_id"]
    old = {"project_id": "home", "project_chat_id": former if numeric else str(former), "origin_absent": "system"}
    if inner is not None:
        old["task_id"] = inner
    save_bindings(root, {"bindings": {"late": old}})
    opening = {"direction": "in", "chat_id": 1, "ts": PAST("08:00"), "text": "Start", "client_message_id": "m"}
    ds.append(root, "chat", opening, appearances=[])
    ref, text = owner_row_source(opening)
    dated(root)
    # A string is enough to place the opening, never a reason to move the task's speech.
    ds.append(root, "chat", {"direction": "out", "chat_id": 1, "ts": PAST("09:00"), "text": "Line",
                             "task_id": "late"}, appearances=[])
    row = registry.bind_task_to_project(root, "late", "home", room, origin={"ref": ref, "text": text})
    assert row == load_bindings(root)["bindings"]["late"] and row.get("task_id") == inner
    assert row["project_chat_id"] == old["project_chat_id"]
    assert time_of(root, room) == room_messages.newest(root, room) == PAST("09:00" if numeric else "08:00")
    assert not time_of(root, former)
    assert ds.meta(root, room_messages.BINDINGS_KEY) == room_messages.bindings_witness(root)


def test_partial_opening_cannot_certify_a_miss_during_import(bus, monkeypatch):
    root = bus.root
    room, origin, _ = refless_binding_with_a_newer_origin(root, "home")
    origin["ref"].pop("row_sha256", None)
    start = ds.meta(root, room_messages.BINDINGS_KEY)
    # A pending archive can hide an otherwise resolvable partial address. Finish just after the last miss.
    from ouroboros import project_dialogue

    lookup = project_dialogue.project_origin_rows
    with ds.transaction(root, write=True) as conn:
        conn.execute("INSERT INTO import_ledger (stream,name,base,size,state) VALUES ('chat','held',0,1,'pending')")

    def finish(*args, **kw):
        result = lookup(*args, **kw)
        with ds.transaction(root, write=True) as conn:
            conn.execute("UPDATE import_ledger SET state='done' WHERE name='held'")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(project_dialogue, "project_origin_rows", finish)
        registry.bind_task_to_project(root, "late", "home", room, origin=origin)
    assert ds.range_coverage(root, "chat")["imported"]
    assert ds.meta(root, room_messages.BINDINGS_KEY) == start
    assert time_of(root, room) == PAST("06:00")
    dated(root)
    assert time_of(root, room) == PAST("08:00")


def test_an_origin_gained_while_the_store_is_busy_is_dated_by_the_job(bus, monkeypatch):
    """The same enrichment while neither the store nor the job row can be written at once: the server's own look
    finds the job owed and its entry point dates the room from that origin, with no other message."""
    from ouroboros import maintenance

    root = bus.root
    room, origin, bound_at = refless_binding_with_a_newer_origin(root, "kappa")
    with busy_store_and_job_row(monkeypatch):
        registry.bind_task_to_project(root, "late", "kappa", room, origin=origin)
    assert time_of(root, room) == PAST("06:00")
    assert room_messages.JOB in maintenance.due(root)
    maintenance.run_job(root, room_messages.JOB)
    assert time_of(root, room) == PAST("08:00")
    assert registry.project_task_bindings(root)["late"]["bound_at"] == bound_at
    assert room_messages.JOB not in maintenance.due(root)


def test_a_binding_that_dated_its_room_leaves_the_look_at_rest(bus):
    """The happy path spawns nothing: the binding moved the witness from exactly its own start."""
    from ouroboros import maintenance

    root = bus.root
    room = registry.create_project(root, "zeta2", name="Zeta")["chat_id"]
    dated(root)
    message_bus.send_with_budget(1, "Words before the binding", ts=PAST("06:30"), task_id="calm")
    registry.bind_task_to_project(root, "calm", "zeta2", room, origin={"absent": "system"})
    assert time_of(root, room) == PAST("06:30")
    assert room_messages.JOB not in maintenance.due(root)


@pytest.mark.parametrize("nested", [False, True], ids=["typed-lineage", "legacy-metadata"])
def test_legacy_child_words_are_card_content_but_deliveries_and_root_finals_count(tmp_path, nested):
    from ouroboros import dialogue_import
    from tests._dialogue import seed, rows
    from tests._store_shared import seed_result

    room = registry.create_project(tmp_path, "legacy", name="Legacy")["chat_id"]
    lineage = {"delegation_role": "subagent", "parent_task_id": "parent", "root_task_id": "parent"}
    seed_result(tmp_path, "child", {"chat_id": room, "status": "completed",
                                   **({"metadata": lineage} if nested else lineage)})
    seed(tmp_path, archives={"chat_20200101T000000.jsonl": [
        {"ts": PAST("06:00"), "chat_id": room, "direction": "out", "text": "Root answer"},
        {"ts": PAST("07:00"), "chat_id": room, "direction": "out", "task_id": "child", "type": "photo"},
        {"ts": PAST("08:00"), "chat_id": room, "direction": "out", "task_id": "child", "text": "Child final"}]})
    dialogue_import.run_dialogue_import(tmp_path)
    with ds.transaction(tmp_path, write=False) as conn:
        assert conn.execute("SELECT at FROM room_messages WHERE chat_id=?", (room,)).fetchone()[0] == PAST("07:00")
    original = rows(tmp_path), room_facts(tmp_path, room), ds.counts(tmp_path)
    # An installed earlier candidate may already have the bad maximum: update must lower it.
    with ds.transaction(tmp_path, write=True) as conn:
        room_messages.note(conn, [(room, PAST("08:00"))])
        ds._set_meta(conn, room_messages.GENERATION_KEY, 1)
    dated(tmp_path)
    assert time_of(tmp_path, room) == PAST("07:00")
    assert (rows(tmp_path), room_facts(tmp_path, room), ds.counts(tmp_path)) == original
    ds.append(tmp_path, "chat", {"ts": PAST("09:00"), "chat_id": room, "direction": "out",
                                 "task_id": "child", "text": "Another old-format child line"}, appearances=[])
    assert time_of(tmp_path, room) == PAST("07:00")
    ds.append(tmp_path, "chat", {"ts": PAST("10:00"), "chat_id": room, "direction": "system",
                                 "task_id": "parent", "delivery_id": "final:parent:done", "text": "Root end"}, appearances=[])
    assert time_of(tmp_path, room) == PAST("10:00")
    assert not room_messages.due(tmp_path, {}, {}, False)


@pytest.mark.parametrize("fields, child, dates", [
    pytest.param({}, False, True, id="a-roots-is-its-final"),
    pytest.param({"delegation_role": "subagent"}, False, False, id="a-childs-its-lineage-lent"),
    pytest.param({}, True, False, id="a-childs-its-lineage-recovered"),
    pytest.param({"delivery_id": "cancel:t:stop-1"}, False, False, id="a-stop-episodes"),
])
def test_a_stop_receipt_dates_its_room_only_as_a_roots_final(fields, child, dates):
    """The rule unread and history now share calls a Stop's receipt no card's content (it only names its task, #4549);
    the room's time stays as it was: a root's receipt is that root's final, a child's a receipt that counts nothing."""
    row = {"direction": "system", "type": "cancel_receipt", "task_id": "t", "text": "Stopped.", "chat_id": 5,
           "delivery_id": "final:t:0123456789abcdef", **fields}
    assert room_messages.counts(row, lambda _row: child) is dates


def test_legacy_role_classification_decodes_after_releasing_the_store(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from ouroboros import store, store_capture
    from tests._store_shared import seed_result

    seed_result(tmp_path, "legacy-speaker", {"chat_id": 7, "metadata": {"delegation_role": "subagent"}})
    real_open, real_decode = store.open_store, store_capture.Captured.tuples
    active, at_decode = [], []

    @contextmanager
    def observed_store(*args, **kwargs):
        with real_open(*args, **kwargs) as txn:
            active.append(txn)
            try:
                yield txn
            finally:
                active.pop()

    def decoded(captured):
        at_decode.append(len(active))
        return real_decode(captured)

    monkeypatch.setattr(store, "open_store", observed_store)
    monkeypatch.setattr(store_capture.Captured, "tuples", decoded)
    answer = {"direction": "out", "text": "Root answer", "chat_id": 7}
    child = {**answer, "text": "Child card", "task_id": "legacy-speaker"}
    assert room_messages.classified([answer, child], registry.RoomResolver(tmp_path, strict=True)) == [answer]
    assert at_decode and not any(at_decode)


def test_retained_origins_date_binding_and_history_without_a_dialogue_copy(bus):
    from ouroboros.gateway.history import _origin_fallback_rows
    from ouroboros.project_dialogue import build_owner_message_ref

    root, room = bus.root, registry.create_project(bus.root, "retained", name="Retained")["chat_id"]
    message_bus.send_with_budget(room, "Old reply", ts=PAST("06:00"))
    dated(root)
    text = "The retained request"
    ref = build_owner_message_ref(chat_id=1, client_message_id="gone", text=text, ts=PAST("08:00"))
    registry.bind_task_to_project(root, "retained", "retained", room,
                                  origin={"ref": ref, "text": text, "snapshot": {"projectable": True}})
    unknown = "Review the table legend"
    weak = build_owner_message_ref(chat_id=1, client_message_id="older", text=unknown, ts=PAST("09:00"))
    registry.bind_task_to_project(root, "older", "retained", room, origin={"ref": weak, "text": unknown})
    visible, omission = _origin_fallback_rows(root, room, [])
    assert visible["text"] == text and omission["system_type"] == "origin_omission" and unknown not in str(omission)
    assert registry.project_binding_for_task(root, "older")["source_text"] == unknown
    assert _origin_fallback_rows(root, room, [])[0]["ts"] == PAST("08:00")
    assert time_of(root, room) == PAST("08:00")
    forget_dating(root)
    dated(root)
    assert time_of(root, room) == PAST("08:00")


def test_reupdate_dates_old_body_appends_without_another_message(bus, monkeypatch):
    from ouroboros import maintenance, room_appearances
    from tests._dialogue import rows

    root, room = bus.root, registry.create_project(bus.root, "rollback", name="Rollback")["chat_id"]
    message_bus.send_with_budget(room, "Before rollback", ts=PAST("06:00"))
    dated(root)
    covered = ds.meta(root, room_messages.THROUGH_KEY)
    # The old store-aware writer still moves the appearance marks, but knows no dating coverage.
    with monkeypatch.context() as old:
        old.setattr(room_messages, "note", lambda *_: None)
        old.setattr(room_messages, "THROUGH_KEY", "unused-old-body-key")
        message_bus.send_with_budget(room, "During rollback", ts=PAST("08:00"))
        message_bus.send_with_budget(room, "Closed", ts=PAST("09:00"), role="system", system_type="project_closure")
    assert ds.meta(root, room_messages.THROUGH_KEY) == covered
    assert ds.meta(root, ds.APPEARANCES_MARK) == ds.stream_end(root, "chat")
    assert not room_appearances.owed(root)
    original = rows(root), room_facts(root, room), ds.counts(root)
    assert room_messages.JOB in maintenance.due(root)
    maintenance.run_job(root, room_messages.JOB)
    assert time_of(root, room) == PAST("08:00")
    assert (rows(root), room_facts(root, room), ds.counts(root)) == original
    assert room_messages.JOB not in maintenance.due(root)


def test_a_busy_lineage_read_defers_dating_without_losing_the_message(bus, monkeypatch):
    import pathlib
    import sqlite3

    from ouroboros import store
    from tests._dialogue import rows
    from tests._store_shared import seed_result

    root, room = bus.root, registry.create_project(bus.root, "busy-lineage", name="Busy")["chat_id"]
    dated(root)
    assert (covered := ds.meta(root, room_messages.THROUGH_KEY)) == ds.stream_end(root, "chat")
    for tid, extra in (("root-work", {}), ("legacy", {"delegation_role": "subagent"}),
                       ("meta-child", {"metadata": {"delegation_role": "subagent"}})):
        seed_result(root, tid, {"chat_id": room, "status": "running", **extra})
    target, real_conn, waits = store.store_path(root).resolve(), store.connection, []

    def busy_current(path, *args, **kwargs):
        if pathlib.Path(path).resolve() == target:
            waits.append(kwargs.get("wait_sec"))
            raise sqlite3.OperationalError("database is locked")
        return real_conn(path, *args, **kwargs)

    with monkeypatch.context() as held:
        held.setattr(store, "connection", busy_current)
        for stamp, tid, text in (("08:00", "root-work", "Root words"), ("09:00", "legacy", "Child words"),
                                 ("09:30", "meta-child", "Legacy child words")):
            ds.append(root, "chat", {"ts": PAST(stamp), "chat_id": room, "direction": "out",
                                     "task_id": tid, "text": text}, appearances=[])
        assert waits == [0, 0, 0]
        with pytest.raises(store.StoreBusy):
            child = {"direction": "out", "chat_id": room, "task_id": "legacy", "text": "Child words"}
            room_messages.classified([child], registry.RoomResolver(root, strict=True))
    assert ds.meta(root, room_messages.THROUGH_KEY) == covered < ds.stream_end(root, "chat")
    assert [row["text"] for row in rows(root)] == ["Root words", "Child words", "Legacy child words"]
    assert time_of(root, room) == ""
    dated(root)
    assert ds.meta(root, room_messages.THROUGH_KEY) == ds.stream_end(root, "chat")
    assert time_of(root, room) == PAST("08:00")


def test_classified_reads_only_task_roles_without_ancestors_bindings_or_chat_id(tmp_path, monkeypatch):
    from ouroboros import store
    from tests._bindings import _traced, break_bindings, save_bindings
    from tests._store_shared import seed_old_task, seed_result

    room = registry.create_project(tmp_path, "role-only", name="Role")["chat_id"]
    parent = {"parent_task_id": "bad-anc", "root_task_id": "bad-anc"}
    for tid, extra in (("warm-child", {"delegation_role": "subagent"}), ("untyped-root", {}),
                       ("meta-child", {"metadata": {"delegation_role": "subagent"}})):
        seed_result(tmp_path, tid, {"chat_id": room, "status": "running", **parent, **extra})
    with store.open_store(tmp_path, write=True) as txn:
        for tid, role in (("bad-anc", None), ("typed-child", "subagent"), ("typed-root", "root")):
            seed_old_task(txn, tid, **({} if role is None else {"delegation_role": role, **parent}))
            txn.conn.execute("UPDATE task_bodies SET body='not-json' WHERE task_id=?", (tid,))
    binding = {"task_id": "bad-anc", "project_id": "role-only", "project_chat_id": room}
    save_bindings(tmp_path, {"bindings": {"bad-anc": binding}})
    assert registry.RoomResolver(tmp_path).lineage("warm-child")["delegation_role"] == "subagent"
    break_bindings(tmp_path)

    def out(tid):
        return {"direction": "out", "chat_id": room, "task_id": tid, "text": tid}

    def stop(tid):
        return {**out(tid), "direction": "system", "type": "cancel_receipt", "delivery_id": f"final:{tid}:done"}

    relay = {"direction": "out", "type": "relay_reply", "chat_id": room, "task_id": "meta-child", "text": "Relay"}
    typed = [out("typed-root"), out("typed-child"), out("warm-child"), stop("typed-root"), stop("typed-child"), relay]
    mixed = [out("untyped-root"), out("meta-child"), stop("untyped-root"), stop("meta-child")]
    forbidden = ("parent_task_id", "root_task_id", "chat_id", "task_bindings", "binding_texts",
                 "task_binding_keys", "bindings_")
    seen = _traced(monkeypatch)
    monkeypatch.setattr(registry.RoomResolver, "warm", lambda *_a, **_k: pytest.fail("classified called warm"))
    assert room_messages.classified([relay], registry.RoomResolver(tmp_path, strict=True)) == [relay] and not seen
    for batch, expected, needs_legacy in ((typed, [typed[0], typed[3], relay], False), (mixed, [mixed[0], mixed[2]], True)):
        shared = registry.RoomResolver(tmp_path, strict=True)
        for rooms in (shared, shared, registry.RoomResolver(tmp_path, strict=True)):
            seen.clear()
            assert room_messages.classified(batch, rooms) == expected
            queries = "\n".join(seen).lower()
            assert all(name not in queries for name in forbidden)
            assert "tasks" in queries and "delegation_role" in queries
            assert ("task_bodies" in queries) == needs_legacy
    with pytest.raises(store.StoreError):
        room_messages.classified([out("bad-anc")], registry.RoomResolver(tmp_path, strict=True))


def test_place_delivery_needs_a_role_but_no_placement_walk(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from tests._store_shared import seed_result

    seed_result(tmp_path, "delivered", {"status": "running", "delegation_role": "root", "parent_task_id": "ancestor"})
    entry = SimpleNamespace(row={"direction": "out", "type": "presence_delivery", "task_id": "delivered",
                                 "chat_id": 123, "text": "Sent", "ts": T("12:00")})
    monkeypatch.setattr(registry.RoomResolver, "warm", lambda *_: pytest.fail("place walked work ancestry"))
    assert room_messages.shown([entry], {123}, registry.RoomResolver(tmp_path, strict=True)) == [(123, T("12:00"))]


def test_classification_cost_after_analyze_is_driven_by_speakers(tmp_path, monkeypatch):
    from ouroboros import store
    from tests._bindings import _traced
    from tests._store_shared import seed_old_task

    batch = [{"direction": "out", "text": "words", "task_id": f"speaker-{i}"} for i in range(32)]
    with store.open_store(tmp_path, write=True) as txn:
        for i, row in enumerate(batch):
            role = {"delegation_role": "subagent" if i % 2 else "root"}
            seed_old_task(txn, row["task_id"], **(role if i % 4 < 2 else {"metadata": role}))
    costs = []
    for count in (10, 2000):
        with store.open_store(tmp_path, write=True) as txn:
            for i in range(count):
                seed_old_task(txn, f"other-{i}")
            txn.conn.execute("ANALYZE")
        with monkeypatch.context() as trace:
            steps = []
            _traced(trace, steps=steps)
            assert room_messages.classified(batch, registry.RoomResolver(tmp_path, strict=True)) == batch[::2]
            costs.append(len(steps))
    assert 0 < costs[1] <= 2 * costs[0], costs


def test_classified_batches_padded_and_nul_task_ids_without_truncation(tmp_path, monkeypatch):
    from tests._bindings import _traced
    from tests._store_shared import seed_result

    sub, meta_sub = {"delegation_role": "subagent"}, {"metadata": {"delegation_role": "subagent"}}
    root = {"delegation_role": "root"}
    for tid, extra in (("pfx", root), ("pfx\x00child", sub), ("pfx\x00mixed", root), (" pfx\x00mixed ", meta_sub),
                       (" raw", {}), ("raw\x00child", {}), (" raw\x00child ", meta_sub), ("strip\x00only", meta_sub),
                       (" raw\x00typed ", sub), ("pad-39", sub), ("z-typed-tail", sub), ("z-legacy-tail", meta_sub)):
        seed_result(tmp_path, tid, {"chat_id": 7, "status": "running", **extra})

    def row(tid):
        return {"direction": "out", "chat_id": 7, "task_id": tid, "text": tid}

    special = [row(tid) for tid in (" pfx ", " pfx\x00child ", " pfx\x00mixed ", " raw\x00child ", "raw\x00child",
                                    " strip\x00only ", " raw\x00typed ")]
    batch = [*special, *(row(f"batch-{i:04d}") for i in range(1000)), *(row(f" pad-{i:02d} ") for i in range(40)),
             row("z-typed-tail"), row("z-legacy-tail")]
    hidden = {" pfx\x00child ", " raw\x00child ", " pad-39 ", "z-typed-tail", "z-legacy-tail"}
    expected = [entry for entry in batch if entry["task_id"] not in hidden]
    seen = _traced(monkeypatch)
    assert room_messages.classified(batch, registry.RoomResolver(tmp_path, strict=True)) == expected
    assert 2 <= len([sql for sql in seen if "from meta" not in sql.lower()]) <= 24
    assert room_messages.classified(special, registry.RoomResolver(tmp_path, strict=True)) == expected[:5]


def test_binding_delta_includes_descendant_deliveries_and_replies_to_their_work(bus):
    from ouroboros.room_appearances import write_facts
    from tests._store_shared import seed_result

    root, room = bus.root, registry.create_project(bus.root, "tree", name="Tree")["chat_id"]
    seed_result(root, "child", {"delegation_role": "subagent", "parent_task_id": "tree", "root_task_id": "tree"})
    ds.append(root, "chat", {"chat_id": 1, "ts": PAST("07:00"), "direction": "out", "type": "photo",
                             "task_id": "child"}, appearances=[])
    reply = {"chat_id": 1, "ts": PAST("08:00"), "direction": "in", "text": "Owner reply",
             "reply_to": {"address": "task:child", "task_id": "child", "target_home": "work"}}
    keys, shown = write_facts(root, reply)
    ds.append(root, "chat", reply, appearances=keys, shown_in=shown)
    ds.append(root, "chat", {"chat_id": 1, "ts": PAST("09:00"), "direction": "out",
                             "task_id": "child", "text": "Child final"}, appearances=[])
    dated(root)
    assert time_of(root, room) == ""
    registry.bind_task_to_project(root, "tree", "tree", room, origin={"absent": "system"})
    assert time_of(root, room) == PAST("08:00")
    assert room_messages.newest(root, room) == PAST("08:00")


@pytest.mark.parametrize("fault", ["epoch", "rollback", "import", "queue"])
@pytest.mark.parametrize("empty", [False, True])
def test_an_unconfirmed_binding_never_advances_the_witness(bus, monkeypatch, fault, empty):
    from ouroboros import store, store_bindings as sb

    root = bus.root
    room = registry.create_project(root, "home")["chat_id"]
    if not empty:
        message_bus.send_with_budget(1, "Earlier words", ts=PAST("07:00"), task_id="move")
    registry.bind_task_to_project(root, "first", "home", room, origin={"absent": "system"})
    dated(root)
    start = ds.meta(root, room_messages.BINDINGS_KEY)
    saved = []
    with monkeypatch.context() as hold:
        hold.setattr(room_messages, "bound", lambda *args: saved.append(args))
        registry.bind_task_to_project(root, "move", "home", room, origin={"absent": "system"})
    if fault == "queue":
        probes = []
        with sb.read_before(root), monkeypatch.context() as locked:
            locked.setattr(ds, "present", lambda *_: probes.append(True))
            room_messages.bound(*saved[0])
        assert not probes
    else:
        with store.open_store(root, write=True) as txn:
            txn.set_meta(*{"epoch": (sb.EPOCH, "replacement"), "rollback": (sb.SEQ, start[1]),
                           "import": (sb.IMPORT, {"state": "owed"})}[fault])
        room_messages.bound(*saved[0])
    assert not time_of(root, room) and ds.meta(root, room_messages.BINDINGS_KEY) == start


@pytest.mark.parametrize("damage", ["needed", "older", "unrelated", "null"])
def test_only_a_broken_binding_the_walk_needs_can_defer_a_date(bus, damage):
    from ouroboros import store, store_bindings
    from tests._bindings import save_bindings

    root = bus.root
    room = registry.create_project(root, "home")["chat_id"]
    save_bindings(root, {"bindings": {"other": None}})
    rows = [("move", "07:00")]
    if damage != "unrelated":
        rows.append(("other", "06:00" if damage == "older" else "08:00"))
    for task, hour in rows:
        ds.append(root, "chat", {"chat_id": 1, "direction": "out", "type": "photo", "task_id": task,
                                 "root_task_id": "move", "ts": PAST(hour)}, appearances=[])
    dated(root)
    start = ds.meta(root, room_messages.BINDINGS_KEY)
    if damage != "null":
        with store.open_store(root, write=True) as txn:
            txn.conn.execute("UPDATE task_bindings SET facts='{' WHERE task_id='other'")
        store_bindings.forget(root)
    with store_bindings.one_read():
        registry.bind_task_to_project(root, "move", "home", room, origin={"absent": "system"})
    end = room_messages.bindings_witness(root)
    assert end != start
    assert ds.meta(root, room_messages.BINDINGS_KEY) == (start if damage == "needed" else end)
    assert time_of(root, room) == {"needed": "", "null": PAST("08:00")}.get(damage, PAST("07:00"))


@pytest.mark.parametrize("when", ["next_page", "before_publication"])
def test_dating_a_moved_tree_does_not_mix_pages_across_binding_revisions(bus, monkeypatch, when):
    """The only complete answers are 06:00 before both moves or 10:00 after the first one."""
    from ouroboros import project_routing_reads as reads
    from tests._store_shared import seed_result

    root = bus.root
    home = registry.create_project(root, "home")["chat_id"]
    other = registry.create_project(root, "other")["chat_id"]
    origin = {"absent": "system"}
    for child, parent in [("middle", "root"), ("older", "middle"), ("newer", "middle")]:
        seed_result(root, child, {"parent_task_id": parent, "root_task_id": "root", "delegation_role": "subagent"})
    registry.bind_task_to_project(root, "middle", "other", other, origin=origin)
    for task, hour in [("root", "06:00"), ("older", "09:00")] + [("newer", "10:00")] * room_messages._PAGE:
        ds.append(root, "chat", {"chat_id": 1, "ts": PAST(hour), "direction": "out", "type": "photo",
                                  "task_id": task}, appearances=[])
    dated(root)
    assert not time_of(root, home)
    initial = room_messages.bindings_witness(root)
    seen, decoded = [], []
    real, decode, newest = ds.rows_at, reads.decode_facts, room_messages.newest

    def move():
        with monkeypatch.context() as delayed:
            delayed.setattr(room_messages, "bound", lambda *_: None)
            for task in ("newer", "older"):
                registry.bind_task_to_project(root, task, "home", home, origin=origin)

    def counted(raw):
        row = decode(raw)
        decoded.append(row["task_id"])
        return row

    def read(*args, **kw):
        batch = real(*args, **kw)
        seen.append(len(batch))
        if when == "next_page" and len(seen) == 2:
            move()
        return batch

    def last(*args, **kw):
        at = newest(*args, **kw)
        if when == "before_publication":
            move()
        return at

    with monkeypatch.context() as during:
        during.setattr(ds, "rows_at", read)
        during.setattr(reads, "decode_facts", counted)
        during.setattr(room_messages, "newest", last)
        registry.bind_task_to_project(root, "root", "home", home, origin=origin)
    assert seen == [room_messages._PAGE, 2]
    assert decoded.count("middle") == 1
    assert room_messages.bindings_witness(root) == [initial[0], initial[1] + 3]
    assert not time_of(root, home)
    assert ds.meta(root, room_messages.BINDINGS_KEY) == initial
    dated(root)
    assert time_of(root, home) == PAST("10:00")


@pytest.mark.parametrize("collisions", [1, 2])
def test_history_pass_retries_one_colliding_room_and_keeps_its_progress(bus, monkeypatch, collisions):
    from ouroboros import maintenance_jobs

    root = bus.root
    chats = sorted(registry.create_project(root, f"resume-{n}", name=f"Resume {n}")["chat_id"] for n in range(3))
    for chat in chats:
        message_bus.send_with_budget(chat, "Room words", ts=PAST("06:00"))
    real, visits, left = room_messages.newest, [], collisions

    def newest(root, chat, **kwargs):
        nonlocal left
        visits.append(chat)
        answer = real(root, chat, **kwargs)
        if chat == chats[1] and left:
            left -= 1
            message_bus.send_with_budget(1, "Concurrent Main message", ts=PAST("09:00"))
        return answer

    monkeypatch.setattr(room_messages, "newest", newest)
    first = room_messages.run(root, lambda: False)
    if collisions == 1:
        assert first["state"] == "done"
    else:
        assert first["state"] == "pending"
        assert maintenance_jobs.job(root, room_messages.JOB)["cursor"] == chats[0]
        visits.clear()
        assert room_messages.run(root, lambda: False)["state"] == "done"
        assert chats[0] not in visits
    assert all(time_of(root, chat) == PAST("06:00") for chat in chats)


@pytest.mark.parametrize("new_debt", ["binding", "old-body"])
def test_resuming_a_history_pass_does_not_cover_new_debt_behind_its_cursor(bus, monkeypatch, new_debt):
    root = bus.root
    projects = sorted((registry.create_project(root, f"debt-{n}", name=f"Debt {n}") for n in range(2)),
                      key=lambda project: project["chat_id"])
    earlier = projects[0]
    for project in projects:
        message_bus.send_with_budget(project["chat_id"], "Room words", ts=PAST("06:00"))
    assert room_messages.run(root, lambda: True)["state"] == "pending"
    if new_debt == "binding":
        message_bus.send_with_budget(1, "Work before late binding", task_id="late-debt", ts=PAST("08:00"))
        with monkeypatch.context() as busy:
            busy.setattr(room_messages, "bound", lambda *_: None)
            registry.bind_task_to_project(root, "late-debt", earlier["id"], earlier["chat_id"], origin={"absent": "system"})
    else:
        with monkeypatch.context() as old:
            old.setattr(room_messages, "note", lambda *_: None)
            old.setattr(room_messages, "THROUGH_KEY", "old-body-unused-key")
            message_bus.send_with_budget(earlier["chat_id"], "Message while rolled back", ts=PAST("08:00"))
    assert room_messages.run(root, lambda: False)["state"] == "done"
    # Either this pass includes the new words or it leaves exactly their ordinary recovery owed.
    if time_of(root, earlier["chat_id"]) != PAST("08:00"):
        assert room_messages.due(root, {}, {}, False)
        assert room_messages.run(root, lambda: False)["state"] == "done"
    assert time_of(root, earlier["chat_id"]) == PAST("08:00")
    assert not room_messages.due(root, {}, {}, False)


def test_import_keeps_legacy_nonnumeric_chat_rows_and_dates_the_normalized_room(tmp_path):
    from ouroboros import dialogue_import
    from tests._dialogue import seed, rows

    original = [{"chat_id": "main", "ts": PAST("06:00"), "direction": "in", "text": "Legacy main"},
                {"chat_id": 1, "ts": PAST("07:00"), "direction": "in", "text": "Main"}]
    seed(tmp_path, archives={"chat_20200101T000000.jsonl": original})
    dialogue_import.run_dialogue_import(tmp_path)
    ds.require_imported(tmp_path, "chat")
    assert rows(tmp_path) == original
