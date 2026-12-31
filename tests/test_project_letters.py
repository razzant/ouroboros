"""A new executor ending owes its Project a placement even when another body already closed its card."""
import json
from types import SimpleNamespace

import pytest

from ouroboros import agent_task_pipeline as pipeline, headless, obligations, projects_registry as projects
from ouroboros import store, store_bindings, terminal_projection as publication
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.terminal_time import task_attempt_witness
from ouroboros.tools import project_journal as journal
from supervisor import terminal_delivery
from tests._chat_delivery import host as _delivery_host
from tests._dialogue import chat_rows
from tests._post_task_synthesis import _close, _end, _move, _rows, room as _room

delivery_host = _delivery_host
room = _room


def _busy(*_args, **_kwargs):
    raise store.StoreBusy("binding unavailable", reason="contention")


def _split_root(root, tid, admitted, *, paid=True, mirror_busy=False, failed=False):
    """Pool handoff and actual executor start, interrupted before the worker's file save."""
    from ouroboros.agent import OuroborosAgent
    from supervisor.worker_assignment import _mirror_assigned_running_status

    child = headless.prepare_task_drive(root, tid, "empty")
    task = {"id": tid, "type": "task", "_attempt": 1, "delegation_role": "root", "chat_id": 1,
            "drive_root": str(child), "budget_drive_root": str(root), "project_id": admitted}
    write_task_result(root, tid, "scheduled", project_id=admitted, chat_id=1, child_drive_root=str(child))
    obligations.drive_started(root, {**task, "_phase_generation": "first"})
    env = SimpleNamespace(drive_root=child, budget_drive_root=root, repo_dir=root)
    actor = SimpleNamespace(env=env, _task_started_ts=1700000000)
    with pytest.MonkeyPatch.context() as fault:
        if mirror_busy:
            _mirror_assigned_running_status(task)
            save = store.Txn.store_task

            def refuse_start(txn, document, **kwargs):
                if txn.root == root and document.get("started_at"):
                    _busy()
                return save(txn, document, **kwargs)

            fault.setattr(store.Txn, "store_task", refuse_start)
        assert OuroborosAgent._persist_running_record(actor, task) is (not mirror_busy)
    usage = {"rounds": 1}
    if failed:
        usage.update(execution_status="infra_failed", reason_code="task_exception")
    result = pipeline._store_task_result(env, task, "Harvest failed." if failed else "Harvested.", usage,
                                         {"tool_calls": [], "reasoning_notes": []})
    assert result["root_phase_checkpoint"] == {"post_task_synthesis": "pending_once", "project_result": None}
    assert not obligations.members(child, "project_letters")
    if paid:
        assert pipeline._set_root_post_task_checkpoint(env, task, "completed", strict=True)["status"] == "running"
    for name in ("synthesis", "terminal_projection"):
        assert tid not in obligations.DutyRest(root, name, name=name).examine
    return task, result


@pytest.mark.parametrize("destination", ["garden", "plot"])
@pytest.mark.parametrize("confirmed", [True, False])
def test_a_moved_finish_checks_the_senders_receipt_in_the_registered_room(room, monkeypatch, destination, confirmed):
    from ouroboros import chat_chain, terminal_outbox
    from ouroboros.project_completion_facts import sent_room, stated_finish_delivery

    root, tid = room.root, "peppers"
    old = projects.get_project(root, "plot")["chat_id"]
    assert old != room.chat
    result = _end(root, tid, project_id="plot", _attempt=1)
    _move(root, tid, chat_id=old)
    row = _close(root, tid, terminal_origin="model_final", outcome_axes={
        **result["outcome_axes"], "review": {"author_finish": "author_finish_pending"}})
    chat = projects.get_project(root, destination)["chat_id"]
    did = terminal_delivery.delivery_id_for(tid, row["result"])
    event = {"task_id": tid, "chat_id": chat, "resolved_chat_id": chat, "task_attempt": 1,
             "text": row["result"], "delivery_id": did, "terminal_origin": "model_final"}
    assert terminal_delivery.register_pending_delivery(root, event)
    frames = []
    monkeypatch.setattr("supervisor.message_bus.try_get_bridge", lambda: SimpleNamespace(push_log=frames.append))
    if confirmed:
        assert terminal_delivery.register_delivery(root, did, emitted=event, strict=True)
        receipts = terminal_delivery.terminal_answer_receipts(root, tid)
        sent = sent_room(root, row, receipts, strict=True)
        assert sent == ({"chat_id": room.chat, "delivery_id": did} if chat == room.chat else {})
        # task_done appends the card before the Main continuation. Recovery can do both in one call.
        assert publication.append_terminal_projection(root, tid, {}, {})
    else:
        assert terminal_outbox.retain_unconfirmed_first(root, event)[0]
    assert publication.settle_terminal_projection(root, tid) == "settled"
    publication.reconcile_terminal_projections(root)
    paid = load_task_result(root, tid, strict=True)
    marker = paid["canonical_terminal_projection"]
    assert paid["root_phase_checkpoint"]["project_result"]["bound_chat"] == marker["chat_id"] == room.chat
    assert projects.project_binding_for_task(root, tid, strict=True)["project_chat_id"] == old
    (card,) = [r for r in chat_rows(root) if r.get("type") == "task_summary" and r.get("task_id") == tid]
    assert card["chat_id"] == projects.RoomResolver(root, indexed=True)(tid) == room.chat
    (frame,) = [r for r in frames if r.get("type") == "task_outcome_updated" and r.get("task_id") == tid]
    assert frame["chat_id"] == room.chat
    done = {"type": "task_done", "task_id": tid, "chat_id": old, "outcome_axes": row["outcome_axes"]}
    assert publication.live_terminal_event(root, done, row)["chat_id"] == room.chat
    assert not list(chat_chain.room_rows(root, old, only_tasks=[tid]))
    (mirror,) = room.sent
    assert mirror["chat_id"] == 1 and mirror["progress_meta"]["project_id"] == "garden"
    if confirmed:
        assert marker["answer_sent_to"] == sent
        expected = "answer_sent" if chat == room.chat else "answer_delivery_unconfirmed"
        assert stated_finish_delivery(root, paid) == expected
        assert expected in card["outcome_axes"]["objective"]["warnings"]
    else:
        assert ("Source Project:" in mirror["progress_meta"].get("completion_reason", "")) == (chat == room.chat)
        assert card.get("terminal_delivery", {}).get("chat_id") == (room.chat if chat == room.chat else None)
        assert frame["current_outcome"].get("terminal_delivery") == card.get("terminal_delivery")
    assert [r["task_id"] for r in _rows()] == [tid] and not _rows("plot")
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid
    assert not projects.get_project(root, "plot").get("last_task_result_id")


def test_replayed_model_final_and_its_card_follow_the_registered_project(delivery_host, monkeypatch):
    """A binding still names another Project's number when both sender and publisher lose the registry."""
    from ouroboros.gateway.history import _assemble_history_response
    from ouroboros.project_completion_facts import FINISH_DELIVERY
    from ouroboros.terminal_outbox import read_emitted_answer
    from supervisor import message_bus
    from tests._chat_delivery import drain, sweep

    root, tid = delivery_host.root, "carrots"
    trace = SimpleNamespace(root=root, ctx=delivery_host.ctx, bus=delivery_host.wire)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    monkeypatch.setattr("supervisor.workers.get_event_q", lambda *, create=True: trace.bus)
    monkeypatch.setattr(message_bus, "_BRIDGE", message_bus.get_bridge())
    old = projects.create_project(root, "plot")["chat_id"]
    chat = projects.create_project(root, "garden")["chat_id"]
    assert old != chat
    result = _end(root, tid, project_id="plot", _attempt=1)
    _move(root, tid, chat_id=old)
    row = _close(root, tid, terminal_origin="model_final", outcome_axes={
        **result["outcome_axes"], "review": {"author_finish": "author_finish_pending"}})
    event = terminal_delivery.build_completed_result_event(root, None, tid, row)
    did = terminal_delivery.delivery_id_for(tid, row["result"])
    assert terminal_delivery.enqueue_terminal_delivery(root, event, event_queue=trace.bus)

    path = projects._registry_path(root)
    saved = path.read_bytes()
    path.write_bytes(b"{torn")
    drain(trace)
    assert publication.settle_terminal_projection(root, tid, event_queue=trace.bus) == "deferred"
    assert trace.bus.empty() and not any(f.get("type") == "chat" for f in delivery_host.frames)
    assert not any(r.get("task_id") == tid for r in chat_rows(root))
    assert terminal_delivery.terminal_answer_receipts(root, tid)["owed_delivery_ids"] == [did]
    assert tid in obligations.members(root, "project_letters") and not _rows() and not _rows("plot")
    path.write_bytes(saved)
    for _ in range(2):
        sweep(trace)
        publication.reconcile_terminal_projections(root)
        drain(trace)
        rooms = projects.by_ids(root, ("garden", "plot"))
        assert rooms["garden"]["last_task_result_id"] == tid and not rooms["plot"].get("last_task_result_id")
        assert tid not in obligations.members(root, "project_letters")
        assert [r["task_id"] for r in _rows()] == [tid] and not _rows("plot")

    # Main's completion has its own id even when it carries the whole answer.
    sends = [f for f in delivery_host.frames if f["type"] == "chat" and f["task_id"] == tid]
    assert [(f["chat_id"], f["content"]) for f in sends if f.get("delivery_id") == did] == [(chat, row["result"])]
    assert any(f["chat_id"] == 1 and f.get("project_id") == "garden"
               and f.get("delivery_id") == f"project-completion:{tid}" for f in sends)
    assert terminal_delivery.pending_deliveries(root, strict=True) == []
    (receipt,) = terminal_delivery.terminal_answer_receipts(root, tid)["delivered"]
    assert (receipt["terminal_origin"], receipt["task_attempt"]) == ("model_final", 1)
    assert receipt["delivery_id"] == did and receipt["chat_id"] == receipt["resolved_chat_id"] == chat
    assert read_emitted_answer(root, tid, receipt)["text"] == row["result"]
    paid = load_task_result(root, tid, strict=True)
    marker = paid["canonical_terminal_projection"]
    assert paid["project_id"] == "garden" and marker["main_disposition"] == "delivered"
    assert marker["answer_sent_to"] == {"chat_id": chat, "delivery_id": did}
    assert paid["root_phase_checkpoint"]["project_result"]["bound_chat"] == marker["chat_id"] == chat
    assert projects.project_binding_for_task(root, tid, strict=True)["project_chat_id"] == old
    assert [r["chat_id"] for r in chat_rows(root) if r.get("delivery_id") == did] == [chat]

    def history(room_id):
        page = json.loads(_assemble_history_response(root, room_id, 50, 200))
        assert page["window"]["complete"], page["window"]
        return [r for r in page["messages"] if r.get("task_id") == tid]

    shown = history(chat)
    assert [r["text"] for r in shown if r["role"] == "assistant"] == [row["result"]]
    (card,) = [r for r in shown if r.get("system_type") == "task_summary"]
    (update,) = [f["data"] for f in delivery_host.frames if f.get("data", {}).get("type") == "task_outcome_updated"]
    assert (update["task_id"], update["chat_id"]) == (tid, chat)
    for view in (card, update["current_outcome"]):
        assert [w for w in view["outcome_axes"]["objective"]["warnings"] if w in FINISH_DELIVERY] == ["answer_sent"]
    assert not history(old)


@pytest.mark.parametrize("fault", ["missing", "duplicate", "route"])
def test_unknown_bound_room_keeps_both_debts_until_repair(room, fault):
    root, tid = room.root, "turnip"
    _end(root, tid, project_id="plot")
    unplaced = _close(root, tid)
    old = projects.get_project(root, "plot")["chat_id"]
    _move(root, tid, chat_id=old)
    path = projects._registry_path(root)
    original = path.read_bytes()
    data = json.loads(original)
    garden = next(p for p in data["projects"] if p["id"] == "garden")
    if fault == "missing":
        data["projects"].remove(garden)
    elif fault == "duplicate":
        data["projects"].append({"id": "shed", "chat_id": room.chat})
    else:
        garden["routing_generation"] = "broken"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert publication.settle_terminal_projection(root, tid) == "deferred"
    pending = load_task_result(root, tid, strict=True)
    token = pending["canonical_terminal_projection_ready"]["token"]
    assert pending["root_phase_checkpoint"]["project_result"] is None
    assert not pending.get("canonical_terminal_projection") and not room.sent
    assert tid in obligations.members(root, "project_letters") and tid in obligations.members(root, "terminal_projection")
    assert not _rows("plot") and not _rows()
    path.write_bytes(original)
    publication.reconcile_terminal_projections(root)
    marker = load_task_result(root, tid)["canonical_terminal_projection"]
    assert marker["chat_id"] == room.chat and marker["main_disposition"] == "delivered"
    assert publication.live_terminal_event(root, {"task_id": tid, "chat_id": old}, unplaced)["chat_id"] == room.chat
    assert [event["terminal_projection_token"] for event in room.sent] == [token]
    assert not obligations.members(root, "project_letters")
    assert [r["task_id"] for r in _rows()] == [tid] and not _rows("plot")
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid


def test_a_reservation_lost_between_the_card_and_main_is_not_a_deletion(room, monkeypatch):
    from ouroboros import project_dialogue

    root, tid = room.root, "basil"
    _end(root, tid)
    _move(root, tid)
    _close(root, tid)
    path, original = projects._registry_path(root), []
    append = project_dialogue.append_canonical_task_summary

    def lose_room(*args):
        assert append(*args)
        original.append(path.read_bytes())  # includes the already paid pointer
        path.write_text('{"projects": []}', encoding="utf-8")
        return True

    with monkeypatch.context() as fault:
        fault.setattr(project_dialogue, "append_canonical_task_summary", lose_room)
        assert publication.settle_terminal_projection(root, tid) == "deferred"
    saved = load_task_result(root, tid)
    assert "main_disposition" not in saved["canonical_terminal_projection"] and not room.sent
    path.write_bytes(original[0])
    publication.reconcile_terminal_projections(root)
    assert [event["terminal_projection_token"] for event in room.sent] == [saved["canonical_terminal_projection_ready"]["token"]]
    assert len(_rows()) == 1 and len([r for r in chat_rows(root) if r.get("task_id") == tid]) == 1


@pytest.mark.parametrize("owed", ["card", "journal"])
def test_an_older_placement_is_corrected_without_repeating_the_paid_half(room, monkeypatch, owed):
    root, tid = room.root, "cress"
    _end(root, tid)
    _move(root, tid)
    _close(root, tid)
    with monkeypatch.context() as fault:
        if owed == "card":
            fault.setattr("ouroboros.project_dialogue.append_canonical_task_summary", lambda *a: False)
        else:
            fault.setattr(projects, "update_project", _busy)  # the journal append already landed
        publication.settle_terminal_projection(root, tid)
    saved = load_task_result(root, tid)
    assert saved["root_phase_checkpoint"]["project_result"]["bound_chat"] == room.chat
    assert bool(obligations.members(root, "project_letters")) == (owed == "journal")
    assert len(_rows()) == 1 and len(room.sent) == (owed == "journal")
    # The binding and the old checkpoint still hold the former number when recovery starts.
    path = projects._registry_path(root)
    data = json.loads(path.read_bytes())
    rooms = {p["id"]: p for p in data["projects"]}
    current = rooms["plot"]["chat_id"]
    rooms["garden"]["chat_id"], rooms["plot"]["chat_id"] = current, room.chat
    path.write_text(json.dumps(data), encoding="utf-8")
    for _ in range(2):
        publication.reconcile_terminal_projections(root)
    paid = load_task_result(root, tid)
    assert paid["root_phase_checkpoint"]["project_result"]["bound_chat"] == current
    if owed == "journal":
        assert paid["canonical_terminal_projection"] == saved["canonical_terminal_projection"]
    else:
        assert paid["canonical_terminal_projection"]["chat_id"] == current
    assert len(room.sent) == len(_rows()) == 1 and not _rows("plot")
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid
    assert not obligations.members(root, "project_letters")


def test_only_a_binding_needs_a_room_read_and_the_origin_can_change_during_it(room, monkeypatch):
    from supervisor.queue import _queue_lock

    root, tid = room.root, "chives"
    _end(root, "main")
    _close(root, "main")
    _end(root, tid, _is_direct_chat=True)
    _close(root, tid)
    _move(root, tid)
    lookup, checks = projects.by_ids, []

    def enrich(root, ids):
        checks.append((tuple(ids), _queue_lock._is_owned()))
        rows = lookup(root, ids)
        # A real writer can take the store here. Its new origin changes Main eligibility.
        _move(root, tid, from_main=True)
        return rows

    with monkeypatch.context() as race:
        race.setattr(projects, "by_ids", enrich)
        assert publication.settle_terminal_projection(root, "main") == "settled"
        assert not checks
        assert publication.settle_terminal_projection(root, tid) == "deferred"
        assert checks == [(("garden",), False)]
    assert projects.project_binding_for_task(root, tid)["source_ref"]["chat_id"] == 1
    assert not room.sent and tid in obligations.members(root, "project_letters")
    publication.reconcile_terminal_projections(root)
    assert [event["task_id"] for event in room.sent] == [tid]
    assert not _rows() and projects.get_project(root, "garden")["last_task_result_id"] == tid


def test_a_name_given_during_the_turn_leaves_its_ending_owed(room, monkeypatch):
    """#6997: the namer's cost refresh found no phase to keep and was saved as one, so the ending's after-work, its
    card and its Project letter stayed owed. Only a still-live turn can start its phase from scratch."""
    from ouroboros.project_naming import _refresh_root_cost_after_naming

    root, ran = room.root, []

    def after_work(env, task, *_args, **_kwargs):
        ran.append(task["id"])
        _close(root, task["id"])

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", after_work)

    def recover():
        return pipeline.recover_pending_root_post_task_synthesis(root, root, startup=False, owner_liveness=lambda _tid: False)

    write_task_result(root, "named", "running", chat_id=1)
    _refresh_root_cost_after_naming(root, "named")
    assert "root_phase_checkpoint" not in load_task_result(root, "named", strict=True)
    for tid in ("named", "running-over-an-update"):
        if tid != "named":
            write_task_result(root, tid, "running", chat_id=1, root_phase_checkpoint={"post_task_synthesis": "refresh"})
        assert _end(root, tid)["root_phase_checkpoint"]["post_task_synthesis"] == "pending_once"
        recover()
    _end(root, "left-behind")
    row = load_task_result(root, "left-behind", strict=True)
    write_task_result(root, "left-behind", "completed", root_phase_checkpoint={
        **row["root_phase_checkpoint"], "post_task_synthesis": "refresh"})
    recover()
    # The same word could replace running after free effects, even with no usage entry.
    assert ran == ["named", "running-over-an-update"]
    done = load_task_result(root, "left-behind", strict=True)
    phase = done["root_phase_checkpoint"]
    assert phase["post_task_synthesis"] == "degraded"
    assert phase["post_task_stop_reason"] == "legacy_refresh_indeterminate"
    assert done["result"] == row["result"] and done["canonical_terminal_projection"]
    assert "left-behind" not in obligations.members(root, "synthesis")
    # Only an executor's own ending owes after-work: a turn my human stopped, or one that skips it, closes without a call.
    for tid in ("cancelled", "skipped"):
        write_task_result(root, tid, "running", chat_id=1, root_phase_checkpoint={"post_task_synthesis": "refresh"})
    write_task_result(root, "cancelled", "cancelled", result="Stopped.")
    assert _end(root, "skipped", _skip_post_task_synthesis=True)["status"] == "completed"
    assert {"cancelled", "skipped"} <= set(obligations.members(root, "synthesis"))
    recover()
    assert ran == ["named", "running-over-an-update"] and not obligations.members(root, "project_letters")
    assert load_task_result(root, "left-behind", strict=True)["canonical_terminal_projection"] == done["canonical_terminal_projection"]
    cards = [r for r in chat_rows(root) if r.get("task_id") == "left-behind" and r.get("summary_kind") == "terminal_root_projection"]
    assert len(cards) == 1


@pytest.mark.parametrize("direct,from_main", [(False, False), (True, True), (True, False)])
def test_split_running_copy_does_not_stand_for_a_finish(room, monkeypatch, direct, from_main):
    root, tid = room.root, "plant"
    child = headless.prepare_task_drive(root, tid, "empty")
    fields = dict(project_id="plot", budget_drive_root=str(root), drive_root=str(child), _is_direct_chat=direct)
    task = {"id": tid, **fields}
    for location in (root, child):
        write_task_result(location, tid, "running", task_attempt=1, result="Task is running.", **fields)
    assert headless.copy_child_task_result(root, task)["status"] == "running"
    assert not obligations.members(root, "project_letters")
    _end(child, tid, _attempt=1, **fields)
    _close(child, tid, artifact_status=headless.ARTIFACT_STATUS_READY)
    assert not obligations.members(child, "project_letters") and not _rows("plot")
    _move(root, tid, from_main=from_main)
    assert publication.settle_terminal_projection(root, tid) == "none"
    report = headless.prepare_terminal_task_files(root, task)
    assert not report["error"] and report["result"]["result"] == "Harvested."
    debt = obligations.members(root, "project_letters")[tid]
    assert debt["attempt"] == task_attempt_witness(report["result"])
    with monkeypatch.context() as fault:
        fault.setattr(store_bindings, "result_project", _busy)
        assert publication.settle_terminal_projection(root, tid, task=task) == "deferred"
    saved = load_task_result(root, tid, strict=True)
    token = saved["canonical_terminal_projection_ready"]["token"]
    assert not room.sent and not _rows() and not _rows("plot")
    assert saved["project_id"] == "plot" and not saved.get("canonical_terminal_projection")
    headless.copy_child_task_result(root, task)
    assert obligations.members(root, "project_letters")[tid] == debt
    publication.reconcile_terminal_projections(root)
    paid = load_task_result(root, tid)
    assert paid["canonical_terminal_projection"]["token"] == token
    for _ in range(2):
        headless.copy_child_task_result(root, task)
        publication.settle_terminal_projection(root, tid)
    final = load_task_result(root, tid, strict=True)
    assert final["project_id"] == "garden" and final["canonical_terminal_projection"] == paid["canonical_terminal_projection"]
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid
    assert not projects.get_project(root, "plot").get("last_task_result_id")
    assert not obligations.members(root, "project_letters") and not _rows("plot")
    assert [r["task_id"] for r in _rows()] == ([] if direct else [tid])
    assert [e["terminal_projection_token"] for e in room.sent] == ([token] if from_main or not direct else [])
    assert all(e["progress_meta"]["project_id"] == "garden" and e["chat_id"] == 1 for e in room.sent)


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("old", ["ineligible", "delivered", "first_send_unconfirmed"])
def test_old_card_writer_and_unchanged_rest_cannot_hide_letters(room, monkeypatch, old, split):
    from ouroboros import project_dialogue, startup_task_files

    root, tid = room.root, "tomato"
    admitted = "plot" if old == "ineligible" else "garden"
    if split:
        task, _ = _split_root(root, tid, admitted)
    else:
        _end(root, tid, project_id=admitted)
        _close(root, tid)
    _move(root, tid, chat_id=projects.get_project(root, "plot")["chat_id"])
    if not split:
        with monkeypatch.context() as fault:
            fault.setattr(store_bindings, "result_project", _busy)
            assert publication.settle_terminal_projection(root, tid) == "deferred"

    # The older copier preserves an unknown checkpoint field but creates no Project debt.
    # Its Main sender ignores that field. A later writer can also replace the entire phase.
    with monkeypatch.context() as previous:
        previous.setattr(publication, "_place_root", lambda root, tid, task, row: row)
        if split:
            previous.setattr(obligations, "owe_project_letters", lambda txn, current, document, **kw: document)
            report = startup_task_files.recover_terminal_task_files(root, set())
            assert report["recovered"] == [tid] and not report["errors"]
            assert not obligations.members(root, "pending_drives")
            main = project_dialogue.project_completion_delivery_outcome

            def old_main(root, event, tid, task, result, done, **kwargs):
                phase = {k: v for k, v in result["root_phase_checkpoint"].items() if k != "project_result"}
                return main(root, event, tid, task, {**result, "root_phase_checkpoint": phase}, done, **kwargs)

            previous.setattr(project_dialogue, "project_completion_delivery_outcome", old_main)
            assert publication.append_terminal_projection(root, tid, {}, {})
        saved = load_task_result(root, tid)
        token = saved["canonical_terminal_projection_ready"]["token"]
        assert saved["project_id"] == admitted and not room.sent and not _rows()
        if not split:
            write_task_result(root, tid, "completed", root_phase_checkpoint={"post_task_synthesis": "completed"})
        if old == "first_send_unconfirmed":
            def lost(drive, event, **kwargs):
                room.sent.append(event)
                publication.acknowledge_main_delivery(drive, event["delivery_id"], task_id=tid,
                    chat_id=1, publication_token=event["terminal_projection_token"], disposition=old)
                return True
            previous.setattr(terminal_delivery, "enqueue_terminal_delivery", lost)
        assert publication.settle_terminal_projection(root, tid) == "settled"
        if split:
            refreshed = pipeline._set_root_post_task_checkpoint(
                SimpleNamespace(drive_root=root), task, "refresh", strict=True)
            assert refreshed["root_phase_checkpoint"]["project_result"] is None
    closed = write_task_result(root, tid, "completed", focus="late enrichment", accounted_upper_bound_usd=1.25)
    assert closed["canonical_terminal_projection"]["main_disposition"] == old
    assert not closed["canonical_terminal_projection_ready"]
    if old == "ineligible":
        from ouroboros.server_routing_context import _latest_project_task_result
        assert _latest_project_task_result(SimpleNamespace(DRIVE_ROOT=root), "plot") is None
    assert not obligations.members(root, "synthesis") and not obligations.members(root, "terminal_projection")
    assert set(obligations.members(root, "project_letters")) == {tid}
    for duty in ("synthesis_recovery", "terminal_projection"):
        rest = obligations.DutyRest(root, duty, {tid: {}})
        rest.wait(tid, "nothing_owed")
        rest.commit()
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **kw: pytest.fail("repeated synthesis"))
    if old == "ineligible":
        assert pipeline.recover_pending_root_post_task_synthesis(root) == 0
    else:
        publication.reconcile_terminal_projections(root)
    assert not obligations.members(root, "project_letters")
    publication.reconcile_terminal_projections(root)
    row = load_task_result(root, tid)
    assert row["project_id"] == "garden" and row["focus"] == "late enrichment"
    assert row["accounted_upper_bound_usd"] == 1.25 and row["result"] == "Harvested."
    assert row["root_phase_checkpoint"]["project_result"]["bound_chat"] == room.chat
    assert not row["canonical_terminal_projection_ready"]
    marker = row["canonical_terminal_projection"]
    assert marker["token"] == token and marker["main_delivery_id"] == "project-completion:" + tid
    assert marker["main_disposition"] == ("delivered" if old == "ineligible" else old)
    if old != "ineligible":
        assert marker == closed["canonical_terminal_projection"]
    assert [e["terminal_projection_token"] for e in room.sent] == [token]
    assert room.sent[0]["progress_meta"]["project_id"] == "garden"
    assert [r["task_id"] for r in _rows()] == [tid] and not _rows("plot")
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid
    assert [r["terminal_projection_token"] for r in chat_rows(root)
            if r.get("task_id") == tid and r.get("type") == "task_summary"] == [token]


@pytest.mark.parametrize("paid", [False, True])
def test_periodic_orphan_write_keeps_the_split_ending_until_file_adoption(room, monkeypatch, paid):
    from ouroboros import server_maintenance as maintenance, startup_task_files
    from supervisor import queue, workers

    root, tid = room.root, "beans"
    task, source = _split_root(root, tid, "plot", paid=paid)
    _move(root, tid)
    did = terminal_delivery.delivery_id_for(tid, source["result"])
    assert terminal_delivery.register_delivery(root, did, strict=True, emitted={
        "delivery_id": did, "task_id": tid, "text": source["result"], "terminal_origin": "model_final",
        "task_attempt": 1, "chat_id": room.chat, "resolved_chat_id": room.chat})
    receipt = terminal_delivery.terminal_answer_receipts(root, tid)["delivered"]
    with monkeypatch.context() as fault:
        fault.setattr(headless, "_copy_child_task_result_locked", _busy)
        assert startup_task_files.recover_terminal_task_files(root, set())["unresolved"] == [tid]
    before = load_task_result(root, tid)
    assert before["status"] == "running" and tid in obligations.members(root, "pending_drives")

    calls = []

    def synthesize(env, task, *args, **kwargs):
        calls.append(task["id"])
        pipeline._set_root_post_task_checkpoint(env, task, "completed", strict=True)

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", synthesize)
    monkeypatch.setattr(maintenance, "DATA_DIR", root)
    monkeypatch.setattr(maintenance, "_stop_requested", lambda *_: False)
    monkeypatch.setattr("ouroboros.skill_review_runner.reconcile_stale_review_jobs", lambda *_: None)
    monkeypatch.setattr(projects, "reconcile_projects", lambda *_: None)
    monkeypatch.setattr(maintenance, "_resume_interrupted_project_deletions", lambda: None)
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(queue, "INITIALIZED", True)
    monkeypatch.setattr(queue, "RUNNING", {tid: {"task": task}})
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "task_settlement_liveness", lambda key: key in queue.RUNNING)
    with monkeypatch.context() as sweep:
        sweep.setattr(headless, "prepare_terminal_task_files", lambda *a, **kw: pytest.fail("copy in status sweep"))
        maintenance._periodic_zombie_reconcile()
        assert load_task_result(root, tid) == before
        queue.RUNNING.clear()
        writes, store_task = [], store.Txn.store_task

        def refuse(txn, document, **kwargs):
            if document["task_id"] == tid and document["status"] == "completed":
                writes.append(txn.get_row("project_letters", tid))
                _busy()
            return store_task(txn, document, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(store.Txn, "store_task", refuse)
            maintenance._periodic_zombie_reconcile()
        assert writes and all(item["ts"] == source["ts"] for item in writes)
        assert load_task_result(root, tid) == before
        maintenance._periodic_zombie_reconcile()
    healed = load_task_result(root, tid)
    assert healed["status"] == "completed" and healed["result"] == source["result"]
    assert healed["root_phase_checkpoint"] == {**before.get("root_phase_checkpoint", {}), "project_result": None}
    assert not headless.terminal_task_files_ready(root, task, healed)
    assert publication.settle_terminal_projection(root, tid) == "deferred"
    token = load_task_result(root, tid)["canonical_terminal_projection_ready"]["token"]
    debt = obligations.members(root, "project_letters")[tid]
    assert debt["ts"] == healed["ts"] == source["ts"] and debt["attempt"] == task_attempt_witness(healed)
    assert pipeline.recover_pending_root_post_task_synthesis(root) == 0 and not calls
    assert not _rows() and not _rows("plot") and not room.sent
    assert startup_task_files.recover_terminal_task_files(root, set())["recovered"] == [tid]
    assert obligations.members(root, "project_letters")[tid] == debt
    assert pipeline.recover_pending_root_post_task_synthesis(root) == int(not paid)
    assert pipeline.recover_pending_root_post_task_synthesis(root) == 0
    publication.reconcile_terminal_projections(root)
    assert calls == ([] if paid else [tid])
    final = load_task_result(root, tid)
    assert final["project_id"] == "garden" and final["canonical_terminal_projection"]["token"] == token
    assert final["root_phase_checkpoint"]["post_task_synthesis"] == "completed"
    assert receipt and terminal_delivery.terminal_answer_receipts(root, tid)["delivered"] == receipt
    assert [event["delivery_id"] for event in room.sent] == ["project-completion:" + tid]
    assert [row["task_id"] for row in _rows()] == [tid] and not _rows("plot")
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid
    assert not obligations.members(root, "project_letters")


def _older_orphan_repair(root, tid):
    """The previous periodic writer took just these fields and left ts unchanged."""
    from ouroboros.task_status import effective_task_result

    running = load_task_result(root, tid, strict=True)
    assert running["status"] == "running" and not headless.task_requires_workspace_capture(running)
    effective = effective_task_result(root, running, materialize_artifacts=False)
    assert effective["execution_observation"]["reason"] == "recorded_terminal"
    fields = {key: effective[key] for key in (
        "result", "reason_code", "outcome_axes", "status_reconciled_from", "artifact_status", "artifact_bundle",
    ) if effective.get(key) is not None}
    orphan = write_task_result(root, tid, effective["status"], _terminal_time_source=effective, **fields)
    assert orphan["ts"] == running["ts"]
    assert "project_result" not in orphan.get("root_phase_checkpoint", {})
    return orphan


@pytest.mark.parametrize("old_copy,mirror_busy,status", [
    (False, False, "completed"), (True, False, "completed"),
    (False, True, "completed"), (False, True, "failed"),
])
@pytest.mark.parametrize("paid", [False, True])
def test_older_orphan_repair_precedes_the_first_successful_split_copy(
        room, monkeypatch, old_copy, mirror_busy, status, paid):
    from ouroboros import server_routing_context as routing, startup_task_files, task_store

    root, tid = room.root, "lentils"
    task, source = _split_root(root, tid, "plot", paid=paid, mirror_busy=mirror_busy, failed=status == "failed")
    _move(root, tid)
    with monkeypatch.context() as fault:
        fault.setattr(headless, "_copy_child_task_result_locked", _busy)
        assert startup_task_files.recover_terminal_task_files(root, set())["unresolved"] == [tid]

    _older_orphan_repair(root, tid)
    ids = task_store.newest_root_ids(root, project_id="plot", limit=1)
    counts = task_store.project_result_counts(root, "plot")
    assert ids == [tid]
    orphan = load_task_result(root, tid, strict=True)
    assert orphan["status"] == source["status"] == status and orphan["ts"] != source["ts"]
    assert source["terminal_time"]["source"] == "executor_terminal"
    if mirror_busy:
        assert orphan["execution_owner"] == source["execution_owner"] and orphan["task_attempt"] == 1
        assert "started_at" not in orphan and source["started_at"]
        assert orphan["terminal_time"]["source"] == "unknown" and orphan["terminal_time"]["occurred_at"] is None
    else:
        assert orphan["terminal_time"] == source["terminal_time"]
    assert orphan["project_id"] == "plot" and ("root_phase_checkpoint" in orphan) == paid
    assert obligations.members(root, "project_letters")[tid] == {"awaiting_copy": True}
    ctx = SimpleNamespace(DRIVE_ROOT=root)
    assert routing._recent_root_results(ctx, "plot")[0] == []
    assert routing._latest_project_task_result(ctx, "plot") is None
    assert not projects.get_project(root, "plot").get("last_task_result_id")
    assert publication.settle_terminal_projection(root, tid) == "deferred"
    token = load_task_result(root, tid)["canonical_terminal_projection_ready"]["token"]
    assert obligations.members(root, "project_letters")[tid] == {"awaiting_copy": True}
    assert not room.sent and not _rows() and not _rows("plot")

    with monkeypatch.context() as copier:
        if old_copy:
            # The old copy kept the worker's unknown fields and the host's paid phase.
            def previous(txn, current, document, **kw):
                document["root_phase_checkpoint"] = {
                    **source["root_phase_checkpoint"], **current.get("root_phase_checkpoint", {})}
                return document

            copier.setattr(obligations, "owe_project_letters", previous)
        report = startup_task_files.recover_terminal_task_files(root, set())
        assert report["recovered"] == [tid] and not report["errors"]
    copied = load_task_result(root, tid, strict=True)
    assert copied["ts"] == source["ts"] and copied["root_phase_checkpoint"]["project_result"] is None
    debt = obligations.members(root, "project_letters")[tid]
    if old_copy:
        assert debt == {"awaiting_copy": True}
    else:
        assert debt["status"] == status and debt["ts"] == source["ts"]
        assert debt["attempt"] == task_attempt_witness(copied) == task_attempt_witness(orphan)
    if not paid:
        assert copied["root_phase_checkpoint"]["post_task_synthesis"] == "pending_once"
        _close(root, tid)
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **kw: pytest.fail("repeated synthesis"))
    assert pipeline.recover_pending_root_post_task_synthesis(root) == 0
    headless.copy_child_task_result(root, task)
    publication.reconcile_terminal_projections(root)
    final = load_task_result(root, tid)
    assert final["terminal_time"] == orphan["terminal_time"] == room.sent[0]["progress_meta"]["terminal_time"]
    assert task_attempt_witness(final) == task_attempt_witness(orphan)
    assert final["project_id"] == "garden" and final["canonical_terminal_projection"]["token"] == token
    assert final["root_phase_checkpoint"]["project_result"]["bound_chat"] == room.chat
    assert [event["terminal_projection_token"] for event in room.sent] == [token]
    assert [row["terminal_projection_token"] for row in chat_rows(root)
            if row.get("task_id") == tid and row.get("type") == "task_summary"] == [token]
    assert [row["task_id"] for row in _rows()] == [tid] and not _rows("plot")
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid
    assert not projects.get_project(root, "plot").get("last_task_result_id")
    assert not obligations.members(root, "project_letters")

    # Both readers saw the old index and body, then resumed after garden paid the debt.
    reads = []

    def delayed_result(drive, key):
        reads.append((drive, key))
        return orphan

    with monkeypatch.context() as delayed:
        delayed.setattr(task_store, "newest_root_ids", lambda *a, **kw: ids)
        delayed.setattr(task_store, "project_result_counts", lambda drive, pid: counts)
        delayed.setattr("ouroboros.task_results.load_task_result", delayed_result)
        recent, _ = routing._recent_root_results(ctx, "plot")
        latest = routing._latest_project_task_result(ctx, "plot")
    assert reads == [(root, tid), (root, tid)]
    assert not projects.get_project(root, "plot").get("last_task_result_id") and not _rows("plot")
    assert recent == [] and latest is None


@pytest.mark.parametrize("conflict", ["answer", "owner", "dispatch", "role", "retry", "handoff", "published"])
def test_an_unknown_end_time_cannot_reopen_another_result(room, conflict):
    root, tid = room.root, "oats"
    task, source = _split_root(root, tid, "plot", mirror_busy=True)
    _move(root, tid)
    orphan = _older_orphan_repair(root, tid)
    assert orphan["terminal_time"]["source"] == "unknown"
    if conflict == "answer":
        write_task_result(root, tid, "completed", result="Another ending")
    elif conflict == "owner":
        write_task_result(root, tid, "completed", execution_owner={**source["execution_owner"], "task_attempt": 2})
    elif conflict == "dispatch":
        write_task_result(root, tid, "completed", admitted_dispatch_attempt=2)
    elif conflict == "role":
        write_task_result(root, tid, "completed", parent_task_id="parent", delegation_role="subagent")
    elif conflict == "retry":
        write_task_result(root, tid, "completed", retry_task_id="successor")
    elif conflict == "handoff":
        obligations.remove(root, "pending_drives", tid)
    else:
        write_task_result(root, tid, "completed", canonical_terminal_projection={
            "token": "closed", "attempt": task_attempt_witness(orphan), "summary_id": f"task-terminal:{tid}",
            "chat_id": 1, "written_at": orphan["updated_at"], "main_disposition": "ineligible"})
    for _ in range(2):  # The first overlay must not supply the missing proof to a repeat.
        copied = headless.copy_child_task_result(root, task)
        assert "project_result" not in copied["root_phase_checkpoint"]
        assert obligations.members(root, "project_letters")[tid] == {"awaiting_copy": True}
    if conflict == "published":
        publication.reconcile_terminal_projections(root)
        assert not obligations.members(root, "project_letters") and not room.sent and not _rows()


@pytest.mark.parametrize("ending", ["no_handoff", "unmarked", "other_task", "other_occurrence", "next_attempt", "stop"])
def test_late_copy_cannot_claim_an_unrelated_or_already_closed_result(room, ending):
    root, tid = room.root, "sprouts"
    task, source = _split_root(root, tid, "plot")
    _move(root, tid)
    if ending == "no_handoff":
        obligations.remove(root, "project_letters", tid)
    if ending == "unmarked":
        write_task_result(task["drive_root"], tid, "completed", root_phase_checkpoint={"post_task_synthesis": "pending_once"})
    if ending == "next_attempt":
        write_task_result(root, tid, "running", task_attempt=2)
    status = "cancelled" if ending == "stop" else "completed"
    observed = {**source, "task_id": "retry"} if ending == "other_task" else source
    saved = write_task_result(root, tid, status, result=source["result"],
        _terminal_time_source=None if ending in ("stop", "other_occurrence") else observed,
        _terminal_observed=ending == "other_occurrence", _terminal_observed_at="2025-01-01T00:00:00Z",
        _cancel_observed=ending == "stop")
    marker = {"token": "closed", "attempt": task_attempt_witness(saved), "summary_id": f"task-terminal:{tid}",
              "chat_id": 1, "written_at": saved["updated_at"], "main_disposition": "ineligible"}
    write_task_result(root, tid, status, canonical_terminal_projection=marker, focus="late enrichment")
    headless.copy_child_task_result(root, task)
    publication.reconcile_terminal_projections(root)
    current = load_task_result(root, tid)
    assert current["status"] == status and current["canonical_terminal_projection"] == marker
    assert "project_result" not in current["root_phase_checkpoint"]
    assert not obligations.members(root, "project_letters") and not room.sent
    for pid in ("plot", "garden"):
        assert not _rows(pid) and not projects.get_project(root, pid).get("last_task_result_id")


def test_orphan_projection_cannot_replace_a_later_stop_with_the_split_answer(room):
    from contextlib import contextmanager
    from ouroboros.task_status import reconcile_orphaned_running_tasks

    root, tid = room.root, "peas"
    task, _ = _split_root(root, tid, "garden")

    @contextmanager
    def stop_before_write(key):
        assert key == tid
        write_task_result(root, tid, "cancelled", result="Stopped.")
        yield True

    assert reconcile_orphaned_running_tasks(root, write_guard=stop_before_write) == 0
    assert headless.copy_child_task_result(root, task)["result"] == "Stopped."
    publication.reconcile_terminal_projections(root)
    assert not obligations.members(root, "project_letters") and not _rows()
    assert not projects.get_project(root, "garden").get("last_task_result_id")


def test_an_inferred_failure_while_capture_is_due_cannot_take_the_project_ending(room):
    from ouroboros.task_status import effective_task_result, reconcile_orphaned_running_tasks
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    root, tid = room.root, "squash"
    task, saved = _split_root(root, tid, "garden")
    pending = {"workspace_root": str(root.parent / "work"), "artifact_status": "pending"}
    current = write_task_result(root, tid, "running", **pending)
    write_task_result(task["drive_root"], tid, "completed", **pending, outcome_axes={
        **saved["outcome_axes"], "objective": {"source": "result_review", "status": "fail"}})
    write_queue_document(root / "state/queue_snapshot.json", {"ts": utc_now_iso(), "pending": [], "running": []})
    projected = effective_task_result(root, current, materialize_artifacts=False)
    assert projected["execution_observation"]["reason"] == "projected_terminal"
    assert reconcile_orphaned_running_tasks(root) == 0
    assert load_task_result(root, tid) == current
    assert headless.copy_child_task_result(root, task)["status"] == "completed"
    assert obligations.members(root, "project_letters")[tid]["status"] == "completed"


def test_a_retry_carries_no_project_duty_to_its_predecessor(room):
    from ouroboros.task_status import reconcile_orphaned_running_tasks
    from tests._cancel_intents_shared import _write_root_retry_pair

    root, first, retry = room.root, "first", "retry"
    _write_root_retry_pair(root, first, retry, new_status="running")
    _end(root, retry, project_id="garden", root_task_id=first, delegation_role="root",
         original_task_id=first, timeout_retry_from=first)
    _close(root, retry)
    assert reconcile_orphaned_running_tasks(root) == 1
    assert "root_phase_checkpoint" not in load_task_result(root, first)
    assert set(obligations.members(root, "project_letters")) == {retry}
    publication.reconcile_terminal_projections(root)
    assert [row["task_id"] for row in _rows()] == [retry]


def test_unconfirmed_journal_append_freezes_rows_and_positions(room, monkeypatch):
    root, tid = room.root, "lettuce"
    folder = root.parent / "plot-work"
    folder.mkdir()
    _end(root, tid, project_id="garden", workspace_root=str(folder), chat_id=room.chat)
    _close(root, tid, artifact_status=headless.ARTIFACT_STATUS_READY_NO_CHANGES)
    board = [{"kind": "question", "text": "Keep the seeds?"}, {"kind": "contract", "text": "label each lot"}]
    monkeypatch.setattr("ouroboros.task_tree_ledger.tree_ledger_rows", lambda rid: board)
    append = journal.append_jsonl

    def cut(*args, **kwargs):
        assert append(*args, **kwargs)
        raise OSError("lost confirmation")

    with monkeypatch.context() as fault:
        fault.setattr(journal, "append_jsonl", cut)
        publication.settle_terminal_projection(root, tid)
    frozen = obligations.members(root, "project_letters")[tid]["journal"]["rows"]
    assert len(frozen) == 4 and _rows() == frozen[:1]
    # The same task can write a different note. Neither that note nor a new folder
    # and a changed board can stand for the original second row.
    assert journal.append_journal_milestone("garden", "note", "Independent", task_id=tid)
    projects.update_project(root, "garden", working_dir=str(folder))
    board.clear()
    for _ in range(2):
        publication.reconcile_terminal_projections(root)
    rows = _rows()
    assert rows[1]["text"] == "Independent" and rows[:1] + rows[2:] == frozen
    assert not obligations.members(root, "project_letters") and len(room.sent) == 1


def test_export_after_last_project_payment_cannot_restore_it(room):
    from ouroboros import store_import
    from ouroboros.store_switch import _retire

    root, tid = room.root, "exported"
    _end(root, tid, project_id="garden", chat_id=room.chat)
    _close(root, tid)
    path = store_import.set_file_path(root, "project_letters")
    store_import.export_facts(root)
    assert json.loads(path.read_bytes()) == obligations.members(root, "project_letters")
    assert tid in json.loads(path.read_bytes())
    _retire(root)
    assert store_import.ensure_current_store(root, with_children=False)["status"] == "completed"
    assert tid in obligations.members(root, "project_letters")
    publication.settle_terminal_projection(root, tid)
    assert not obligations.members(root, "project_letters")
    store_import.export_facts(root)
    assert json.loads(path.read_bytes()) == {}
    _retire(root)
    assert store_import.ensure_current_store(root, with_children=False)["status"] == "completed"
    publication.reconcile_terminal_projections(root)
    assert not obligations.members(root, "project_letters")
    assert [r["task_id"] for r in _rows()] == [tid] and len(room.sent) == 1


@pytest.mark.parametrize("when", ["2025-01-01", "2026-01-01"])
def test_live_delayed_and_router_writers_do_not_move_a_newer_pointer_back(room, monkeypatch, when):
    from ouroboros import server_routing_context as routing

    root, pid = room.root, "garden"
    write_task_result(root, "first", "completed", project_id=pid, ts=when)
    write_task_result(root, "last", "completed", project_id=pid, ts="2026-01-01")
    ctx = SimpleNamespace(DRIVE_ROOT=root)
    update = projects.update_project

    def while_healing(*args, **kwargs):
        update(root, pid, last_task_result_id="last")
        return update(*args, **kwargs)

    reads = []

    def first_only(root, *, limit=None, project_id):
        reads.append((project_id, limit))
        return ["first"]

    with monkeypatch.context() as race:
        race.setattr(projects, "update_project", while_healing)
        race.setattr("ouroboros.task_store.newest_root_ids", first_only)
        assert routing._latest_project_task_result(ctx, pid)["task_id"] == "first"
    assert projects.get_project(root, pid)["last_task_result_id"] == "last"
    assert reads == [(pid, 1)]
    update(root, pid, last_task_result_id="first")
    update(root, pid, last_task_result_id="first", recovered_result_at=when)
    assert projects.get_project(root, pid)["last_task_result_id"] == "last"


def test_foreign_replica_stop_and_historical_enrichment_create_no_project_duty(room):
    root, tid = room.root, "seed"
    child = headless.prepare_task_drive(root, tid, "empty")
    fields = {"project_id": "plot", "drive_root": str(child), "budget_drive_root": str(root)}
    write_task_result(root, tid, "running", task_attempt=2, **fields)
    write_task_result(child, tid, "running", task_attempt=1, **fields)
    _end(child, tid, _attempt=1, **fields)
    headless.copy_child_task_result(root, {"id": tid, **fields})
    assert load_task_result(root, tid)["status"] == "running"
    _end(root, tid, _attempt=1, project_id="garden")
    assert load_task_result(root, tid)["status"] == "running"
    write_task_result(root, tid, "cancelled", result="Stopped.")
    headless.copy_child_task_result(root, {"id": tid, **fields})
    assert load_task_result(root, tid)["status"] == "cancelled"
    _end(root, "helper", parent_task_id=tid, root_task_id=tid, delegation_role="subagent", project_id="plot")
    _end(root, "stopped", project_id="plot", _skip_post_task_synthesis=True)
    write_task_result(root, "history", "completed", project_id="garden", result="Earlier",
                      root_phase_checkpoint={"post_task_synthesis": "completed"})
    write_task_result(root, "history", "completed", focus="enrichment")
    assert not obligations.members(root, "project_letters")
    assert not _rows("plot") and not _rows()


@pytest.mark.parametrize("split", [False, True])
def test_deployment_hold_keeps_the_project_journal_without_a_paid_phase(room, monkeypatch, split):
    from ouroboros import deployment_extensions
    from supervisor import worker_process
    from tests._post_task_synthesis import _stubbed_stages

    root, tid = room.root, "held"
    drive = headless.prepare_task_drive(root, tid, "empty") if split else root
    task = {"id": tid, "type": "task", "root_task_id": tid, "project_id": "garden", "chat_id": room.chat,
            "_attempt": 1, "drive_root": str(drive), "budget_drive_root": str(root)}
    env = SimpleNamespace(drive_root=drive, drive_path=drive.joinpath, repo_dir=root)
    actor = SimpleNamespace(env=env, memory=None, llm=None)
    calls, live = [], []
    _stubbed_stages(monkeypatch, calls)
    monkeypatch.setattr(deployment_extensions, "hold_reason", lambda: deployment_extensions.HOLD_REASON)
    monkeypatch.setattr(deployment_extensions, "hold_text", lambda: "Required extension missing.")
    monkeypatch.setattr(pipeline, "in_worker_process", lambda: True)
    events = worker_process._run_task_body(actor, task, str(drive), SimpleNamespace(put=live.append))
    assert [e["status"] for e in events if e["type"] == "task_done"] == ["failed"]
    if split:
        assert not obligations.members(drive, "project_letters")
        assert not headless.prepare_terminal_task_files(root, task)["error"]
    row = load_task_result(root, tid, strict=True)
    assert (row["status"], row["reason_code"]) == ("failed", deployment_extensions.HOLD_REASON)
    assert row["root_phase_checkpoint"] == {
        "project_result": None, "post_task_synthesis": "degraded",
        "post_task_stop_reason": "deployment_requirement_unmet:skipped=memory_fallback_draft,promotion"}
    assert obligations.members(root, "project_letters")[tid]["attempt"] == task_attempt_witness(row)
    final, = [e for e in live if e["type"] == "send_message"]
    assert terminal_delivery.register_delivery(root, final["delivery_id"], strict=True, emitted=final)
    assert pipeline.recover_pending_root_post_task_synthesis(root) == 0
    publication.reconcile_terminal_projections(root)
    assert calls == ["facts"]
    assert [(r["task_id"], r["kind"]) for r in _rows()] == [(tid, "blocked")]
    assert projects.get_project(root, "garden")["last_task_result_id"] == tid
    assert not obligations.members(root, "project_letters")


def test_deployment_hold_before_a_split_root_uses_resume_keeps_the_pause(room, monkeypatch):
    from ouroboros import deployment_extensions
    from supervisor import worker_process
    from tests.test_retry_resume import _granted_start

    root = room.root
    env, task = _granted_start(root, monkeypatch, split=True, helper=False)
    task.update(project_id="garden", chat_id=room.chat)
    before = load_task_result(root, task["id"], strict=True)
    letters = obligations.members(root, "project_letters")
    monkeypatch.setattr(deployment_extensions, "hold_text", lambda: "Required extension missing.")
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", lambda *a, **kw: pytest.fail("unused Resume"))
    with pytest.raises(RuntimeError, match="unconsumed grant"):
        worker_process._held_terminal(SimpleNamespace(env=env, memory=None, llm=None), task, room.bus)
    assert load_task_result(root, task["id"], strict=True) == before
    assert obligations.members(root, "project_letters") == letters and not _rows()
    assert not terminal_delivery.pending_deliveries(root, strict=True)


def test_letter_and_result_commit_together(room, monkeypatch):
    root, tid = room.root, "together"
    write_task_result(root, tid, "running", project_id="garden")
    old = store.Txn.store_task
    reached = []

    def refuse(txn, document, **kwargs):
        if document["task_id"] == tid and document["status"] == "completed":
            reached.append(txn.get_row("project_letters", tid))
            raise store.StoreBusy("write refused", reason="contention")
        return old(txn, document, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(store.Txn, "store_task", refuse)
        assert _end(root, tid, project_id="garden") is None
    assert reached and all(row and row["status"] == "completed" for row in reached)
    assert load_task_result(root, tid)["status"] == "running"
    assert not obligations.members(root, "project_letters") and not _rows()


def test_later_move_does_not_readdress_a_placed_publication(room, monkeypatch):
    root, tid = room.root, "vine"
    _end(root, tid, project_id="plot", chat_id=1)
    _close(root, tid)
    append = journal.append_jsonl

    def move_at_append(*args, **kwargs):
        current = load_task_result(root, tid)
        assert current["root_phase_checkpoint"]["project_result"]["project_id"] == "plot"
        _move(root, tid, from_main=True)
        return append(*args, **kwargs)

    with monkeypatch.context() as race:
        race.setattr(journal, "append_jsonl", move_at_append)
        publication.settle_terminal_projection(root, tid)
    publication.reconcile_terminal_projections(root)
    assert projects.get_project(root, "plot")["last_task_result_id"] == tid
    assert load_task_result(root, tid)["project_id"] == "plot"
    assert len(_rows("plot")) == 1 and not _rows() and not room.sent
