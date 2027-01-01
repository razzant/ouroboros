"""#1315: a due schedule becomes at most one admitted root, on the existing carriers.

Driven through the real ``check_scheduled_tasks`` over an isolated data root: claims,
off-lock preparation, the recheck/admit transaction, each durable boundary failing,
the dispatch barrier, snapshot restore, resource intent and the continuation exemption.
"""
from __future__ import annotations

import pathlib
from types import SimpleNamespace

import pytest

from ouroboros.task_results import list_task_results, load_task_result, write_task_result
from tests._schedule_inputs import _clock, _gateway, _owner_root, _project, _write, q as _q
from tests._store_shared import delete_result, unreadable_result


q = _q


def _row(q, schedule_id="s1", *, intent=None, cron=False, project_id="", chat_id=42, metadata=None, **extra):
    from ouroboros.consciousness_authority import work_kind
    meta = dict(metadata or {})
    if intent is not None:
        meta["resource_intent"] = intent
    trigger = ({"type": "cron", "expr": "* * * * *"} if cron
               else {"type": "once", "run_at": "2000-01-01T00:00:00+00:00"})
    record = {"id": schedule_id, "name": "Follow-up", "enabled": True, "source": "task_followup",
              "trigger": trigger, "task": {"type": "task", "text": f"continue {schedule_id}", "chat_id": chat_id,
                                           **({"project_id": project_id} if project_id else {}), "metadata": meta},
              **({"next_run_at": "2000-01-01T00:00:00+00:00"} if cron else {})}
    q.queue.upsert_scheduled_task({**record, **{k: v for k, v in extra.items() if k != "continuation_of"}},
                                  continuation_of=extra.get("continuation_of"),
                                  writer_kind=work_kind(meta), writer_metadata=meta,
                                  host_followup={"followup_relation": {"kind": "independent"},
                                      "followup_origin": {"task_id": meta.get("origin_task_id", ""),
                                                          "root_task_id": meta.get("origin_root_task_id")
                                                          or meta.get("origin_task_id", "")}})


def _rows(q):
    return {row["id"]: row for row in q.queue.list_scheduled_tasks(q.root)["tasks"]}


_PUBLISHED_AT = "2026-08-01T06:00:00+00:00"


def _store_rows(q, *rows):
    """Put rows on the table exactly as an older release left them, beside the rows already there."""
    from supervisor import queue_schedules

    store = q.queue.load_schedule_store(q.root)
    queue_schedules._write_scheduled_tasks({**store, "tasks": [*(store.get("tasks") or []), *rows]}, q.root)


def _published_owner(q, schedule_id="a1b2c3d4", *, once=False, marks=None, **template):
    """A row in the form the owner's Schedules door stored through v7.5.1 (its CLI ``schedule add`` body plus
    the upsert's clocks): no source, relationship, origin or resource intent. ``template`` adds what that door
    accepted in the task, ``marks`` what a later writer set on the row; a cron row keeps the run history that
    release's scheduler wrote on it."""
    text = "Summarize the morning notes"
    row = {"id": schedule_id, "name": "Morning digest", "description": text, "enabled": True, "timezone": "",
           "trigger": ({"type": "once", "run_at": "2000-01-01T00:00:00+00:00"} if once
                       else {"type": "cron", "expr": "0 9 * * *"}),
           "task": {"type": "task", "text": text, "description": text, **template},
           "created_at": _PUBLISHED_AT, "updated_at": _PUBLISHED_AT, "next_run_at": "2000-01-01T00:00:00+00:00",
           **(marks or {})}
    if not once:
        write_task_result(q.root, "earlier-run", "completed", chat_id=template.get("chat_id", 1))
        row.update(last_run_at="2026-08-02T09:00:00+00:00", last_task_id="earlier-run")
    _store_rows(q, row)
    return row


def _followup_v744(q, *, origin="origin1", chat_id=1):
    """A follow-up in the form the task tool stored through v7.4.4, as that release's Activity toggle wrote it
    back: its top-level ``source`` lost, its template's own source and origin kept."""
    text = "Check the ledger again"
    row = {"id": f"followup-{origin}-0a1b2c", "name": f"Follow-up of task {origin}", "description": text,
           "enabled": True, "timezone": "", "trigger": {"type": "once", "run_at": "2000-01-01T00:00:00+00:00"},
           "task": {"type": "task", "text": text, "description": text, "chat_id": chat_id, "metadata": {
               "source": "task_followup", "origin_task_id": origin, "origin_root_task_id": origin}},
           "created_at": _PUBLISHED_AT, "updated_at": _PUBLISHED_AT, "next_run_at": "2000-01-01T00:00:00+00:00"}
    _store_rows(q, row)
    return row


def test_one_occurrence_one_receipt_with_the_room_address(q, monkeypatch):
    frames = []
    monkeypatch.setattr("supervisor.worker_chat_lane._broadcast_task_named", frames.append)
    _row(q, intent={"kind": "system_repo"})
    q.queue.check_scheduled_tasks()
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    receipt = load_task_result(q.root, task["id"])
    admission = receipt["schedule_admission"]
    assert receipt["status"] == "scheduled" and receipt["chat_id"] == 42  # never the hidden chat 0
    # The schedule's name is the run's authored name from admission on: history and the task API read it here.
    assert receipt["title"] == receipt["suggested_name"] == task["title"] == "Follow-up"
    assert frames == [{"type": "task_named", "task_id": task["id"], "suggested_name": "Follow-up"}]  # the live card is born named
    assert (admission["status"], admission["dispatch"]) == ("accepted", "none")
    assert task["metadata"]["schedule_occurrence"]["token"] == admission["token"]
    row = _rows(q)["s1"]
    assert row["occurrence"]["phase"] == "admitted" and row["enabled"] is False and row["completed_at"]


@pytest.mark.parametrize("write_snapshot", [True, False])
def test_final_schedule_snapshot_has_its_own_q_phase(q, monkeypatch, write_snapshot):
    import json
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from supervisor import queue_publication
    from supervisor.loop_load import MeasuredRLock

    lock = MeasuredRLock()
    monkeypatch.setattr(q.queue, "_queue_lock", lock)
    # Ordinary marks are deferred; the real final barrier still writes synchronously.
    monkeypatch.setattr(queue_publication, "_PUBLISHER", threading.current_thread())
    _row(q, intent={"kind": "system_repo"})
    lock.drain()
    at_write, release_write = threading.Event(), threading.Event()
    atomic_write = q.queue.atomic_write_text
    writes = []

    def write(path, text):
        if path == q.queue.QUEUE_SNAPSHOT_PATH and json.loads(text).get("reason") == "scheduled_tasks":
            writes.append(lock._is_owned())
            at_write.set()
            if not release_write.wait(10):
                raise TimeoutError("the test did not release its snapshot writer")
            if not write_snapshot:
                return False
        return atomic_write(path, text)

    monkeypatch.setattr(q.queue, "atomic_write_text", write)
    with ThreadPoolExecutor(max_workers=1) as pool:
        tick = pool.submit(q.queue.check_scheduled_tasks)
        try:
            assert at_write.wait(10)
            # A phase is published only with its ended outer hold. This diagnostic
            # slice also proves that the old Q contention is still present.
            overlap = lock.acquire(blocking=False)
            if overlap:
                lock.release()
            assert not overlap
            before = lock.drain().get("longest_schedule_hold", {}).get("phases", {})
            assert "queue_snapshot_publish" not in before
        finally:
            release_write.set()
        tick.result(timeout=10)

    assert writes == [True]
    phases = lock.drain()["longest_schedule_hold"]["phases"]
    assert phases["table_write"]["count"] == 1  # in this admission hold, not the earlier claim pass
    final = phases["queue_snapshot_publish"]
    assert (final["count"], final["failed"]) == (1, int(not write_snapshot))
    occurrence = _rows(q)["s1"]["occurrence"]
    receipt = load_task_result(q.root, occurrence["task_id"])["schedule_admission"]
    assert (occurrence["phase"], receipt["token"], receipt["dispatch"]) == (
        "admitted", occurrence["token"], "none",
    )
    assert [task["id"] for task in q.pending] == ([occurrence["task_id"]] if write_snapshot else [])


def test_capacity_waits_on_the_row_without_phantom_roots(q, monkeypatch):
    from ouroboros import consciousness_allowance
    from supervisor import state

    # The wake row is the mind's own work: confirm the switch On, so the cap (not own time) holds it.
    state.update_state(lambda st: st.update(bg_consciousness_enabled=True), confirm=("bg_consciousness_enabled",))
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_MAX_TASKS", "1")
    monkeypatch.setattr(consciousness_allowance, "allowance_window", lambda _root: {
        "status": "available", "limit_usd": 10.0, "settled_usd": 0.0, "accounted_usd": 0.0, "unknown_unmetered": 0, "resets_at": ""})
    q.pending.append({"id": "live-wake", "delegation_role": "root", "metadata": {"initiator": "consciousness"}})
    _row(q, intent={"kind": "system_repo"}, metadata={"initiator": "consciousness"})
    for _ in range(3):
        q.queue.check_scheduled_tasks()
    row = _rows(q)["s1"]
    assert row["hold"]["reason"] == "consciousness_task_limit" and not row.get("failure_count")
    assert not list((q.root / "task_results").glob("*.json"))  # no failed root, ever
    held_task = row["occurrence"]["task_id"]
    token = row["occurrence"]["token"]
    assert row["occurrence"]["phase"] == "claimed"
    # Reconstruct the live queue; the persisted claim carries recovery across boot.
    q.pending = []
    q.queue.init(q.root)
    q.queue.init_queue_refs(q.pending, {}, {"value": 0})
    for _ in range(3):
        q.queue.check_scheduled_tasks()
    assert [task["id"] for task in q.pending] == [held_task]  # the SAME occurrence runs
    receipt = load_task_result(q.root, held_task)["schedule_admission"]
    assert receipt["token"] == token and receipt["dispatch"] == "none"
    assert "admission" not in _rows(q)["s1"]["occurrence"]


def test_a_named_continuation_is_outside_the_cap_but_not_outside_money(q, monkeypatch):
    from ouroboros import consciousness_allowance
    from supervisor import state

    # The wake rows are the mind's own work: confirm the switch On, so the cap and the money window decide.
    state.update_state(lambda st: st.update(bg_consciousness_enabled=True), confirm=("bg_consciousness_enabled",))
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_MAX_TASKS", "1")
    window = {"status": "available", "limit_usd": 10.0, "settled_usd": 0.0, "accounted_usd": 0.0, "unknown_unmetered": 0, "resets_at": ""}
    monkeypatch.setattr(consciousness_allowance, "allowance_window", lambda _root: dict(window))
    q.pending.append({"id": "live-wake", "delegation_role": "root", "metadata": {"initiator": "consciousness"}})
    wake = {"initiator": "consciousness"}
    _row(q, "cont", intent={"kind": "system_repo"}, metadata=wake, continuation_of={"task_id": "t0"})
    _row(q, "spont", intent={"kind": "system_repo"}, metadata=wake)
    # A payload cannot author the host fact.
    q.queue.upsert_scheduled_task({**_rows(q)["spont"], "continuation_of": {"task_id": "forged"}},
                                  writer_kind="consciousness", writer_metadata=wake)
    assert "continuation_of" not in _rows(q)["spont"]
    q.queue.check_scheduled_tasks()
    rows = _rows(q)
    assert [t["id"] for t in q.pending if t["id"] != "live-wake"] == [rows["cont"]["occurrence"]["task_id"]]
    assert rows["spont"]["hold"]["reason"] == "consciousness_task_limit"
    assert q.queue.live_consciousness_root_count() == 1  # the continuation is not counted
    window.update(status="exhausted", settled_usd=10.0, accounted_usd=10.0)
    _row(q, "cont2", intent={"kind": "system_repo"}, metadata=wake, continuation_of={"task_id": "t0"})
    q.queue.check_scheduled_tasks()
    assert _rows(q)["cont2"]["hold"]["reason"] == "consciousness_allowance_exhausted"


@pytest.mark.parametrize("case", ["room_current", "room_folderless", "explicit_kept", "explicit_gone",
                                  "explicit_none", "registry_unreadable"])
def test_resource_intent_is_resolved_at_admission(q, tmp_path, case):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    if case == "room_current":
        _project(q, folder=old)
        _row(q, intent={"kind": "room_default", "project_id": "proj"}, project_id="proj")
        from ouroboros.projects_registry import update_project

        update_project(q.root, "proj", working_dir=str(new))  # rebound before the occurrence
    elif case == "room_folderless":
        _project(q)
        _row(q, intent={"kind": "room_default", "project_id": "proj"}, project_id="proj")
    elif case in {"explicit_kept", "explicit_gone"}:
        _project(q, folder=new)
        _row(q, intent={"kind": "explicit_resource", "root": str(old)}, project_id="proj")
        if case == "explicit_gone":
            old.rmdir()
    elif case == "explicit_none":
        _project(q, folder=new)
        _row(q, intent={"kind": "explicit_none", "project_id": "proj"}, project_id="proj")
    else:
        _project(q, folder=new)
        _row(q, intent={"kind": "room_default", "project_id": "proj"}, project_id="proj")
        (q.root / "state" / "projects.json").write_text("{not json", encoding="utf-8")
    q.queue.check_scheduled_tasks()
    row = _rows(q)["s1"]
    if case == "registry_unreadable":
        assert q.pending == [] and row["hold"]["reason"] == "registry_unreadable"
        assert not list((q.root / "task_results").glob("*.json"))
        return
    [task] = q.pending
    expected = {"room_current": new, "explicit_kept": old, "explicit_gone": old}.get(case)
    assert task.get("workspace_root", "") == (str(expected.resolve()) if expected else "")
    if expected:
        assert task["workspace_mode"] == "external" and task["memory_mode"] == "forked"
        assert pathlib.Path(task["drive_root"]).is_dir()
    # A known folder that is merely gone starts as the same address and says so (#1799).
    assert ("workspace_availability" in task["metadata"]) == (case == "explicit_gone")
    assert task["metadata"]["resource_intent"]["kind"] == {
        "room_current": "room_default", "room_folderless": "room_default", "explicit_gone": "explicit_resource",
        "explicit_kept": "explicit_resource", "explicit_none": "explicit_none"}[case]


def _phone_room(q, folder=None):
    chat = _project(q, folder=folder)["chat_id"]
    write_task_result(q.root, "phone", "running", chat_id=chat, metadata={
        "source": "skill:telegram", "client_message_id": f"tg:123:{chat}:8"})
    return chat


def _admitted_followup(q):
    [live] = q.pending
    saved = load_task_result(q.root, live["id"], strict=True, body_only=True)
    return live["id"], (live, saved, saved["schedule_admission"]["task"])


@pytest.mark.parametrize("moved", [False, True])
def test_followup_freezes_the_room_decision_at_preparation_not_claim(q, monkeypatch, moved):
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.room_membership import reply_project, reply_rooms
    from supervisor import schedule_occurrence as occurrences

    chat = _phone_room(q)
    write_task_result(q.root, "caller", "running", chat_id=chat, project_id="proj", metadata={
        "objective_author": {"kind": "task", "task_id": "phone"}})
    _row(q, intent={"kind": "explicit_none", "project_id": "proj"}, chat_id=chat, project_id="proj",
         metadata={"origin_task_id": "caller", "origin_root_task_id": "caller"})
    real = occurrences.prepare

    def move():
        bind_task_to_project(q.root, "caller", "proj", chat, origin={"absent": "system"})

    def prepare(claim):
        if moved:
            move()
        return real(claim)

    monkeypatch.setattr(occurrences, "prepare", prepare)
    q.queue.check_scheduled_tasks()
    if not moved:
        move()
    tid, records = _admitted_followup(q)
    for record in records:
        assert record["metadata"]["schedule_occurrence"]["room_proven"] is moved
        assert reply_project(reply_rooms(q.root, [tid]), tid, record=record) == (chat if moved else 0)
    assert reply_project(reply_rooms(q.root, [tid]), tid) == (chat if moved else 0)


@pytest.mark.parametrize("rewrite", [False, True])
def test_retimed_legacy_followup_recovers_the_folder_without_a_reply_room(q, tmp_path, rewrite):
    from ouroboros.room_membership import OpeningUnavailable, reply_project, reply_rooms
    from ouroboros.work_reply import received_place

    folder = tmp_path / "ledger"
    folder.mkdir()
    chat = _phone_room(q, folder)
    write_task_result(q.root, "caller", "completed", chat_id=chat, workspace_root=str(folder.resolve()),
                      workspace_mode="external", metadata={"objective_author": {"kind": "task", "task_id": "phone"}})
    row = _followup_v744(q, origin="caller", chat_id=chat)
    trigger = {"type": "once", "run_at": "2000-01-02T00:00:00+00:00"}
    fields = {"trigger": trigger}
    if rewrite:
        write_task_result(q.root, "editor", "running", chat_id=chat, project_id="proj")
        fields["objective"] = "Check the monthly statement"
    edit = q.queue.patch_scheduled_task(row["id"], fields, reason="retime", actor="agent:schedule_update",
                                        task_id="editor" if rewrite else "")
    assert edit["status"] == "updated" and not edit.get("source")
    if rewrite:
        assert edit["task"]["metadata"]["objective_author"]["task_id"] == "editor"
    q.queue.check_scheduled_tasks()
    tid, records = _admitted_followup(q)
    for record in records:
        assert (record["chat_id"], record["project_id"]) == (chat, "proj")
        assert record["metadata"]["resource_intent"]["recovered_from"] == "caller"
        assert record["metadata"]["schedule_occurrence"]["room_proven"] is False
    rooms = reply_rooms(q.root, [tid])
    for record in (*records, None):
        with pytest.raises(OpeningUnavailable):
            reply_project(rooms, tid, record=record)
    assert received_place(q.root, tid) is None


def test_followup_records_the_room_selected_by_enqueue_after_a_phone_move(q, monkeypatch):
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from ouroboros.room_membership import reply_project, reply_rooms
    from ouroboros.work_reply import received_place
    from supervisor import schedule_occurrence as occurrences

    chat = _phone_room(q)
    _row(q, intent={"kind": "system_repo"}, chat_id=chat, metadata={"origin_task_id": "phone"})
    real = occurrences.prepare

    def prepare_then_move(claim):
        prepared = real(claim)
        assert not prepared["task"].get("project_id")
        assert prepared["task"]["metadata"]["resource_intent"]["kind"] == "system_repo"
        move_task_to_project(q.root, "phone", "proj", origin={"absent": "mid_task_no_origin"},
                             basis=placement_basis(q.root, "phone", "proj"), running=q.queue.RUNNING, pending=q.pending)
        return prepared

    monkeypatch.setattr(occurrences, "prepare", prepare_then_move)
    q.queue.check_scheduled_tasks()
    tid, records = _admitted_followup(q)
    rooms = reply_rooms(q.root, [tid])
    for record in records:
        assert (record["chat_id"], record["project_id"]) == (chat, "proj")
        assert record["metadata"]["schedule_occurrence"]["room_proven"] is True
        assert reply_project(rooms, tid, record=record) == chat
    assert reply_project(rooms, tid) == chat
    assert received_place(q.root, tid) == [str(chat), "proj"]


@pytest.mark.parametrize(("named", "project_id"), [("source", "ledger"), ("workspace_root", "ledger"), ("workspace_root", "")],
                         ids=["source", "workspace_root", "workspace_root-in-main"])
def test_a_start_that_names_a_folder_and_opts_its_task_out_records_no_folder_for_its_followup(
        q, tmp_path, monkeypatch, named, project_id):
    """``workspace='none'`` outranks a folder the same start names: the task runs without one, so the choice recorded
    for it, and carried by its follow-up, is no folder. An explicit folder with no address could never come due."""
    import queue as bus

    from ouroboros.projects_registry import get_project
    from ouroboros.tools.control_routing import _start_task
    from ouroboros.tools.followup import _handle_schedule_followup
    from ouroboros.tools.registry import ToolContext
    from supervisor import workers
    from supervisor.events import _handle_promote_chat_to_task

    folder, events, prepared = tmp_path / "ledger-folder", [], bus.Queue()
    folder.mkdir()
    monkeypatch.setattr(workers, "DRIVE_ROOT", q.root)
    monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace()})
    monkeypatch.setattr(workers, "get_event_q", lambda **_kw: prepared)
    host = SimpleNamespace(DRIVE_ROOT=q.root, REPO_DIR=workers.REPO_DIR, WORKERS=workers.WORKERS, PENDING=q.pending,
                           bridge=None, append_jsonl=lambda *_a, **_kw: None, enqueue_task=q.queue.enqueue_task,
                           persist_queue_snapshot=q.queue.persist_queue_snapshot,
                           load_state=lambda: {"owner_chat_id": 1})
    caller = ToolContext(repo_dir=workers.REPO_DIR, drive_root=q.root, task_id="caller", current_chat_id=1,
                         pending_events=events)
    _start_task(caller, "Write the ledger report", title="Ledger report", project_id=project_id, workspace="none",
                **{named: str(folder)})
    [event] = events
    outcome = _handle_promote_chat_to_task(event, host)
    if named == "source":
        assert outcome["status"] == "preparing", outcome
        outcome = _handle_promote_chat_to_task(prepared.get(timeout=60), host)
    assert outcome["status"] == "scheduled", outcome

    [root] = q.pending
    worker = ToolContext(repo_dir=workers.REPO_DIR, drive_root=q.root, task_id=root["id"], current_chat_id=root["chat_id"],
                         task_metadata=root["metadata"], project_id=root.get("project_id") or "")
    reply = _handle_schedule_followup(worker, objective="Check the ledger again", run_at="2000-01-01T00:00:00+00:00",
                                      relation="independent")
    assert reply.startswith("FOLLOWUP_SCHEDULED"), reply
    q.queue.check_scheduled_tasks()
    [row] = _rows(q).values()
    assert not row.get("hold"), row["hold"]
    [_root, due] = q.pending
    assert not root.get("workspace_root") and not due.get("workspace_root")
    assert root["metadata"]["resource_intent"] == due["metadata"]["resource_intent"] == (
        {"kind": "explicit_none", "project_id": project_id} if project_id else {"kind": "system_repo"})
    if named == "source":  # the Project still gets the folder its source names
        assert get_project(q.root, project_id)["working_dir"] == str(folder.resolve())


@pytest.mark.parametrize("origin", ["external_workspace", "missing", "bound_to_project"])
def test_a_legacy_followup_recovers_only_from_its_origin_record(q, tmp_path, origin):
    from ouroboros.task_results import write_task_result

    folder = tmp_path / "ext"
    folder.mkdir()
    if origin == "external_workspace":
        write_task_result(q.root, "origin1", "completed", workspace_root=str(folder), workspace_mode="external")
    elif origin == "main":
        write_task_result(q.root, "origin1", "completed", chat_id=1)  # destination alone is no workspace authority
    elif origin == "unaddressed":
        write_task_result(q.root, "origin1", "completed")  # bare absence proves nothing
    elif origin == "bound_to_project":
        from ouroboros.projects_registry import bind_task_to_project

        _project(q)
        write_task_result(q.root, "origin1", "completed", chat_id=1)
        bind_task_to_project(q.root, "origin1", "proj", origin={"absent": "system"})
    elif origin == "project_without_folder":
        write_task_result(q.root, "origin1", "completed", project_id="proj")
    _row(q, metadata={"origin_task_id": "origin1"})
    q.queue.check_scheduled_tasks()
    if origin in {"missing", "main", "project_without_folder", "unaddressed", "bound_to_project"}:
        assert q.pending == [] and _rows(q)["s1"]["hold"]["reason"] == "resource_intent_unknown"
        return
    [task] = q.pending
    if origin == "external_workspace":
        assert task["workspace_root"] == str(folder.resolve())
        assert task["metadata"]["resource_intent"]["recovered_from"] == "origin1"
    else:
        assert not task.get("workspace_root") and task["metadata"]["resource_intent"]["kind"] == "system_repo"


@pytest.mark.parametrize("form,shape", [
    *((form, "published") for form in ("main_cron", "main_once", "room_named", "room_folderless", "room_chat_only")),
    *((form, shape) for shape in ("chosen_id", "empty_task_id", "owner_metadata", "owner_source") for form in ("main_cron", "room_named")),
])
def test_a_published_owner_door_row_runs_in_place_under_that_doors_rule(q, tmp_path, form, shape):
    """Before v7.6.0 the owner's door stamped no resource intent. Such a row fires again under its own id,
    history and result room, with that door's resource: Main's system repo, or the room its task names.
    That door kept the id and template metadata it was sent; its ``source=owner`` and relationship stamp
    reached development builds days before its intent stamp."""
    folder = tmp_path / "room-folder"
    folder.mkdir()
    room = _project(q, folder=None if form == "room_folderless" else folder)
    template = {"room_named": {"project_id": "proj"}, "room_folderless": {"project_id": "proj"},
                "room_chat_only": {"chat_id": room["chat_id"]}}.get(form, {})
    if shape == "owner_metadata":
        template["metadata"] = {"source": "owner"}
    marks = ({"source": "owner", "followup_relation": {"kind": "independent", "revision": "r1"}}
             if shape == "owner_source" else None)
    owner_id = {"chosen_id": "followup-invoices", "empty_task_id": "followup--0a1b2c"}.get(shape, "a1b2c3d4")
    published = _published_owner(q, owner_id,
                                 once=form == "main_once", marks=marks, **template)
    q.queue.check_scheduled_tasks()
    q.queue.check_scheduled_tasks()  # a repeat pass adds nothing
    [task] = q.pending
    row = _rows(q)[published["id"]]
    assert not row.get("hold") and row["occurrence"]["task_id"] == task["id"]
    assert task["metadata"]["schedule_id"] == published["id"]
    assert load_task_result(q.root, task["id"])["schedule_admission"]["token"] == row["occurrence"]["token"]
    # The definition stays what that door wrote: the recovered intent rides the occurrence's task alone.
    stored = ("task", "created_at", "source", "followup_relation")
    assert {key: row.get(key) for key in stored} == {key: published.get(key) for key in stored}
    in_room = form in {"room_named", "room_folderless"}
    assert task["metadata"]["resource_intent"] == {**({"kind": "room_default", "project_id": "proj"} if in_room
                                                       else {"kind": "system_repo"}), "recovered_from": "owner_door"}
    assert task["chat_id"] == (room["chat_id"] if form == "room_chat_only" else 1)  # its room, else the owner's
    # A room's chat address alone never selects that room or its folder.
    assert str(task.get("project_id") or "") == ("proj" if in_room else "")
    assert task.get("workspace_root", "") == (str(folder.resolve()) if form == "room_named" else "")
    if form != "main_once":
        assert task["metadata"]["schedule_occurrence"]["previous_task_id"] == "earlier-run"


@pytest.mark.parametrize("case", ["explicit_none", "explicit_resource", "lost_source", "lost_source_origin_proves",
                                  "lost_source_edited", "lost_source_replaced", "skill_id", "foreign_source",
                                  "template_source", "relation_only", "no_template"])
def test_only_an_owner_door_row_takes_that_doors_rule(q, tmp_path, case):
    """A recorded intent outranks that rule, and no other writer's row, with or without its marks, gets it."""
    folder, other = tmp_path / "room-folder", tmp_path / "other-folder"
    folder.mkdir()
    other.mkdir()
    _project(q, folder=folder)
    if case.startswith("explicit"):
        intent = ({"kind": "explicit_none", "project_id": "proj"} if case == "explicit_none"
                  else {"kind": "explicit_resource", "root": str(other)})
        _published_owner(q, once=True, project_id="proj", metadata={"resource_intent": intent})
        q.queue.check_scheduled_tasks()
        [task] = q.pending
        assert task["metadata"]["resource_intent"] == intent  # as recorded: nothing recovered
        assert task.get("workspace_root", "") == ("" if case == "explicit_none" else str(other.resolve()))
        return
    if case.startswith("lost_source"):
        sid = _followup_v744(q)["id"]
        if case == "lost_source_origin_proves":
            write_task_result(q.root, "origin1", "completed", workspace_root=str(other), workspace_mode="external")
        elif case == "lost_source_edited":
            # A later agent edit normalizes the template (its origin ids go, its own source stays); the owner then
            # turns it off and on again: neither writer is the door that made it.
            assert q.queue.patch_scheduled_task(sid, {"objective": "Check the ledger once more"}, reason="edit",
                                                actor="agent:schedule_update")["status"] == "updated"
            assert _rows(q)[sid]["task"]["metadata"]["source"] == "task_followup"
            assert "origin_task_id" not in _rows(q)[sid]["task"]["metadata"]
            for action in ("disable", "restore"):
                assert q.queue.mutate_scheduled_task(action, sid, reason="owner", actor="owner:gateway",
                                                     writer_kind="owner")["ok"]
        elif case == "lost_source_replaced":
            # A replacement drops the template stamp. The retained lookup alone proves no resource.
            with _gateway(q.root) as client:
                response = client.post("/api/schedules", json={
                    "id": sid, "name": "Ledger", "trigger": {"type": "once", "run_at": "2000-01-01T00:00:00Z"},
                    "task": {"type": "task", "text": "Ledger", "chat_id": 1},
                })
            assert response.status_code == 200 and response.json()["ok"], response.text
            assert "source" not in str(_rows(q)[sid]["task"].get("metadata"))
    else:
        sid = "skill-weekly-report" if case == "skill_id" else "a1b2c3d4"
        marks = {"foreign_source": {"source": "migration_import"},
                 "relation_only": {"followup_relation": {"kind": "independent"}}}.get(case)
        template = {"metadata": {"source": "task_followup"}} if case == "template_source" else {}
        row = _published_owner(q, sid, once=True, marks=marks, **template)
        if case == "no_template":
            from supervisor import queue_schedules

            store = q.queue.load_schedule_store(q.root)
            queue_schedules._write_scheduled_tasks({**store, "tasks": [
                {key: value for key, value in row.items() if key != "task"}]}, q.root)
    q.queue.check_scheduled_tasks()
    if case == "lost_source_origin_proves":  # the origin's own record wins
        [task] = q.pending
        assert task["metadata"]["resource_intent"]["recovered_from"] == "origin1"
        assert task["workspace_root"] == str(other.resolve())
        return
    assert q.pending == [] and _rows(q)[sid]["hold"]["reason"] == "resource_intent_unknown"
    assert "resource_intent" not in str(_rows(q)[sid].get("task"))


@pytest.mark.parametrize("door", ["tool", "post", "post-hidden", "python"])
def test_edit_of_a_followup_with_lost_source_recovers_only_its_proven_folder(q, tmp_path, monkeypatch, door):
    import datetime
    import json

    from ouroboros.cancel_intents import request_cancel
    from ouroboros.owner_pause import install_fence
    from ouroboros.owner_words import SCHEDULE_TEXT, scheduled_text_items
    from ouroboros.tools.followup import _manage_schedules

    clock = _clock(monkeypatch)
    folder = tmp_path / "origin-folder"
    folder.mkdir()
    origin = "origin1"
    row = _followup_v744(q, origin=origin)
    write_task_result(q.root, origin, "running", root_task_id=origin,
                      workspace_root=str(folder.resolve()), workspace_mode="external")
    stop = request_cancel(q.root, origin, source="http_single", reason="Stop the origin", requested_by="owner")
    _, paused = install_fence(q.root, origin, request_id="pause-origin")
    assert stop["followup_stop"]["control_id"] and paused
    due = clock.instant + datetime.timedelta(minutes=5)
    chat_id, objective = row["task"]["chat_id"], row["task"]["text"]
    if door == "tool":
        reply = json.loads(_manage_schedules(_owner_root(tmp_path), action="update", schedule_id=row["id"],
                                            reason="Retime the digest", run_at=due.isoformat()))
        assert reply["ok"] and "trigger" in reply["changed_fields"], reply
    elif door == "python":
        row["origin_task_id"] = row["task"]["metadata"].pop("origin_task_id")
        _write(q.root, [row])
        saved = q.queue.upsert_scheduled_task({**row, "origin_task_id": "stale-origin",
            "retarget_recovered_resource": True, "trigger": {"type": "once", "run_at": due.isoformat()}},
            drive_root=q.root)
        assert saved["origin_task_id"] == origin and "retarget_recovered_resource" not in saved
    else:
        with _gateway(q.root) as client:
            listing = client.get("/api/schedules")
            assert listing.status_code == 200, listing.text
            [shown] = listing.json()["tasks"]
            # Echo the old description, not the reserved source metadata.
            template = {key: shown["task"][key] for key in ("type", "text", "description", "chat_id")}
            assert template["description"] == objective
            if door == "post-hidden":
                chat_id = 0
                template["chat_id"] = chat_id
            else:
                objective = template["text"] = "Check the reconciled ledger"

            def save_at(instant):
                response = client.post("/api/schedules", json={
                    "id": row["id"], "name": row["name"], "trigger": {"type": "once", "run_at": instant.isoformat()},
                    "task": template,
                })
                assert response.status_code == 200 and response.json()["ok"], response.text

            save_at(due)
            if door == "post":
                supplier_at = _rows(q)[row["id"]]["task"]["metadata"]["objective_author"]["at"]
                monkeypatch.setattr("supervisor.schedule_lifecycle.utc_now_iso", lambda: clock.instant.isoformat())
                save_at(due)  # retry with the same old description and the same new assignment
            if door == "post-hidden":
                assert _rows(q)[row["id"]]["task"]["chat_id"] == 0
                template.pop("chat_id")  # the second edit never chooses another destination
                save_at(due + datetime.timedelta(minutes=5))
                clock.instant = due  # the first firing point must no longer admit work
                due += datetime.timedelta(minutes=5)
        assert "source" not in (_rows(q)[row["id"]]["task"].get("metadata") or {})
    q.queue.check_scheduled_tasks()
    assert not q.pending
    clock.instant = due
    q.queue.check_scheduled_tasks()
    assert len(q.pending) == 1, _rows(q)[row["id"]]
    [admitted] = q.pending
    result = load_task_result(q.root, admitted["id"])
    receipt = result["schedule_admission"]
    assert (receipt["status"], receipt["due_at"], result["chat_id"]) == ("accepted", due.isoformat(), chat_id)
    for task in (admitted, receipt["task"]):
        meta = task["metadata"]
        assert task["workspace_root"] == str(folder.resolve()) and task["chat_id"] == chat_id
        assert meta["resource_intent"]["recovered_from"] == origin
        assert not meta.get("origin_task_id") and not meta.get("origin_root_task_id")
        assert (meta.get("billing_group") or {}).get("billing_group_id", task["id"]) == task["id"]
        assert not any((meta.get("followup_origin") or {}).values())
        assert (meta.get("objective_author") or {}).get("task_id") != origin
    frozen = receipt["task"]
    [item] = scheduled_text_items(frozen["metadata"], frozen["task_contract"])
    assert (item["source"], item["schedule_id"], item["field"], item["content"]) == (
        SCHEDULE_TEXT, row["id"], "objective", objective)
    assert "supplier_task_id" not in item
    if door == "post":
        assert supplier_at
        assert (item["supplier"], item["supplied_at"]) == ("schedule_api", supplier_at)
        for published in (admitted, frozen, result):
            assert (published.get("objective"), published["description"]) == (objective, row["task"]["description"])


def test_a_spent_published_one_shot_never_fires_again(q):
    """That rule changes only what a firing row runs with: v7.5.1's spent one-shot, even after its owner
    turned it back on, stays history. (Rows that are off or deleted are never claimed at all.)"""
    write_task_result(q.root, "earlier-run", "completed", chat_id=1)
    row = _published_owner(q, once=True, marks={"completed_at": "2026-08-02T09:00:00+00:00", "next_run_at": "",
                                                 "last_run_at": "2026-08-02T09:00:00+00:00",
                                                 "last_task_id": "earlier-run"})
    for _ in range(2):
        q.queue.check_scheduled_tasks()
    assert q.pending == [] and "occurrence" not in _rows(q)[row["id"]]
    assert {result["task_id"] for result in list_task_results(q.root)} == {"earlier-run"}


@pytest.mark.parametrize("change", ["disable", "rebind", "delete"])
def test_a_change_during_prepare_never_launches_the_old_choice(q, tmp_path, monkeypatch, change):
    from supervisor import schedule_occurrence as occurrences

    folder, moved = tmp_path / "f1", tmp_path / "f2"
    folder.mkdir()
    moved.mkdir()
    _project(q, folder=folder)
    _row(q, intent={"kind": "room_default", "project_id": "proj"}, project_id="proj")
    real_prepare = occurrences.prepare

    def prepare_then_change(claimed):
        prepared = real_prepare(claimed)
        if change == "disable":
            q.queue.mutate_scheduled_task("disable", "s1", reason="owner", actor="owner")
        elif change == "edit":
            q.queue.upsert_scheduled_task({**_rows(q)["s1"], "task": {**_rows(q)["s1"]["task"], "text": "edited"}})
        elif change == "rebind":
            from ouroboros.projects_registry import update_project

            update_project(q.root, "proj", working_dir=str(moved))
        else:
            q.queue.mutate_scheduled_task("delete", "s1", reason="owner", actor="owner")
        return prepared

    monkeypatch.setattr(occurrences, "prepare", prepare_then_change)
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and not list((q.root / "task_results").glob("*.json"))
    if change == "delete":
        assert _rows(q)["s1"]["delete_requested_at"]
        assert "occurrence" not in _rows(q)["s1"]
        return
    if change == "rebind":
        assert _rows(q)["s1"]["hold"]["reason"] == "project_routing_fence_changed"
    else:
        assert "occurrence" not in _rows(q)["s1"]  # disabled/edited claims are dropped
    monkeypatch.setattr(occurrences, "prepare", real_prepare)
    q.queue.check_scheduled_tasks()
    if change == "disable":
        assert q.pending == []
    else:
        [task] = q.pending
        assert ("edited" in task["text"]) if change == "edit" else task["workspace_root"] == str(moved.resolve())


def test_each_durable_boundary_failure_reconciles_to_the_same_occurrence(q, monkeypatch):
    import ouroboros.task_results as task_results
    from supervisor import queue_schedules

    _row(q, intent={"kind": "system_repo"})
    # The receipt write fails: nothing stays queued, the row waits on the SAME claim.

    real_result_write = task_results.write_task_result
    monkeypatch.setattr(task_results, "write_task_result", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    q.queue.check_scheduled_tasks()
    row = _rows(q)["s1"]
    assert q.pending == [] and row["hold"]["reason"] == "receipt_failed" and row["occurrence"]["phase"] == "claimed"
    task_id = row["occurrence"]["task_id"]
    monkeypatch.setattr(task_results, "write_task_result", real_result_write)
    # The row write after admission fails: the task is withdrawn; its receipt stands.
    real_table_write = queue_schedules._write_scheduled_tasks
    calls = {"n": 0}

    def flaky_table(data, drive_root=None):
        calls["n"] += 1
        if calls["n"] == 2:  # the admission commit (the claim pass write succeeded)
            raise OSError("table")
        return real_table_write(data, drive_root)

    monkeypatch.setattr(queue_schedules, "_write_scheduled_tasks", flaky_table)
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and load_task_result(q.root, task_id)["schedule_admission"]["dispatch"] == "none"
    monkeypatch.setattr(queue_schedules, "_write_scheduled_tasks", real_table_write)
    # The snapshot reports False: withdrawn again, the row stays admitted.
    monkeypatch.setattr(q.queue, "persist_queue_snapshot", lambda reason="": False)
    q.queue.check_scheduled_tasks()
    assert q.pending == []
    row = _rows(q)["s1"]
    assert row["occurrence"]["task_id"] == task_id and row["occurrence"]["phase"] == "admitted"
    # A later edit is future-only: the admitted occurrence republishes its FROZEN task.
    q.queue.upsert_scheduled_task({**row, "task": {**row["task"], "text": "edited later"}})
    monkeypatch.setattr(q.queue, "persist_queue_snapshot", lambda reason="": True)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    assert task["id"] == task_id and "edited later" not in task["text"]


def test_dispatch_barrier_restore_and_settlement(q, monkeypatch):
    import datetime

    from supervisor import queue_schedules, schedule_time
    from supervisor import schedule_occurrence as occurrences

    class TickTime(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 9, 27, 19, 2, 30, tzinfo=datetime.timezone.utc).astimezone(tz)

    # These two ticks settle ONE occurrence, not a newly due cron minute. Freeze the
    # scheduler's own ``datetime`` names, never the stdlib class: dateutil binds
    # ``datetime`` at import, so a first import under the fake class keeps it for the
    # rest of the worker and every later cron check fails its fromutc() type check.
    clock = SimpleNamespace(datetime=TickTime, timezone=datetime.timezone, timedelta=datetime.timedelta)
    for module in (queue_schedules, occurrences, schedule_time):
        monkeypatch.setattr(module, "datetime", clock)

    _row(q, intent={"kind": "system_repo"}, cron=True)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    assert occurrences.restore_allowed(task) is True  # accepted, never dispatched: may be revived
    stored = load_task_result(q.root, task["id"])
    receipt = stored["schedule_admission"]
    for frozen in ({"id": "another-task"}, None):
        write_task_result(q.root, task["id"], "scheduled", schedule_admission={**receipt, "task": frozen})
        assert occurrences.restore_allowed(task) is False
        assert occurrences.record_dispatch_possible(task) is False
    write_task_result(q.root, task["id"], "scheduled", schedule_admission=receipt)
    assert occurrences.record_dispatch_possible(task) is True
    receipt = load_task_result(q.root, task["id"])
    assert receipt["status"] == "running" and receipt["schedule_admission"]["dispatch"] == "possible"
    assert occurrences.restore_allowed(task) is False  # a stale pending row never replays it
    forged = {**task, "metadata": {**task["metadata"], "schedule_occurrence": {"schedule_id": "s1", "token": "x"}}}
    assert occurrences.record_dispatch_possible(forged) is False  # another token: not dispatched
    # The row reconciles once the task is no longer in flight: the occurrence settles,
    # nothing is re-run, and the one overdue cron point moved to the NEXT FUTURE instant.
    q.pending.clear()
    q.queue.check_scheduled_tasks()
    row = _rows(q)["s1"]
    assert "occurrence" not in row or row["occurrence"]["task_id"] != task["id"]
    assert row["last_task_id"] == task["id"] and row["next_run_at"] > "2026"
    unreadable_result(monkeypatch, task["id"])
    assert occurrences.restore_allowed(task) is False  # unreadable is unknown, never revived


@pytest.mark.parametrize(("kind", "step"), [
    ("once", "queue-entry"), ("once", "before-claim"), ("once", "after-claim"),
    ("cron", "queue-entry"), ("cron", "before-claim"), ("cron", "after-claim"),
    ("uninitialized-cron", "queue-entry"),
])
def test_clock_rollback_delays_new_work_without_losing_its_due_point(q, monkeypatch, kind, step):
    import datetime
    from contextlib import contextmanager

    from supervisor import queue_schedules as schedules, schedule_occurrence as occurrences, schedule_time

    utc = datetime.timezone.utc
    due = datetime.datetime(2026, 12, 13, 12, tzinfo=utc)
    before = due - datetime.timedelta(seconds=1)
    instant = due + datetime.timedelta(seconds=2)
    neighbour = due + datetime.timedelta(seconds=3)

    _row(q, cron=kind != "once", intent={"kind": "system_repo"}, timezone="UTC")
    _row(q, "neighbour", intent={"kind": "system_repo"}, timezone="UTC")
    data = schedules.load_schedule_store(q.root)
    first, second = data["tasks"]
    if kind == "cron":
        first["next_run_at"] = due.isoformat()
    elif kind == "uninitialized-cron":
        first["trigger"]["expr"] = "0 12 * * *"
        first.pop("next_run_at", None)
    else:
        first["trigger"]["run_at"] = due.isoformat()
    second["trigger"]["run_at"] = neighbour.isoformat()
    schedules._write_scheduled_tasks(data, q.root)

    class Clock(datetime.datetime):
        @classmethod
        def now(cls, tz):
            return instant.astimezone(tz)

    fake = SimpleNamespace(datetime=Clock, timezone=datetime.timezone, timedelta=datetime.timedelta)
    monkeypatch.setattr(schedules, "datetime", fake)
    monkeypatch.setattr(occurrences, "datetime", fake)
    transaction, probe, prepare = schedules.schedule_transaction, schedules.own_time_waits, occurrences.prepare

    @contextmanager
    def queue_entry(*args, **kwargs):
        nonlocal instant
        with transaction(*args, **kwargs):
            instant = before
            yield

    def before_claim(record, *args, **kwargs):
        nonlocal instant
        if record["id"] == "s1":
            instant = before
        return probe(record, *args, **kwargs)

    def after_claim(item):
        nonlocal instant
        assert item["occurrence"]["due_at"] == due.isoformat()
        instant = before
        return prepare(item)

    owner, name, hook = {
        "queue-entry": (schedules, "schedule_transaction", queue_entry),
        "before-claim": (schedules, "own_time_waits", before_claim),
        "after-claim": (occurrences, "prepare", after_claim),
    }[step]
    with monkeypatch.context() as patch:
        patch.setattr(owner, name, hook)
        q.queue.check_scheduled_tasks()
    pending_claim = _rows(q)["s1"].get("occurrence")
    assert q.pending == []
    if step == "after-claim":
        assert pending_claim["phase"] == "claimed"
        assert _rows(q)["s1"]["hold"]["reason"] == "occurrence_not_due"
        assert not load_task_result(q.root, pending_claim["task_id"])
        # Re-observe the changed table once; the claim then waits for its exact retry time.
        q.queue.check_scheduled_tasks()
    else:
        assert pending_claim is None
    if kind == "uninitialized-cron":
        assert _rows(q)["s1"]["next_run_at"] == due.isoformat()
    assert not schedule_time.pass_due(q.root, before.timestamp())
    assert schedule_time.pass_due(q.root, due.timestamp())

    instant = due
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    assert task["metadata"]["schedule_occurrence"]["due_at"] == due.isoformat()
    if pending_claim:
        assert task["id"] == pending_claim["task_id"]
    saved = _rows(q)["s1"]
    delta = {"cron": datetime.timedelta(minutes=1), "uninitialized-cron": datetime.timedelta(days=1)}.get(kind)
    assert saved["next_run_at"] == ((due + delta).isoformat() if delta else "")
    instant = before
    q.pending.clear()  # the accepted receipt survives lost queue publication and the clock step
    q.queue.check_scheduled_tasks()
    assert [t["id"] for t in q.pending] == [task["id"]]
    instant = neighbour
    assert schedule_time.pass_due(q.root, neighbour.timestamp())
    q.queue.check_scheduled_tasks()
    assert [t["metadata"]["schedule_id"] for t in q.pending] == ["s1", "neighbour"]


def test_first_bounded_receipt_defers_a_clock_step_back_inside_its_transaction(q, monkeypatch, tmp_path):
    import datetime

    from ouroboros import store
    from supervisor import queue_schedules

    clock = _clock(monkeypatch)
    due = clock.instant + datetime.timedelta(minutes=1)
    end = due + datetime.timedelta(minutes=3)
    before = due - datetime.timedelta(microseconds=1)
    folder = tmp_path / "work"
    folder.mkdir()
    _project(q, folder=folder)
    _row(q, intent={"kind": "explicit_resource", "root": str(folder)}, cron=True,
         project_id="proj", timezone="UTC", until=end.isoformat())
    table = queue_schedules.load_schedule_store(q.root)
    table["tasks"][0]["next_run_at"] = due.isoformat()
    queue_schedules._write_scheduled_tasks(table, q.root)
    clock.instant = due
    real_update = store.update_task
    provisional = []

    def update_task(root, tid, mutate, **kwargs):
        if kwargs.get("last_word") is not None:
            def after_merge(current):
                document = mutate(current)
                [task] = q.pending  # real provisional enqueue and receipt construction already happened
                assert not current and document["schedule_admission"]["due_at"] == due.isoformat()
                assert task["id"] == tid and clock.instant == due
                provisional.append(task)
                clock.instant = before
                return document

            return real_update(root, tid, after_merge, **kwargs)
        return real_update(root, tid, mutate, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store, "update_task", update_task)
        q.queue.check_scheduled_tasks()
    [task] = provisional
    tid, drive = task["id"], pathlib.Path(task["drive_root"])
    row = _rows(q)["s1"]
    claim = row["occurrence"]
    assert not q.pending and not load_task_result(q.root, tid, strict=True)
    assert claim["phase"] == "claimed" and claim["task_id"] == tid and row["next_run_at"] == due.isoformat()
    assert row["hold"]["reason"] == "occurrence_not_due" and row["hold"]["retry_after"] == due.isoformat()
    assert drive.is_dir() and not queue_schedules.load_schedule_store(q.root).get("discarded_preparations")
    q.queue.check_scheduled_tasks()
    assert not q.pending and not load_task_result(q.root, tid, strict=True)

    clock.instant = due
    q.queue.check_scheduled_tasks()
    [accepted] = q.pending
    assert accepted["id"] == tid and pathlib.Path(accepted["drive_root"]) == drive
    receipt = load_task_result(q.root, tid, strict=True)["schedule_admission"]
    assert receipt["token"] == claim["token"] and receipt["due_at"] == due.isoformat()
    q.pending.clear()  # recover the accepted occurrence even below its original firing point
    clock.instant = before
    q.queue.check_scheduled_tasks()
    assert [t["id"] for t in q.pending] == [tid]


def test_running_cron_task_blocks_a_second_due_occurrence(q):
    """Retire the dispatched token while live, but never claim the next point
    until that scheduled root leaves the queue."""
    from supervisor import schedule_occurrence as occurrences

    _row(q, intent={"kind": "system_repo"}, cron=True)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    assert occurrences.record_dispatch_possible(task) is True
    q.pending.clear()
    q.queue.RUNNING[task["id"]] = {"task": task}
    try:
        record = _rows(q)["s1"]
        record["next_run_at"] = "2000-01-02T00:00:00+00:00"
        from supervisor import queue_schedules

        store = q.queue.load_schedule_store(q.root)
        store["tasks"][0] = record
        queue_schedules._write_scheduled_tasks(store, q.root)
        q.queue.check_scheduled_tasks()
        assert q.pending == []
        settled = _rows(q)["s1"]
        assert "occurrence" not in settled
        assert settled["last_task_id"] == task["id"]
        assert settled["next_run_at"] == "2000-01-02T00:00:00+00:00"
    finally:
        q.queue.RUNNING.pop(task["id"], None)


def test_recreated_cron_row_without_last_task_id_still_waits_for_live_root(q, monkeypatch):
    """An owner can recreate a due row while its earlier task is still live.

    The new row has no history fields, but the running root retains schedule_id.
    It must not admit a second root merely because last_task_id disappeared.
    """
    _row(q, intent={"kind": "system_repo"}, cron=True)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    from supervisor import schedule_occurrence as occurrences

    assert occurrences.record_dispatch_possible(task) is True
    q.pending.clear()
    q.queue.RUNNING[task["id"]] = {"task": task}
    try:
        from supervisor import queue_schedules

        removed = q.queue.mutate_scheduled_task(
            "delete", "s1", reason="owner removed reminder", actor="owner:gateway", drive_root=q.root,
        )
        assert removed["changed"] is True
        monkeypatch.setattr("ouroboros.retention.get_gc_retention_days", lambda: 0)
        q.queue.check_scheduled_tasks()
        assert "s1" not in _rows(q)
        _row(q, intent={"kind": "system_repo"}, cron=True)
        assert not _rows(q)["s1"].get("last_task_id")
        assert queue_schedules._schedule_running_or_queued("s1", q.root) is True
        q.queue.check_scheduled_tasks()
        assert q.pending == []
        assert "occurrence" not in _rows(q)["s1"]
        assert _rows(q)["s1"]["next_run_at"] == "2000-01-01T00:00:00+00:00"
    finally:
        q.queue.RUNNING.pop(task["id"], None)


def test_an_unreadable_or_missing_receipt_holds_instead_of_replaying(q, monkeypatch):
    _row(q, intent={"kind": "system_repo"}, cron=True)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    q.pending.clear()
    unreadable = unreadable_result(monkeypatch, task["id"])
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and _rows(q)["s1"]["hold"]["reason"] == "occurrence_result_unreadable"
    unreadable["on"] = False
    delete_result(q.root, task['id'])
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and _rows(q)["s1"]["hold"]["reason"] == "occurrence_evidence_missing"


def test_a_folderless_project_task_defaults_to_its_own_scratch_without_workspace_authority(tmp_path):
    from ouroboros.tool_access import folderless_scratch_dir, resource_root_path
    from ouroboros.tools.control_scheduling import _inherited_workspace_from_active_repo
    from ouroboros.tools.registry import ToolContext

    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    data.mkdir()

    def ctx(task_id, **meta):
        c = ToolContext(repo_dir=repo, drive_root=data, task_id=task_id, project_id=meta.pop("project_id", ""))
        c.task_metadata = meta
        return c

    parent = ctx("parent", project_id="proj", resource_intent={"kind": "room_default", "project_id": "proj"})
    scratch = parent.active_repo_dir()
    assert scratch == resource_root_path(parent, "task_drive") and scratch.is_dir()
    assert _inherited_workspace_from_active_repo(parent, "", "") == ("", "")  # never an inherited workspace
    child = ctx("child", project_id="proj")
    assert child.active_repo_dir() == resource_root_path(child, "task_drive") != scratch  # its OWN scratch
    for main in (ctx("main"), ctx("self", project_id="proj", resource_intent={"kind": "system_repo"}),
                 ctx("room", project_id="proj", _project_room_dir=str(repo))):
        assert folderless_scratch_dir(main) is None
    # The parent's inputs stay readable to the child through the existing lineage rule.
    (scratch / "input.txt").write_text("from the parent", encoding="utf-8")
    from ouroboros.tool_access import build_resolved_resource_binding

    child.task_metadata = {"parent_task_id": "parent", "root_task_id": "parent"}
    binding = build_resolved_resource_binding(child, root="task_drive", operation="read",
                                              path=str(scratch / "input.txt"))
    assert binding.target_path.read_text(encoding="utf-8") == "from the parent"


def test_a_folderless_delegated_run_reads_but_never_writes_through_scratch(tmp_path):
    from ouroboros.subagents import delegated_run_shape
    from ouroboros.tools.delegate_integration import _mutation_authority
    from ouroboros.tools.registry import ToolContext

    (tmp_path / "repo").mkdir()
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data", task_id="t", project_id="proj")
    ctx.task_metadata = {"resource_intent": {"kind": "explicit_none", "project_id": "proj"}}
    readonly, refusal = _mutation_authority(ctx, delegated_run_shape(False, "readonly"))
    assert refusal is None and readonly["capture_mode"] == "none"
    assert pathlib.Path(readonly["target_root"]).parts[-2:] == ("task_drives", "t")  # native separators
    _, refused = _mutation_authority(ctx, delegated_run_shape(True, "workspace_write"))
    assert refused is not None and "workspace_not_active" in refused.text


def test_receipt_and_dispatch_mark_are_monotonic_and_require_committed_identity(q, monkeypatch):
    import ouroboros.task_results as task_results
    from supervisor import schedule_occurrence as occurrences

    _row(q, intent={"kind": "system_repo"}, cron=True)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    occ = _rows(q)["s1"]["occurrence"]
    item = {"schedule_id": "s1", "task": task, "occurrence": occ}
    assert occurrences.record_dispatch_possible(task) is True
    # A late/duplicate receipt never downgrades a possibly-dispatched occurrence.
    assert occurrences._write_receipt(item, _rows(q)["s1"]) is False
    stored = load_task_result(q.root, task["id"])
    assert stored["status"] == "running" and stored["schedule_admission"]["dispatch"] == "possible"
    # A terminal occurrence is never dispatched again through the barrier.
    task_results.write_task_result(q.root, task["id"], "completed", result="done")
    assert occurrences.record_dispatch_possible(task) is False
    # An incomplete writer acknowledgement cannot prove this task's admission.
    _row(q, "s2", intent={"kind": "system_repo"}, cron=True)
    monkeypatch.setattr(task_results, "write_task_result", lambda *_a, **k: {
        "status": "scheduled", "schedule_admission": dict(k.get("schedule_admission") or {})})
    q.pending.clear()
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and _rows(q)["s2"]["hold"]["reason"] == "receipt_failed"


def test_the_allowance_is_read_just_before_admission_not_during_prepare(q, monkeypatch):
    from ouroboros import consciousness_allowance
    from supervisor import schedule_occurrence as occurrences
    from supervisor import state

    # The wake row is the mind's own work: confirm the switch On, so admission reads the allowance itself.
    state.update_state(lambda st: st.update(bg_consciousness_enabled=True), confirm=("bg_consciousness_enabled",))
    window = {"status": "available", "limit_usd": 10.0, "settled_usd": 0.0, "accounted_usd": 0.0, "unknown_unmetered": 0, "resets_at": ""}
    monkeypatch.setattr(consciousness_allowance, "allowance_window", lambda _root: dict(window))
    _row(q, intent={"kind": "system_repo"}, metadata={"initiator": "consciousness"})
    real_prepare = occurrences.prepare

    def prepare_then_spend(claimed):
        prepared = real_prepare(claimed)
        window.update(status="exhausted", settled_usd=10.0, accounted_usd=10.0)  # spent while the prepare ran
        return prepared

    monkeypatch.setattr(occurrences, "prepare", prepare_then_spend)
    q.queue.check_scheduled_tasks()
    assert q.pending == [] and _rows(q)["s1"]["hold"]["reason"] == "consciousness_allowance_exhausted"


def test_deleting_a_row_never_takes_back_an_accepted_occurrence(q, monkeypatch):
    from supervisor import schedule_occurrence as occurrences

    _row(q, intent={"kind": "system_repo"}, cron=True)
    monkeypatch.setattr(q.queue, "persist_queue_snapshot", lambda reason="": False)
    q.queue.check_scheduled_tasks()  # accepted, then withdrawn: the snapshot did not persist
    assert q.pending == []
    task_id = _rows(q)["s1"]["occurrence"]["task_id"]
    outcome = q.queue.mutate_scheduled_task("delete", "s1", reason="owner", actor="owner")
    row = _rows(q)["s1"]
    assert outcome["status"] == "withdrawn" and _rows(q)["s1"]["delete_requested_at"]
    assert row["enabled"] is False and row["delete_requested_at"]
    monkeypatch.setattr(q.queue, "persist_queue_snapshot", lambda reason="": True)
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    assert task["id"] == task_id  # the SAME accepted occurrence still runs
    assert occurrences.record_dispatch_possible(task) is True
    q.pending.clear()
    q.queue.check_scheduled_tasks()
    assert _rows(q)["s1"]["delete_requested_at"]  # retained through the withdrawal window
    monkeypatch.setattr("ouroboros.retention.get_gc_retention_days", lambda: 0)
    q.queue.check_scheduled_tasks()
    assert "s1" not in _rows(q)
    # Even a row that never fired remains a restorable withdrawal.
    _row(q, "s3", intent={"kind": "system_repo"}, cron=True)
    assert q.queue.mutate_scheduled_task("delete", "s3", reason="owner", actor="owner")["status"] == "withdrawn"
    assert _rows(q)["s3"]["delete_requested_at"]


@pytest.mark.parametrize("frozen_capture", [False, True])
def test_republished_occurrence_uses_only_its_own_place_capture_proof(q, frozen_capture):
    from ouroboros import places
    from ouroboros.dialogue_provenance import presence_metadata_binding
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_words import PLACE_CONFIRMED, cited_owner_basis, safety_sources
    from ouroboros.safety_evidence import call_sources
    from ouroboros.schedule_contract import PLACE_CAPTURE_SHA, place_capture_sha
    from supervisor import schedule_occurrence as occurrences

    _row(q, intent={"kind": "system_repo"})
    row = _rows(q)["s1"]
    due = row["trigger"]["run_at"]
    claim = occurrences.claim(row, due)["occurrence"]
    token, task_id = claim["token"], claim["task_id"]
    place = places.connect_place(q.root, connector="bridge", provider="telegram", account_id="account",
                                conversation_id="chat")
    places.edit_place(q.root, place.place_id, "confirm_owner_account", author="owner",
                      platform_actor_id="author", account_id="account")
    carrier = {"binding_id": "b" * 32, "observed_text": "Frozen event", "place_id": place.place_id,
               "event": {"source_event_id": "fixed", "conversation_key": "telegram:account:chat:0",
                         "provider": "telegram", "account_id": "account", "conversation_id": "chat",
                         "actor": {"platform_actor_id": "author"}, "message": {"message_id": "9"}},
               "place": {"notes": [{"text": "Frozen notes", "author": "owner"}]}}
    assert places.owner_event_now(q.root, place.place_id, carrier["event"])
    digest = place_capture_sha(carrier)
    timing = {"schedule_id": "s1", "token": token, **({PLACE_CAPTURE_SHA: digest} if frozen_capture else {})}
    task = {"id": task_id, "chat_id": 42, "metadata": {"presence": carrier, "schedule_occurrence": timing,
            "schedule_id": "s1", PLACE_CAPTURE_SHA: digest}}  # an arbitrary legacy metadata key proves nothing
    write_task_result(q.root, task_id, "scheduled", schedule_admission={"schedule_id": "s1", "token": token,
                      "due_at": due, "dispatch": "none", "status": "accepted", "task": task})
    # The current definition would attest those very bytes, but the already accepted occurrence must stand alone.
    row[PLACE_CAPTURE_SHA] = digest
    row["followup_origin"] = {"task_id": "origin", "root_task_id": "origin"}
    row["task"]["metadata"]["presence"] = carrier
    verdict, frozen = occurrences.reconcile(row)
    assert verdict == "republish"
    prepared = occurrences.prepare(occurrences.view(row, frozen))
    metadata = prepared["task"]["metadata"]
    assert prepared["task"]["id"] == task_id and metadata["presence"] == carrier
    assert presence_metadata_binding(metadata) == carrier["binding_id"]
    def read_opening(meta):
        turn = SimpleNamespace(task_id=task_id, drive_root=q.root, task_metadata=meta)
        _initialize_owner_directives(turn, [{"role": "user", "content": "The scheduled work"}])
        rows = safety_sources(turn)
        assert not any(r["source"] == PLACE_CONFIRMED for r in rows)
        assert cited_owner_basis(turn, carrier["observed_text"])[0] is None
        [source] = [r for r in call_sources(rows, meta, []) if "event" in r or r["source"] == "schedule_place_gap"]
        return source

    if frozen_capture:
        [source] = call_sources([], metadata, [])
        assert source["event"]["source_event_id"] == "fixed" and source["notes_at_event"] == carrier["place"]["notes"]
        # A different copy with the same event id is still unproved; the digest also binds notes, sender and text.
        amended = {**carrier, "place": {"notes": [{"text": "Changed notes", "author": "owner"}]}}
        metadata = {**metadata, "presence": amended}
    source = read_opening(metadata)
    assert source["source"] == "schedule_place_gap" and "event" not in source and "notes_at_event" not in source


def test_a_folderless_direct_parent_dispatches_a_readonly_child_with_its_own_scratch(tmp_path, monkeypatch):
    """The ACTUAL dispatch shape: the real tool emits the event, the supervisor's own
    admission builds the task, and the child's context resolves from that task."""
    from types import SimpleNamespace

    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.tool_access import build_resolved_resource_binding, resource_root_path
    from ouroboros.tools import control
    from ouroboros.tools.registry import ToolContext
    from supervisor.events_subagent_admission import _resolve_subagent_constraint
    from supervisor.task_dispatch import build_scheduled_task_payload

    repo, data = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    data.mkdir()
    import json

    from devtools.benchmarks.common.model_slots import single_model_subagents_setting

    subagents = json.loads(single_model_subagents_setting("openai/test-actor"))
    monkeypatch.setattr(control, "load_settings", lambda: {"OUROBOROS_SUBAGENTS": subagents})
    parent = ToolContext(repo_dir=repo, drive_root=data, task_id="parent")
    parent.task_metadata = {"resource_intent": {"kind": "explicit_none"}}
    parent.pending_events = []
    scratch = parent.active_repo_dir()
    (scratch / "notes.txt").write_text("parent input", encoding="utf-8")
    control._schedule_task(parent, subagent_id=subagents["items"][0]["subagent_id"],
                           objective="Research the question in notes.txt.", expected_output="An answer.")
    [event] = [e for e in parent.pending_events if e.get("type") == "schedule_subagent"]
    assert not event.get("workspace_root") and not event.get("workspace_mode")  # scratch is never a workspace
    constraint, workspace, mode, refusal = _resolve_subagent_constraint(
        SimpleNamespace(REPO_DIR=repo, DRIVE_ROOT=data), tid=event["task_id"],
        requested_constraint=event["task_constraint"], workspace_root="", workspace_mode="",
        base_sha=event.get("base_sha", ""), parent_task_id="parent")
    assert not refusal and not workspace and not mode
    task = build_scheduled_task_payload({**event, "tid": event["task_id"], "desc": event["objective"],
                                        "text": event["objective"], "task_constraint": constraint,
                                        "workspace_root": workspace, "workspace_mode": mode, "parent_id": "parent"})
    assert not task.get("workspace_root") and str(data) not in str(task.get("workspace_root") or "")
    child = ToolContext(repo_dir=repo, drive_root=data, task_id=task["id"], project_id=task.get("project_id", ""))
    child.task_metadata = {**task["metadata"], "parent_task_id": "parent", "root_task_id": "parent"}
    child.task_constraint = normalize_task_constraint(task.get("task_constraint"))
    own = child.active_repo_dir()
    assert own == resource_root_path(child, "task_drive") != scratch  # its OWN scratch as default cwd
    binding = build_resolved_resource_binding(child, root="task_drive", operation="read",
                                              path=str(scratch / "notes.txt"))
    assert binding.target_path.read_text(encoding="utf-8") == "parent input"  # lineage input, read-only
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=repo, drive_root=data)
    registry.set_context(child)
    assert "parent input" in registry.execute("read_file", {"root": "task_drive", "path": str(scratch / "notes.txt")})
    sibling = data / "task_drives" / "sibling"
    sibling.mkdir(parents=True)
    (sibling / "notes.txt").write_text("sibling-private-input", encoding="utf-8")
    assert "sibling-private-input" not in registry.execute("read_file", {"root": "task_drive", "path": str(sibling / "notes.txt")})
