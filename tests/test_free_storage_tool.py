"""The mind's Storage -> Free (``free_storage``, owner Q3 = A): the same Free, the same proofs, a receipt and a Main row.

``FreeSpace.request`` runs one preview with the supervisor's probes and then the ordinary pool through the same
retirers the owner's press uses: a finished drive goes, a drive whose task is
live stays with its reason, the owner's Keep holds, a dry run removes nothing. The receipt is the
``storage_free`` job row (request id, actor, preview, outcome), the run's event names the actor, and ``notify``
hears one sentence for Main. A request while another preview or run is under way is refused with a receipt
that says ``busy``; a request id already answered is a duplicate. The tool emits the control event and reads
the receipt back; the supervisor handler is the one that calls ``request``. Isolated roots only.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import maintenance_jobs, owner_keep, storage_free, store_import
from ouroboros.storage_free import REQUEST_JOB, FreeSpace
from ouroboros.storage_free_view import request_sentence
from tests.test_storage_free import OLD, _drives, _fake_sizer, _guard, _join


def _request(owner: FreeSpace, root: Path, repo: Path, **kwargs):
    said = []
    answer = owner.request(root, repo, actor="mind:task-9", request_id=kwargs.pop("request_id", "req-1"),
                           notify=said.append, **kwargs)
    _join(owner)
    if owner._thread is not None:  # the preview's thread handed the run to a second thread
        _join(owner)
    return answer, said


@pytest.mark.parametrize("run_first", [False, True])
def test_the_minds_request_frees_what_the_owners_press_would_and_keeps_the_rest_with_reasons(tmp_path, monkeypatch, run_first):
    """Whichever ends first, the run or the preview thread that started it, the receipt carries the preview."""
    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD), ("live", "direct", "completed", OLD, True),
                            ("kept", "headless", "completed", OLD)])
    assert owner_keep.set_owner_keep(root, "kept", keep=True, source={"basis": "test"})["keep"] is True
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    spawned = _fake_sizer(monkeypatch)
    owner = FreeSpace(live=lambda task_id: probes.get(task_id, False), guard=_guard)
    if run_first:  # the run finishes and writes the receipt before the preview thread goes on
        real_start = owner.start

        def start_and_finish(*args, **kwargs):
            answer = real_start(*args, **kwargs)
            owner._thread.join(timeout=60)
            return answer

        monkeypatch.setattr(owner, "start", start_and_finish)
    answer, said = _request(owner, root, tmp_path)
    assert answer == {"started": True, "reason": ""}
    assert not (root / "task_drives" / "done").exists()
    assert (root / "task_drives" / "live").is_dir() and (root / "state" / "headless_tasks" / "kept").is_dir()
    receipt = maintenance_jobs.job(root, REQUEST_JOB)
    assert (receipt["request_id"], receipt["actor"], receipt["state"]) == ("req-1", "mind:task-9", "done")
    assert receipt["preview"]["pool"]["count"] == 1, "the live and the kept drive were never offered"
    assert {row["reason"] for row in receipt["preview"]["pool"]["excluded"]} == {"in_use", "owner_keep"}
    assert receipt["outcome"]["removed"] + receipt["outcome"]["deleting"] == 1 and receipt["outcome"]["kept"] == []
    assert len(said) == 1 and said[0].startswith("Free space (mind:task-9): ") and "free now" in said[0]
    assert "run stopped" not in said[0] and "run failed" not in said[0]
    assert "removed 1 (" in said[0] or "moved 1 aside (" in said[0], said  # moved into the custody trash: the child deletes it
    # The run never waits for sizes: report the missing count, not zero.
    assert not spawned and receipt["preview"]["pool"]["bytes"] is None and receipt["outcome"]["bytes_complete"] is False
    assert "(size not counted)" in said[0] and "0.0 GB" not in said[0].split("free now")[0], said
    rows = [json.loads(line) for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    event, = [row for row in rows if row["type"] == "storage_free"]
    assert event["report"]["actor"] == "mind:task-9" and event["report"]["removed_ids"] + event["report"]["deleting_ids"] == ["direct:done"]


def test_a_dry_run_removes_nothing_and_a_second_request_waits_its_turn(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD)])
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    hold = threading.Event()
    named = storage_free._name_items
    monkeypatch.setattr(storage_free, "_name_items", lambda *args: (hold.wait(10), named(*args)))  # the listing holds
    spawned = _fake_sizer(monkeypatch)
    owner = FreeSpace(live=lambda task_id: probes.get(task_id, False), guard=_guard)
    said = []
    assert owner.request(root, tmp_path, actor="mind:a", request_id="dry-1", dry_run=True, notify=said.append)["started"]
    refused = owner.request(root, tmp_path, actor="mind:b", request_id="busy-1", notify=said.append)
    assert refused == {"started": False, "reason": "busy"}
    busy = maintenance_jobs.job(root, REQUEST_JOB)
    assert (busy["request_id"], busy["state"], busy["refusal"]) == ("busy-1", "failed", "busy"), "the refusal is a receipt too"
    hold.set()
    _join(owner)
    view = owner.projection(root)
    assert view["plan"] and (view["state"], view["operation"]) == ("ready", None), "looked at, it is the owner's list to read"
    assert (root / "task_drives" / "done").is_dir(), "a dry run removes nothing"
    receipt = maintenance_jobs.job(root, REQUEST_JOB)
    assert (receipt["request_id"], receipt["state"]) == ("dry-1", "done") and "outcome" not in receipt
    assert receipt["preview"]["pool"]["count"] == 1
    assert receipt["preview"]["groups"], "dry_run still reports saved groups for the owner's manual review"
    folders = next(group for group in receipt["preview"]["groups"] if group["id"] == "work_folders")
    assert [(item["id"], item["bytes"]) for item in folders["items"]] == [("direct:done", None)], "named, never sized"
    assert not spawned and receipt["preview"]["pool"]["bytes"] is None, "a dry run looks, it never counts"
    assert said == ["Free space (mind:a): looked only; 1 item could go, size not counted."]
    assert owner.request(root, tmp_path, actor="mind:a", request_id="dry-1", notify=said.append) == {"started": False, "reason": "duplicate"}


def test_exact_tool_run_uses_a_later_page_and_rechecks_keep(tmp_path, monkeypatch):
    from ouroboros.tools import control_storage
    from supervisor.events_runtime_controls import _handle_free_storage

    root = tmp_path / "data"
    tasks = [f"done-{i:02d}" for i in range(storage_free.REQUEST_PAGE_SIZE + 2)]
    _drives(root, [(task, "direct", "completed", OLD) for task in tasks])
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    spawned = _fake_sizer(monkeypatch)
    owner = FreeSpace(live=lambda _task_id: False, guard=_guard)
    monkeypatch.setattr(storage_free, "free", owner)
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)
    notices = []
    supervisor = SimpleNamespace(DRIVE_ROOT=root, load_state=lambda: {"owner_chat_id": 1},
                                 send_with_budget=lambda _room, text, **_metadata: notices.append(text))
    queue = SimpleNamespace(put_nowait=lambda evt: _handle_free_storage(evt, supervisor))
    ctx = SimpleNamespace(task_id="task-9", drive_root=root, budget_drive_root=root, event_queue=queue, pending_events=[])

    def tool(**kwargs):
        result = json.loads(control_storage._free_storage(ctx, wait_sec=5, **kwargs))
        _join(owner)
        assert result["status"] == "done", result
        return result["receipt"]

    first = tool(dry_run=True)["preview_page"]
    assert first["total"] == len(tasks) and first["next_cursor"] == storage_free.REQUEST_PAGE_SIZE
    last = tool(dry_run=True, plan=first["plan"], cursor=first["next_cursor"], version=first["version"])["preview_page"]
    assert last["next_cursor"] is None and len(notices) == 1
    assert {item["id"] for item in first["items"] + last["items"]} == {f"direct:{task}" for task in tasks}
    assert all(item["bytes"] is None for item in first["items"] + last["items"]) and not spawned
    remove, keep = [item["id"] for item in last["items"]]
    assert owner_keep.set_owner_keep(root, keep.removeprefix("direct:"), keep=True, source={"basis": "test"})["keep"]
    receipt = tool(plan=first["plan"], items=[remove, keep])
    assert receipt["actor"] == "mind:task-9" and receipt["plan"] == first["plan"] and receipt["items"] == [remove, keep]
    assert receipt["outcome"]["selected"] == 2 and receipt["outcome"]["kept_items"] == {keep: "owner_keep"}
    assert {p.name for p in (root / "task_drives").iterdir()} == set(tasks) - {remove.removeprefix("direct:")}
    assert len(notices) == 2 and notices[1].startswith("Free space (mind:task-9): ")


def test_pending_page_points_to_safe_read_retry(tmp_path, monkeypatch):
    from ouroboros.tools import control_storage

    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: tmp_path)
    monkeypatch.setattr("ouroboros.tools.control_events._emit_control_event", lambda *_: "live")
    ctx = SimpleNamespace(task_id="test")
    page = json.loads(control_storage._free_storage(ctx, dry_run=True, wait_sec=0, plan="held"))
    run = json.loads(control_storage._free_storage(ctx, wait_sec=0, plan="held", items=["direct:done"]))
    assert page["status"] == run["status"] == "requested"
    assert "repeat the same read-only page request" in page["note"]
    assert "Check the storage_free job row" in run["note"]


def test_passive_page_reply_survives_a_removal_settling_before_the_tool_polls(tmp_path, monkeypatch):
    from ouroboros.tools import control_storage

    root = tmp_path / "data"
    _drives(root, [("done", "direct", "completed", OLD)])
    owner = FreeSpace(live=lambda _task_id: False, guard=_guard)
    assert owner.preview(root, tmp_path)
    _join(owner)
    plan = owner.projection(root)["plan"]
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)

    def emit(_ctx, evt):
        assert not owner.request(root, tmp_path, actor="mind:page", request_id=evt["request_id"],
                                 dry_run=True, selection=evt["selection"])["reason"]
        assert owner.request(root, tmp_path, actor="mind:run", request_id="run",
                             selection={"plan": plan, "items": ["direct:done"]})["started"]
        _join(owner)  # the tool does not get to observe the page until the removal settles
        return "live"

    monkeypatch.setattr("ouroboros.tools.control_events._emit_control_event", emit)
    result = json.loads(control_storage._free_storage(SimpleNamespace(task_id="page"), dry_run=True,
                                                       wait_sec=0, plan=plan))
    assert result["status"] == "done" and result["receipt"]["preview_page"]["plan"] == plan
    assert maintenance_jobs.job(root, REQUEST_JOB)["request_id"] == "run"
    assert storage_free.request_receipt(root, "run")["actor"] == "mind:run"
    assert not (root / "task_drives" / "done").exists()


@pytest.mark.parametrize("selection,dry_run,reason", [
    ({"items": ["direct:done"]}, False, "preview_required"),
    ({"plan": "current"}, False, "bad_selection"),
    ({"plan": "current", "items": None}, False, "bad_selection"),
    ({"plan": "current", "items": []}, False, "nothing_selected"),
    ({"plan": "current", "items": ["direct:done", "direct:absent"]}, False, "unknown_item"),
    ({"plan": "current", "items": ["direct:done", "direct:waiting"]}, False, "not_offered"),
    ({"plan": "obsolete", "items": ["direct:done"]}, False, "preview_outdated"),
    ({"plan": "current", "items": ["direct:done"]}, True, "bad_selection"),
    ({"plan": "current", "cursor": 1}, True, "view_changed"),
    ({"plan": "current", "cursor": 1, "version": "obsolete.0"}, True, "view_changed"),
])
def test_exact_request_refusal_never_runs_the_pool(tmp_path, selection, dry_run, reason):
    root = tmp_path / "data"
    probes = _drives(root, [("done", "direct", "completed", OLD), ("waiting", "direct", "completed", OLD, True)])
    owner = FreeSpace(live=lambda task_id: probes.get(task_id, False), guard=_guard)
    assert owner.preview(root, tmp_path)
    _join(owner)
    if selection.get("plan") == "current":
        selection = {**selection, "plan": owner.projection(root)["plan"]}
    answer, said = _request(owner, root, tmp_path, selection=selection, dry_run=dry_run)
    assert answer == {"started": False, "reason": reason} and not said
    receipt = storage_free.request_receipt(root, "req-1")
    assert receipt["request_id"] == "req-1" and receipt["refusal"] == reason
    if dry_run:
        assert maintenance_jobs.job(root, REQUEST_JOB) is None
    assert owner.projection(root)["state"] == "ready"
    assert (root / "task_drives" / "done").is_dir() and (root / "task_drives" / "waiting").is_dir()


def test_an_empty_pool_is_a_receipt_that_says_so(tmp_path, monkeypatch):
    root = tmp_path / "data"
    probes = _drives(root, [("live", "direct", "completed", OLD, True)])
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    _fake_sizer(monkeypatch)
    owner = FreeSpace(live=lambda task_id: probes.get(task_id, False), guard=_guard)
    answer, said = _request(owner, root, tmp_path, request_id="empty-1")
    assert answer["started"] and (root / "task_drives" / "live").is_dir()
    view = owner.projection(root)
    assert view["plan"] and (view["state"], view["operation"], view["run"]) == ("ready", None, None), "no run follows: the list is shown"
    receipt = maintenance_jobs.job(root, REQUEST_JOB)
    assert receipt["refusal"] == "nothing_selected" and receipt["preview"]["pool"]["count"] == 0
    assert said == ["Free space (mind:task-9): not run, nothing selected."]


def _held_listing(root, monkeypatch, **seams):
    """The mind's request with its listing held, and each method in SEAMS told before it runs: the owner, the
    ``operation`` a page reads meanwhile, and the event that lets the listing go on."""
    probes = _drives(root, [("done", "direct", "completed", OLD)])
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    go, named = threading.Event(), storage_free._name_items
    monkeypatch.setattr(storage_free, "_name_items", lambda *args: (go.wait(10), named(*args)))
    owner = FreeSpace(live=lambda task_id: probes.get(task_id, False), guard=_guard)
    for name, told in seams.items():
        def call(*args, _real=getattr(owner, name), _told=told, **kwargs):
            _told(owner)
            return _real(*args, **kwargs)

        monkeypatch.setattr(owner, name, call)
    assert owner.request(root, root.parent, actor="mind:task-9", request_id="req-1")["started"]
    view = owner.projection(root)
    assert view["state"] == "listing" and view["operation"]
    return owner, view["operation"], go


def test_no_choice_is_offered_between_the_minds_list_and_its_run_and_one_operation_spans_both(tmp_path, monkeypatch):
    """A poll that lands when the mind's list is complete and its run has not begun still reads the listing: no plan, so
    no page offers a choice just before the run makes it. The run keeps the listing's ``operation``: a page that polls
    follows one piece of work. Whatever starts next has an ``operation`` of its own."""
    root, seen = tmp_path / "data", []
    owner, operation, go = _held_listing(root, monkeypatch, start=lambda owner: seen.append(owner.projection(root)),
                                         _free_drives=lambda owner: seen.append(owner.projection(root)))
    go.set()
    _join(owner)  # the listing's thread, then the run's
    _join(owner)
    between, running = seen
    assert (between["state"], between["operation"], between["run"]) == ("listing", operation, None)
    assert (between["plan"], between["version"], between["pool"], between["groups"]) == (None, None, None, [])
    assert (running["state"], running["operation"]) == ("running", operation) and running["plan"]
    view = owner.projection(root)
    assert (view["state"], view["operation"], view["run"]["selected"], view["run"]["done"]) == ("done", None, 1, 1)
    assert maintenance_jobs.job(root, REQUEST_JOB)["state"] == "done" and not (root / "task_drives" / "done").exists()
    go.clear()
    try:
        assert owner.preview(root, tmp_path) is True
        own = owner.projection(root)
        assert own["state"] == "listing" and own["operation"] not in (None, operation)
        assert owner.cancel(operation) is False, "a Stop meant for the mind's work never reaches the owner's next listing"
    finally:
        go.set()
    _join(owner)
    assert owner.projection(root)["state"] == "ready", "the owner's own list is offered as soon as it is complete"


@pytest.mark.parametrize("landed", ["start", "_free_drives"], ids=["before_the_run", "in_the_run"])
def test_a_stop_of_the_minds_listing_reaches_the_run_it_became(tmp_path, monkeypatch, landed):
    """The page stops what it last read: the listing's ``operation``. Landing before the run begins, the run never
    begins; landing in the run, the same id stops it before its next folder. Nothing goes and the receipt says so."""
    root, read, answers = tmp_path / "data", [], []
    owner, operation, go = _held_listing(
        root, monkeypatch, **{landed: lambda owner: answers.append((owner.cancel("another"), owner.cancel(read[0])))})
    read.append(operation)
    go.set()
    _join(owner)
    _join(owner)
    assert answers == [(False, True)] and (root / "task_drives" / "done").is_dir()
    receipt, view = maintenance_jobs.job(root, REQUEST_JOB), owner.projection(root)
    if landed == "start":
        assert (receipt["state"], receipt["refusal"], view["state"], view["run"]) == ("failed", "stopped", "ready", None)
    else:
        assert (receipt["state"], receipt["outcome"]["stopped"], view["state"]) == ("done", True, "stopped")
        assert (view["run"]["done"], view["run"]["not_started"]) == (0, 1)
    assert view["operation"] is None and owner.cancel(operation) is False


def test_a_mind_run_failure_is_a_failed_receipt_and_the_notice_says_failed(tmp_path, monkeypatch):
    root = tmp_path / "data"
    _drives(root, [("done", "direct", "completed", OLD)])
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    _fake_sizer(monkeypatch)
    owner = FreeSpace(live=lambda _task_id: False, guard=_guard)
    monkeypatch.setattr(owner, "_free_drives", lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("boom")))
    answer, said = _request(owner, root, tmp_path, request_id="failed-1")
    receipt = maintenance_jobs.job(root, REQUEST_JOB)
    assert answer["started"] and receipt["state"] == "failed" and receipt["outcome"]["error"] == "RuntimeError"
    assert "run failed" in said[0]


def test_the_tool_emits_the_control_event_and_returns_the_receipt_it_finds(tmp_path, monkeypatch):
    from ouroboros.tools import control_storage

    root = tmp_path / "data"
    root.mkdir()
    store_import.ensure_current_store(root)
    emitted = []

    class Queue:
        def put_nowait(self, evt):
            emitted.append(evt)
            maintenance_jobs.record(root, REQUEST_JOB, request_id=evt["request_id"], actor=f"mind:{evt['task_id']}",
                                    state="done", outcome={"removed": 2, "removed_bytes": 3_000_000, "kept": [], "deleting": 0,
                                                           "failed": 0, "free_after": 10 ** 11})

    ctx = SimpleNamespace(task_id="task-9", drive_root=root, budget_drive_root=root, event_queue=Queue(), pending_events=[])
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)
    answer = json.loads(control_storage._free_storage(ctx, wait_sec=5))
    schema = control_storage.storage_tool_entries()[0].schema
    assert "groups" not in schema["parameters"]["properties"]
    assert emitted[0]["type"] == "free_storage" and "groups" not in emitted[0] and emitted[0]["task_id"] == "task-9"
    assert answer["ok"] and answer["status"] == "done" and answer["receipt"]["outcome"]["removed"] == 2
    assert answer["request_id"] == emitted[0]["request_id"] and answer["transport"] == "live"
    owner_words = request_sentence({"actor": "mind:task-9", "outcome": {"removed": 0, "kept": [
        {"reason": "in_use", "count": 2, "causes": [{"cause": "task_live", "count": 2}]}]}})
    assert "kept 2, Storage → Free says why" in owner_words  # the reasons' words are the Free tray's one map
    assert "in_use" not in owner_words and "task_live" not in owner_words


@pytest.mark.parametrize("receipt,status,ok,event", [
    ({"state": "failed", "outcome": {"removed": 0, "kept": [], "error": "RuntimeError"}, "error": "RuntimeError"}, "failed", False, False),
    ({"state": "done", "outcome": {"removed": 1, "removed_bytes": 10 ** 9, "kept": [], "stopped": True}}, "stopped", False, True),
    ({"state": "done", "outcome": {"removed": 2, "removed_bytes": 10 ** 9, "kept": []}}, "done", True, True),
    ({"state": "done", "outcome": {"removed": 0, "deleting": 0, "stuck": 0, "failed": 0, "kept": []}}, "done", True, False),
    ({"state": "done", "outcome": {"removed": 0, "deleting": 0, "kept": [{"reason": "in_use", "count": 1}]}}, "done", True, True),
    ({"state": "failed", "refusal": "busy"}, "refused", False, False),
    ({"state": "failed", "refusal": "start_failed"}, "refused", False, False),
    ({"state": "done", "preview": {"pool": {"count": 0}}}, "done", True, False),
    ({"state": "done", "refusal": "busy", "preview": {"pool": {"count": 1}}, "finished_at": "T"}, "refused", False, False),
])
def test_the_tools_answer_follows_the_receipt(tmp_path, monkeypatch, receipt, status, ok, event):
    """A failed or stopped run is said so at the top of the answer, never ok and done; a finished one is both;
    a refusal at request time (Free busy, or no thread for its listing) is reported to no one, and a preview is
    reported but is no event, nor is a run that removed, moved, kept and failed nothing; the note says so."""
    from ouroboros.tools import control_storage

    root = tmp_path / "data"
    root.mkdir()
    store_import.ensure_current_store(root)

    class Queue:
        def put_nowait(self, evt):
            maintenance_jobs.record(root, REQUEST_JOB, request_id=evt["request_id"], actor=f"mind:{evt['task_id']}", **receipt)

    ctx = SimpleNamespace(task_id="task-9", drive_root=root, budget_drive_root=root, event_queue=Queue(), pending_events=[])
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)
    answer = json.loads(control_storage._free_storage(ctx, wait_sec=5))
    assert (answer["status"], answer["ok"]) == (status, ok)
    assert answer["receipt"]["state"] == receipt["state"]
    told = not receipt.get("refusal") or "finished_at" in receipt  # a refusal after the preview reaches Main
    assert ("tries to notify the owner in Main" in answer["note"]) == told
    assert told or "only this refusal receipt" in answer["note"]
    assert ("log a storage_free event" in answer["note"]) == event, "only a run that reached something is an event"
    assert "Recorded as" not in answer["note"] and (not event or "confirms neither" in answer["note"]), \
        "the answer points to the receipt it read, never claims the event or the report from the outcome's counts"
    assert event or not told or "No storage_free event" in answer["note"]  # a refusal at request time says only that


def test_a_receipt_that_has_not_landed_reads_as_requested_or_queued(tmp_path, monkeypatch):
    from ouroboros.tools import control_storage

    root = tmp_path / "data"
    root.mkdir()
    store_import.ensure_current_store(root)
    ctx = SimpleNamespace(task_id="task-9", drive_root=root, budget_drive_root=root, event_queue=None, pending_events=[])
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)
    answer = json.loads(control_storage._free_storage(ctx, wait_sec=0))
    assert answer["status"] == "queued" and answer["transport"] == "deferred" and ctx.pending_events[0]["type"] == "free_storage"
    assert "storage_free job row" in answer["note"]
