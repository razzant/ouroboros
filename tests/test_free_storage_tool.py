"""The mind's Storage -> Free (``free_storage``, owner Q3 = A): the same Free, the same proofs, a receipt and a Main row.

``FreeSpace.request`` uses the Dashboard's retirers for its whole ordinary pool or the exact selection of a held
plan. Live work and the owner's Keep stay. A dry run removes nothing. Listing and removal have job receipts and
try to tell Main; passive pages have their own replies. The registry, control transport and supervisor share these
contracts, including busy, loss of a reply and redelivery. Isolated roots only.
"""
from __future__ import annotations

import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import maintenance_jobs, owner_keep, storage_free, store_import
from ouroboros.storage_free import REQUEST_JOB, FreeSpace
from ouroboros.storage_free_view import request_sentence
from tests._storage_free_shared import _join
from tests.test_storage_free import OLD, _drives, _fake_sizer, _guard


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
    # The preview also lists unregistered copies outside the data root, including other tests' leftovers.
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "worktrees"))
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
            storage_free.write_receipt(root, {"request_id": evt["request_id"], "actor": f"mind:{evt['task_id']}",
                "state": "done", "outcome": {"removed": 2, "removed_bytes": 3_000_000, "kept": [], "deleting": 0,
                                             "failed": 0, "free_after": 10 ** 11}})

    ctx = SimpleNamespace(task_id="task-9", drive_root=root, budget_drive_root=root, event_queue=Queue(), pending_events=[],
                          is_direct_chat=True)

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
    ({"state": "done", "outcome": {"removed": 1, "removed_bytes": 10 ** 9, "kept": [], "stopped": True},
      "stop": {"operation": "o", "phase": "running", "state": "exit_unconfirmed"}}, "exit_unconfirmed", False, True),
    ({"state": "failed", "refusal": "stopped", "finished_at": "T",
      "stop": {"operation": "o", "phase": "listing", "state": "exit_unconfirmed"}}, "exit_unconfirmed", False, False),
    ({"state": "failed", "refusal": "stopped", "finished_at": "T",
      "stop": {"operation": "o", "phase": "listing", "state": "stopped"}}, "refused", False, False),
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
            storage_free.write_receipt(root, {"request_id": evt["request_id"], "actor": f"mind:{evt['task_id']}", **receipt})

    ctx = SimpleNamespace(task_id="task-9", drive_root=root, budget_drive_root=root, event_queue=Queue(), pending_events=[],
                          is_direct_chat=True)
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)
    answer = json.loads(control_storage._free_storage(ctx, wait_sec=5))
    assert (answer["status"], answer["ok"]) == (status, ok)
    assert answer["receipt"]["state"] == receipt["state"]
    told = not receipt.get("refusal") or "finished_at" in receipt  # a refusal after the preview reaches Main
    assert ("tries to notify the owner in Main" in answer["note"]) == told
    assert told or "No Main notice was sent." in answer["note"]
    assert ("log a storage_free event" in answer["note"]) == event, "only a run that reached something is an event"
    assert "Recorded as" not in answer["note"] and (not event or "confirms neither" in answer["note"]), \
        "the answer points to the receipt it read, never claims the event or the report from the outcome's counts"
    unconfirmed = (receipt.get("stop") or {}).get("state") == "exit_unconfirmed"
    assert event or not told or ("No recorded item outcomes." if unconfirmed else "No storage_free event") in answer["note"]
    assert answer["note"].startswith("A cleanup command may still be running after Stop") is unconfirmed
    assert answer["receipt"].get("stop") == receipt.get("stop"), "the request's own Stop reaches the mind whole"


def test_a_receipt_that_has_not_landed_reads_as_requested_or_queued(tmp_path, monkeypatch):
    from ouroboros.tools import control_storage

    root = tmp_path / "data"
    root.mkdir()
    store_import.ensure_current_store(root)
    ctx = SimpleNamespace(task_id="task-9", drive_root=root, budget_drive_root=root, event_queue=None, pending_events=[])
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)
    answer = json.loads(control_storage._free_storage(ctx, wait_sec=0))
    assert answer["status"] == "queued" and answer["transport"] == "deferred" and ctx.pending_events[0]["type"] == "free_storage"
    assert "Ask in Main" in answer["note"]


def _through_supervisor(owner, root, monkeypatch, *, registry=False, task_id="mind-test", context=None,
                        after_dispatch=None):
    """The real tool emitter/dispatcher/Free door, with transport and Main as in-process recorders. With REGISTRY the
    call enters as the model's does, through ``ToolRegistry.execute`` (its argument surface, guards and dispatch); an
    answer that is no JSON (the registry's own argument refusal) comes back as its text."""
    from ouroboros.tools.control_storage import _free_storage
    from supervisor import events

    sent, said, logs = [], [], []
    host = SimpleNamespace(DRIVE_ROOT=root, load_state=lambda: {"owner_chat_id": 1},
                           send_with_budget=lambda chat, text, **_: said.append((chat, text)),
                           append_jsonl=lambda _file, row: logs.append(row))

    def put(event):
        sent.append(event)
        events.dispatch_event(event, host)
        if after_dispatch:
            after_dispatch(event)

    facts = {"is_direct_chat": True, **(context or {})}
    ctx = SimpleNamespace(task_id=task_id, drive_root=root, budget_drive_root=root,
                          event_queue=SimpleNamespace(put_nowait=put), pending_events=[], **facts)
    monkeypatch.setattr(storage_free, "free", owner)
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)
    if not registry:
        return lambda **args: json.loads(_free_storage(ctx, **args)), sent, said, logs
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    repo = root.parent / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    tools = ToolRegistry(repo_dir=repo, drive_root=root)
    tools.set_context(ToolContext(repo_dir=repo, drive_root=root, budget_drive_root=str(root), task_id=task_id,
                                  current_chat_id=1, event_queue=ctx.event_queue, **facts))

    def call(**args):
        text = tools.execute("free_storage", args)
        try:
            return json.loads(text)
        except ValueError:
            return text

    return call, sent, said, logs


def test_the_registry_keeps_old_free_and_refuses_mixed_or_bad_selections(tmp_path, monkeypatch):
    root = tmp_path / "data"
    _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("work_folders",))
    call, sent, said, _ = _through_supervisor(owner, root, monkeypatch, registry=True)
    for unknown in ({"selection": {}}, {"plan": "p"}, {"request": {}}, {"dryrun": True},
                    {"plan_id": "p", "items": ["direct:one"], "groups": ["work_folders"]}):
        answer = call(**unknown)
        assert isinstance(answer, str) and "TOOL_ARG_ERROR" in answer, (unknown, answer)

    def refused(answer, reason, *fields):
        assert (answer["ok"], answer["status"], answer["reason"]) == (False, "refused", reason)
        for field in fields:
            assert field in answer["note"]
        assert "fixture-private-value" not in answer["note"] and "direct:one" not in answer["note"]

    for value in (None, "true", "fixture-private-value", 0, 1):
        answer = call(dry_run=value)
        refused(answer, "bad_dry_run", "dry_run")
    for args, reason, *fields in (
        ({"items": ["direct:one"]}, "preview_outdated", "plan_id", "receipt.page.plan"),
        ({"plan_id": None}, "preview_outdated", "plan_id", "receipt.page.plan"),
        ({"plan_id": "p", "items": []}, "nothing_selected", "items"),
        ({"plan_id": "p", "items": None}, "unknown_item", "items"),
        ({"plan_id": "p", "items": [1, "fixture-private-value"]}, "unknown_item", "items"),
        ({"plan_id": "p", "cursor": 1}, "view_changed", "cursor", "version"),
        ({"plan_id": "p", "version": None}, "view_changed", "version"),
        ({"plan_id": "p", "limit": True}, "bad_view", "limit"),
        ({"plan_id": "p", "items": ["direct:one"], "cursor": 0}, "selection_conflict", "items", "cursor"),
        ({"plan_id": "p", "items": ["direct:one"], "dry_run": False}, "selection_conflict", "items", "dry_run"),
        ({"plan_id": "", "items": [], "dry_run": True}, "selection_conflict", "plan_id", "items", "dry_run"),
        ({"plan_id": "p", "dry_run": True}, "selection_conflict", "plan_id", "dry_run"),
        ({"request_id": "r", "plan_id": "p"}, "selection_conflict", "plan_id", "request_id"),
        ({"request_id": "r", "dry_run": False}, "selection_conflict", "dry_run", "request_id"),
        ({"request_id": ""}, "bad_request_id", "request_id"),
        ({"request_id": "fixture-private-value/bad"}, "bad_request_id", "request_id"),
    ):
        refused(call(**args), reason, *fields)
    assert sent == said == []
    preview = call(dry_run=True, wait_sec=8)
    _join(owner)
    assert preview["receipt"]["preview"]["pool"]["count"] == 2
    assert {path.name for path in (root / "task_drives").iterdir()} == {"one", "two"}
    whole = call(wait_sec=8)
    _join(owner)
    assert whole["status"] == "done" and whole["receipt"]["outcome"]["selected"] == 2
    assert not list((root / "task_drives").iterdir())
    assert [event["dry_run"] for event in sent] == [True, False] and len(said) == 2


def test_exact_tool_run_uses_a_later_page_and_rechecks_keep(tmp_path, monkeypatch):
    """The contribution's positive path through the registry and event consumer, with an unselected neighbor."""
    from ouroboros.storage_free_view import REQUEST_PAGE_SIZE

    root = tmp_path / "data"
    tasks = [f"done-{i:02d}" for i in range(REQUEST_PAGE_SIZE + 3)]
    drives = set(tasks) | {"waiting"}
    probes = _drives(root, [(task, "direct", "completed", OLD, task == "waiting") for task in sorted(drives)])
    spawned = _fake_sizer(monkeypatch)
    owner = FreeSpace(live=lambda task: probes.get(task, False), guard=_guard, offered=("work_folders",))
    call, sent, said, _ = _through_supervisor(owner, root, monkeypatch, registry=True)
    preview = call(dry_run=True, wait_sec=8)
    assert "new preview" not in preview["note"]
    first = preview["receipt"]["page"]
    _join(owner)
    assert first["total"] == len(tasks) and first["next_cursor"] == REQUEST_PAGE_SIZE
    plan, version = first["plan"], first["version"]
    original_job = maintenance_jobs.job(root, REQUEST_JOB)
    last = call(plan_id=plan, cursor=first["next_cursor"], version=version, wait_sec=4)["receipt"]["page"]
    assert last["next_cursor"] is None and len(said) == 1
    assert maintenance_jobs.job(root, REQUEST_JOB) == original_job
    rows = first["items"] + last["items"]
    assert [row["id"] for row in rows] == [f"direct:{task}" for task in tasks]
    assert all(row["availability"] == "ordinary" and row["bytes"] is None for row in rows) and not spawned
    remove, keep, untouched = [row["id"] for row in last["items"]]
    expected_refusals = (
        ({"plan_id": plan, "cursor": first["next_cursor"], "version": "obsolete.0"}, "view_changed"),
        ({"plan_id": plan, "items": [remove], "version": "obsolete.0"}, "view_changed"),
        ({"plan_id": plan, "items": [remove, "direct:absent"]}, "unknown_item"),
        ({"plan_id": plan, "items": [remove, "direct:waiting"]}, "not_offered"),
        ({"plan_id": "obsolete", "items": [remove]}, "preview_outdated"),
    )
    for args, reason in expected_refusals:
        assert call(**args, wait_sec=4)["receipt"]["refusal"] == reason
        assert {p.name for p in (root / "task_drives").iterdir()} == drives
    assert owner_keep.set_owner_keep(root, keep.removeprefix("direct:"), keep=True, source={"basis": "test"})["keep"]
    answer = call(plan_id=plan, items=[remove, keep], version=version, wait_sec=8)
    _join(owner)
    receipt = answer["receipt"]
    assert (answer["status"], receipt["actor"], receipt["plan_id"], receipt["items"]) == ("done", "mind:mind-test", plan, [remove, keep])
    assert receipt["outcome"]["selected"] == 2 and receipt["outcome"]["kept_items"] == {keep: "owner_keep"}
    assert "new preview" in answer["note"] and "dry_run=true" in answer["note"]
    assert call(plan_id=plan, cursor=0, version=version, wait_sec=4)["status"] == "done"
    assert call(plan_id=plan, items=[keep], version=version, wait_sec=4)["receipt"]["refusal"] == "preview_outdated"
    retained = {p.name for p in (root / "task_drives").iterdir()}
    assert retained == drives - {remove.removeprefix("direct:")} and untouched.removeprefix("direct:") in retained
    assert len(said) == 2 and all(frame["type"] == "free_storage_plan" and "dry_run" not in frame for frame in sent[1:])


def _exercise_deferred_exact_free(tmp_path, monkeypatch, change, refusal):
    """Drive a held selection through the actual deferred queue and dispatcher."""
    import time

    from ouroboros import maintenance
    from ouroboros.storage_free_view import rank_plan
    from ouroboros.tools.control_events import drain_pending_events
    from ouroboros.tools.control_storage import _free_storage
    from supervisor import events, log_addressing
    from supervisor.event_observation import ObservedEventQueue

    names = ("qa-5430-one", "qa-5430-two", "qa-5430-neighbor")
    one, two, neighbor = names
    choice = [f"direct:{one}", f"direct:{two}"]
    root = tmp_path / "data"
    _drives(root, [(name, "direct", "completed", OLD) for name in names])
    files = {name: root / "task_drives" / name / "scratch.bin" for name in names}
    original = {name: f"fixture: {name}".encode() for name in names}
    for name, path in files.items():
        path.write_bytes(original[name])

    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("work_folders",))
    monkeypatch.setattr(storage_free, "free", owner)
    monkeypatch.setattr("ouroboros.config.REPO_DIR", tmp_path)
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)
    monkeypatch.setattr(maintenance.child, "request", lambda **_: None)
    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})

    notes, diagnostics = [], []
    host = SimpleNamespace(
        DRIVE_ROOT=root,
        load_state=lambda: {"owner_chat_id": 1},
        send_with_budget=lambda *args, **kw: notes.append((args, kw)),
        append_jsonl=lambda _file, row: diagnostics.append(row),
    )
    assert owner.preview(root, tmp_path)
    _join(owner)
    view = owner.projection(root)
    plan, version = view["plan"], view["version"]
    assert (view["state"], view["pool"]["count"]) == ("ready", 3)
    assert plan and version

    tid = "qa-5430-sender"
    ctx = SimpleNamespace(
        task_id=tid, drive_root=root, budget_drive_root=root,
        pending_events=[], event_queue=None, is_direct_chat=True,
        task_metadata={"root_task_id": tid, "delegation_role": "root"},
    )
    bus = ObservedEventQueue()
    endpoint = log_addressing.task_event_queue(bus, {
        "id": tid, "chat_id": 1, "_is_direct_chat": True,
        "root_task_id": tid, "delegation_role": "root",
        "_execution_owner": {"lane": "conversation"},
    }, initiator="consciousness")
    queued = json.loads(_free_storage(ctx, plan_id=plan, items=choice, version=version, wait_sec=0))
    rid = queued["request_id"]
    assert (queued["status"], queued["transport"], queued["receipt"]) == ("queued", "deferred", {})
    assert len(ctx.pending_events) == 1 and not bus.drain(1)
    drain_pending_events(ctx, lambda event: endpoint.put({**event, "worker_id": 5}))
    ((frame, _, _, _),) = bus.drain(1)
    assert not ctx.pending_events and not bus.drain(1)
    assert (frame["type"], frame["request_id"], frame["task_id"]) == ("free_storage_plan", rid, tid)
    assert (frame["chat_id"], frame["_is_direct_chat"], frame["root_task_id"]) == (1, True, tid)
    assert (frame["worker_id"], frame["initiator"], frame["delegation_role"]) == (5, "consciousness", "root")
    assert "dry_run" not in frame
    assert frame["request"] == {"action": "remove", "plan_id": plan, "items": choice, "version": version}
    wire = json.dumps(frame, sort_keys=True, separators=(",", ":")).encode("ascii")

    if change == "preview":
        assert owner.preview(root, tmp_path)
        _join(owner)
        current = owner.projection(root)
        assert current["plan"] != plan and current["pool"]["count"] == 3
    elif change == "count":
        # Only the size I/O is substituted; the actual Count publishes the new revision.
        monkeypatch.setattr(owner, "_sizes", lambda _root, _repo, items: {
            id(item): (len(original[item.key.removeprefix("direct:")]), 0) for item in items
        })
        assert owner.measure(root, tmp_path, plan) == {"started": True, "reason": ""}
        _join(owner)
        current = owner.projection(root)
        assert current["plan"] == plan and current["version"] != version
        assert current["revision"] == view["revision"] + 1 and current["pool"]["count"] == 3
    elif change == "membership":
        # Inject loss of a single member at the same ID and revision, not disappearance on disk.
        with owner._lock:
            held = owner._plan
            assert {item.key for item in held["pool_order"]} == {*choice, f"direct:{neighbor}"}
            groups = [{
                **group,
                "candidates": [item for item in group["candidates"] if item.key != choice[1]],
            } for group in held["groups"]]
            owner._plan = rank_plan({**held, "groups": groups})
        current = owner.projection(root)
        assert (current["plan"], current["version"], current["pool"]["count"]) == (plan, version, 2)
    else:
        assert change == "keep"
        assert owner_keep.set_owner_keep(root, two, keep=True, source={"basis": "test"})["keep"] is True
        current = owner.projection(root)
        assert (current["plan"], current["version"], current["pool"]["count"]) == (plan, version, 3)

    def lookup():
        answer = json.loads(_free_storage(ctx, request_id=rid, wait_sec=0))
        assert answer["transport"] == "readback" and not ctx.pending_events
        return answer

    assert lookup()["status"] == "receipt_unavailable"
    assert {name: path.read_bytes() for name, path in files.items()} == original
    assert not notes and not diagnostics
    publications = []
    if change == "preview":
        from ouroboros import storage_free_receipts

        queue_receipt = storage_free_receipts.queue_receipt

        def record_refusal(data_root, row, **kwargs):
            publications.append(dict(row))
            return queue_receipt(data_root, row, **kwargs)

        monkeypatch.setattr(storage_free_receipts, "queue_receipt", record_refusal)
    prior_thread = owner._thread
    events.dispatch_event(json.loads(wire), host)
    _join(owner)
    _join(owner)  # also see an erroneous listing-to-run handoff rather than racing it

    deadline = time.monotonic() + 6
    result = lookup()
    while result["status"] in {"receipt_unavailable", "receipt_unreadable"}:
        assert time.monotonic() < deadline, result
        time.sleep(.02)
        result = lookup()

    receipt = result["receipt"]
    assert (receipt["request_id"], receipt["actor"]) == (rid, f"mind:{tid}")
    assert not diagnostics
    log = root / "logs" / "events.jsonl"
    effects = [row for row in map(json.loads, log.read_text(encoding="utf-8").splitlines())
               if row["type"] == "storage_free"] if log.exists() else []
    if refusal:
        assert (result["status"], result["ok"], receipt["state"], receipt["refusal"]) == (
            "refused", False, "failed", refusal,
        )
        assert "outcome" not in receipt and not notes and not effects
        assert owner._thread is prior_thread and owner.projection(root)["run"] is None
        assert {name: path.read_bytes() for name, path in files.items()} == original
        if change == "preview":
            assert current["plan"] != plan
            events.dispatch_event(json.loads(wire), host)  # same delivered frame, not a new tool call
            assert lookup() == result
            assert [(row["request_id"], row["refusal"]) for row in publications] == [(rid, refusal)]
            assert "items" not in receipt and "plan_id" not in receipt and "page" not in receipt

            scoped = SimpleNamespace(
                task_id="qa-5430-scoped", drive_root=root, budget_drive_root=root,
                pending_events=[], event_queue=None, is_direct_chat=False,
                task_metadata={"parent_task_id": tid, "delegation_role": "subagent"},
            )
            denied = _free_storage(scoped, request_id=rid, wait_sec=0)
            answer = json.loads(denied)
            assert (answer["ok"], answer["status"], answer["reason"]) == (False, "refused", "access_blocked")
            assert "Ask in Main" in answer["note"]
            assert all(name not in denied for name in names) and not scoped.pending_events

            assert owner._thread is prior_thread and owner.projection(root)["run"] is None
            assert not notes and not diagnostics
            assert {name: path.read_bytes() for name, path in files.items()} == original
    else:
        assert (result["status"], result["ok"], receipt["state"]) == ("done", True, "done")
        assert (receipt["plan_id"], receipt["items"]) == (plan, choice)
        outcome = receipt["outcome"]
        assert outcome["selected"] == 2 and outcome["kept_items"] == {choice[1]: "owner_keep"}
        assert outcome["removed"] + outcome["deleting"] == 1 and not outcome["failed"]
        assert not files[one].parent.exists()
        assert {name: files[name].read_bytes() for name in (two, neighbor)} == {
            name: original[name] for name in (two, neighbor)
        }
        (effect,) = effects
        report = effect["report"]
        assert report["actor"] == f"mind:{tid}"
        assert report["removed_ids"] + report["deleting_ids"] == [choice[0]]
        assert report["kept_ids"] == {choice[1]: "owner_keep"}
        ((args, kw),) = notes
        assert args[0] == 1 and kw["system_type"] == "storage_free_notice"
    return wire


@pytest.mark.parametrize(("change", "refusal"), [
    pytest.param("preview", "preview_outdated", id="superseded-preview"),
    pytest.param("count", "view_changed", id="new-revision"),
    pytest.param("membership", "unknown_item", id="missing-plan-member"),
    pytest.param("keep", None, id="keep-after-enqueue"),
])
def test_deferred_exact_free_rechecks_at_dispatch(tmp_path, monkeypatch, change, refusal):
    _exercise_deferred_exact_free(tmp_path, monkeypatch, change, refusal)


def test_page_address_survives_a_run_settling_before_the_first_poll(tmp_path, monkeypatch):
    from ouroboros import storage_free_receipts as receipts

    root = tmp_path / "data"
    _drives(root, [("one", "direct", "completed", OLD), ("two", "direct", "completed", OLD)])
    monkeypatch.setattr(receipts, "_RETAINED_REPLIES", 1)  # a shared address limit would evict one of these replies
    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("work_folders",))
    other, _, notices, _ = _through_supervisor(owner, root, monkeypatch, registry=True, task_id="other")
    plan = other(dry_run=True, wait_sec=8)["receipt"]["page"]["plan"]
    _join(owner)
    runs = []
    published, write = Future(), receipts.write_receipt

    def publish(path, row, **options):
        result = write(path, row, **options)
        if path == root and options.get("page_only") and result != "busy":
            published.set_result(row["request_id"])
        return result

    monkeypatch.setattr(receipts, "write_receipt", publish)

    def before_poll(event):
        # Commit the page before admitting the run. A PERSIST writer can rightly block
        # admission. The caller still polls only after the run could have evicted its page.
        assert published.result(timeout=5) == event["request_id"]
        runs.append(other(plan_id=plan, items=["direct:one"], wait_sec=8))
        _join(owner)

    call, sent, said, _ = _through_supervisor(owner, root, monkeypatch, registry=True, after_dispatch=before_poll)
    answer = call(plan_id=plan, limit=1, wait_sec=4)
    (run,) = runs
    assert answer["status"] == run["status"] == "done"
    assert answer["receipt"]["page"]["items"][0]["id"] == "direct:one"
    assert call(request_id=answer["request_id"])["receipt"] == answer["receipt"]
    assert other(request_id=run["request_id"])["receipt"] == run["receipt"]
    assert maintenance_jobs.job(root, REQUEST_JOB)["request_id"] == run["request_id"]
    assert len(sent) == 1 and not said and len(notices) == 2


def test_pending_page_reports_no_read_and_request_id_sends_nothing(tmp_path, monkeypatch):
    root = tmp_path / "data"
    _drives(root, [("safe", "direct", "completed", OLD)])
    call, sent, said, _ = _through_supervisor(FreeSpace(), root, monkeypatch, registry=True)
    # Simulate a late reply without pretending that an unread page succeeded.
    from supervisor import events

    monkeypatch.setattr(events, "dispatch_event", lambda *_: None)
    page = call(plan_id="held", wait_sec=0)
    assert (page["status"], page["ok"]) == ("requested", False)
    assert "same passive page" in page["note"]
    reread = call(request_id=page["request_id"], wait_sec=0)
    assert (reread["status"], reread["ok"], reread["receipt"]) == ("receipt_unavailable", False, {})
    assert len(sent) == 1 and not said and (root / "task_drives" / "safe").is_dir()


@pytest.mark.parametrize("deferred", [False, True], ids=["live", "deferred"])
def test_lost_exact_ack_and_duplicate_delivery_do_not_repeat_free(tmp_path, monkeypatch, deferred):
    from ouroboros.tools.control_events import drain_pending_events
    from ouroboros.tools.control_storage import _free_storage
    from supervisor import events

    root = tmp_path / "data"
    _drives(root, [(name, "direct", "completed", OLD) for name in ("one", "two")])
    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("work_folders",))
    call, _, _, _ = _through_supervisor(owner, root, monkeypatch, registry=True)
    plan = call(dry_run=True, wait_sec=8)["receipt"]["page"]["plan"]
    _join(owner)
    admitted, release = threading.Event(), threading.Event()
    actual = owner._free_drives

    def hold(*args):
        admitted.set()
        assert release.wait(10)
        return actual(*args)

    monkeypatch.setattr(owner, "_free_drives", hold)
    notices, frames = [], []
    host = SimpleNamespace(DRIVE_ROOT=root, load_state=lambda: {"owner_chat_id": 1},
                           send_with_budget=lambda *args, **_: notices.append(args), append_jsonl=lambda *_: None)

    def put(frame):
        frames.append(frame)
        events.dispatch_event(frame, host)
        raise OSError("put acknowledgement lost")

    ctx = SimpleNamespace(task_id="lost", drive_root=root, budget_drive_root=root, pending_events=[], is_direct_chat=True,
                          event_queue=None if deferred else SimpleNamespace(put_nowait=put))
    try:
        answer = json.loads(_free_storage(ctx, plan_id=plan, items=["direct:one"], wait_sec=0))
        assert answer["status"] == ("queued" if deferred else "unconfirmed")
        if deferred:
            with pytest.raises(OSError, match="acknowledgement lost"):
                drain_pending_events(ctx, put)
            drain_pending_events(ctx, put)
        assert not ctx.pending_events and admitted.wait(5)
        unknown = call(request_id=answer["request_id"], wait_sec=0)
        assert unknown["status"] == "receipt_unavailable" and "Do not repeat" in unknown["note"]
        assert len(frames) == 1 and frames[0]["type"] == "free_storage_plan"
        events.dispatch_event(dict(frames[0]), host)  # redelivery before the first reply
        assert call(request_id=answer["request_id"], wait_sec=0)["status"] == "receipt_unavailable"
    finally:
        release.set()
        _join(owner)
    result = call(request_id=answer["request_id"], wait_sec=0)
    assert (result["status"], result["receipt"]["items"]) == ("done", ["direct:one"])
    events.dispatch_event(dict(frames[0]), host)  # a settled reply must survive this duplicate as well
    assert call(request_id=answer["request_id"], wait_sec=0) == result and len(notices) == 1
    assert not (root / "task_drives" / "one").exists() and (root / "task_drives" / "two").is_dir()


def test_unknown_whole_pool_send_never_requeues(tmp_path, monkeypatch):
    from ouroboros.tools.control_events import drain_pending_events
    from ouroboros.tools.control_storage import _free_storage
    from supervisor import events

    root = tmp_path / "data"
    _drives(root, [("safe", "direct", "completed", OLD)])
    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("work_folders",))
    out = []
    host = SimpleNamespace(DRIVE_ROOT=root, append_jsonl=lambda _, row: out.append(row))
    ctx = SimpleNamespace(task_id="late", drive_root=root, budget_drive_root=root, event_queue=None, pending_events=[],
                          is_direct_chat=True)
    monkeypatch.setattr(storage_free, "free", owner)
    host.load_state = lambda: {}

    def lost_ack(event):
        out.append(event)
        events.dispatch_event(event, host)  # acceptance did happen; the caller did not see it
        _join(owner)
        _join(owner)  # a bulk listing may have passed its request to the removal thread
        raise OSError("acceptance may already have happened")

    ctx.event_queue = SimpleNamespace(put_nowait=lost_ack)
    answer = json.loads(_free_storage(ctx, dry_run=True, wait_sec=0))
    assert answer["transport"] == "unconfirmed" and answer["status"] == "done" and not ctx.pending_events
    ctx.event_queue = None
    assert json.loads(_free_storage(ctx, wait_sec=0))["status"] == "queued"
    with pytest.raises(OSError, match="may already"):
        drain_pending_events(ctx, lost_ack)
    drain_pending_events(ctx, lost_ack)
    assert not ctx.pending_events and len(out) == 2
    assert not (root / "task_drives" / "safe").exists()


def test_a_preview_and_a_refusal_keep_their_own_replies_across_later_effects(tmp_path, monkeypatch):
    from ouroboros import storage_free_receipts

    root = tmp_path / "data"
    _drives(root, [("live", "direct", "completed", OLD, True)])
    owner = FreeSpace(live=lambda _task: True, guard=_guard, offered=("work_folders",))
    monkeypatch.setattr(storage_free_receipts, "_RETAINED_REPLIES", 2)
    other, sent, said, _ = _through_supervisor(owner, root, monkeypatch, registry=True, task_id="other-root")
    later = []
    release = threading.Event()
    candidates = owner._candidates

    def hold_second_listing(data_root):
        assert release.wait(10)
        return candidates(data_root)

    def before_first_poll(_event):
        _join(owner)
        monkeypatch.setattr(owner, "_candidates", hold_second_listing)
        try:
            later.append(other(dry_run=True, wait_sec=0))
            later.append(other(wait_sec=3))
        finally:
            release.set()

    first, _, first_notice, _ = _through_supervisor(owner, root, monkeypatch, registry=True,
                                                   after_dispatch=before_first_poll)
    preview = first(dry_run=True, wait_sec=0)
    queued, refused = later
    assert preview["ok"] and "preview" in preview["receipt"]
    assert queued["status"] == "requested"
    assert refused["status"] == "refused" and refused["receipt"]["refusal"] == "busy"
    _join(owner)
    assert storage_free_receipts.read_receipt(root, refused["request_id"]) == refused["receipt"]
    assert maintenance_jobs.job(root, REQUEST_JOB)["request_id"] == queued["request_id"]
    assert storage_free_receipts.read_receipt(root, preview["request_id"]) is None
    assert len(sent) == 2 and len(first_notice) == len(said) == 1
    assert (root / "task_drives" / "live").is_dir()


def test_request_read_failure_reports_a_gap_without_resending(tmp_path, monkeypatch):
    from ouroboros import storage_free_receipts, store

    root = tmp_path / "data"
    _drives(root, [("one", "direct", "completed", OLD)])
    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("work_folders",))
    call, sent, _, _ = _through_supervisor(owner, root, monkeypatch, registry=True)

    def busy(*_args, **_options):
        raise store.StoreBusy("fixture")

    monkeypatch.setattr(storage_free_receipts, "read_receipt", busy)
    result = call(dry_run=True, wait_sec=0)
    assert (result["ok"], result["status"], result["receipt"]) == (False, "receipt_unreadable", {})
    _join(owner)
    assert len(sent) == 1 and "Do not repeat" in result["note"]
    assert (root / "task_drives" / "one").is_dir()


def test_busy_receipt_read_waits_briefly_under_persist(tmp_path, monkeypatch):
    from contextlib import closing

    from ouroboros import store, storage_free_receipts as receipts
    from tests._store_journal_shared import exclusive_hold, use_journal

    root = tmp_path / "data"
    use_journal(monkeypatch, "PERSIST")  # an exclusive rollback-journal writer blocks reads as well
    _drives(root, [("one", "direct", "completed", OLD)])
    owner = FreeSpace()
    original = {"request_id": "first", "actor": "mind:test", "state": "done", "outcome": {"removed": 1}}
    receipts.write_receipt(root, original)
    entered, read = threading.Event(), receipts.read_receipt

    with ThreadPoolExecutor(max_workers=1) as worker:
        with closing(exclusive_hold(store.store_path(root))) as hold:
            with pytest.raises(store.StoreBusy):
                receipts.read_receipt(root, "first")
            refusal = owner.request(root, tmp_path, actor="mind:test", request_id="first")
            assert refusal == {"started": False, "reason": "receipt_unreadable"}  # not a new effect

            def waiting(*args, wait_sec):
                assert 0 < wait_sec <= .5
                entered.set()
                return read(*args, wait_sec=wait_sec)

            future = worker.submit(waiting, root, "first", wait_sec=.5)
            assert entered.wait(3)
            hold.execute("ROLLBACK")
        result = future.result(timeout=5)
    assert result == original
    assert owner.request(root, tmp_path, actor="mind:test", request_id="first")["reason"] == "duplicate"
    assert (root / "task_drives" / "one").is_dir() and owner._thread is None


@pytest.mark.parametrize("exact", [False, True], ids=["whole-pool", "exact"])
def test_tool_reads_its_own_refusal_after_the_persist_writer_releases(tmp_path, monkeypatch, exact):
    from contextlib import closing

    from ouroboros import storage_free_receipts as receipts, store
    from supervisor import events
    from tests._store_journal_shared import use_journal

    root = tmp_path / "data"
    use_journal(monkeypatch, "PERSIST")
    _drives(root, [("one", "direct", "completed", OLD)])
    scratch = root / "task_drives" / "one" / "scratch.bin"
    original_bytes = scratch.read_bytes()
    previous = {"request_id": "previous", "actor": "mind:other", "state": "done"}
    receipts.write_receipt(root, previous)
    previous_job = maintenance_jobs.job(root, REQUEST_JOB)
    assert previous_job["request_id"] == "previous"
    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("work_folders",))
    args = {}
    if exact:
        assert owner.preview(root, tmp_path)
        _join(owner)
        args = {"plan_id": owner.projection(root)["plan"], "items": ["direct:one"]}
    prior_thread = owner._thread
    dispatch = events.dispatch_event
    dispatched = []

    def not_admitted(*_args, **_kwargs):
        pytest.fail("neither the refused delivery nor its redelivery may enter Free")

    def dispatch_under_writer(event, host):
        # Called by the fixture's put_nowait, after the registry's own admission.
        if exact:
            assert event["type"] == "free_storage_plan" and event["request"] == {"action": "remove", **args}
        else:
            assert event["type"] == "free_storage" and event["dry_run"] is False
        assert receipts.read_receipt(root, event["request_id"]) is None
        with closing(store.connect(store.store_path(root), store.TIER_ENFORCED,
                                   journal_mode="PERSIST")) as hold:
            assert hold.execute("PRAGMA journal_mode").fetchone()[0].lower() == "persist"
            hold.execute("BEGIN EXCLUSIVE")
            try:
                hold.execute("SELECT 1 FROM meta LIMIT 1").fetchone()
                with pytest.raises(store.StoreBusy):
                    receipts.read_receipt(root, "previous", wait_sec=0)
                dispatch(event, host)
                assert hold.in_transaction
                dispatched.append((event, host))
            finally:
                hold.execute("ROLLBACK")

    monkeypatch.setattr(owner, "_begin", not_admitted)
    monkeypatch.setattr(owner, "start", not_admitted)
    monkeypatch.setattr(events, "dispatch_event", dispatch_under_writer)
    call, sent, said, logs = _through_supervisor(owner, root, monkeypatch, registry=True)
    answer = call(**args, wait_sec=6)
    (event,) = sent
    ((delivered, host),) = dispatched
    assert delivered == event
    assert (answer["ok"], answer["status"], answer["transport"]) == (False, "refused", "live")
    receipt = answer["receipt"]
    assert answer["request_id"] == receipt["request_id"] == event["request_id"]
    assert (receipt["state"], receipt["refusal"], receipt["actor"]) == (
        "failed", "receipt_unreadable", "mind:mind-test",
    )
    assert "may have acted" in answer["note"] and "Do not repeat" in answer["note"]
    assert "preview" not in receipt and "outcome" not in receipt
    assert receipts.read_receipt(root, event["request_id"]) == receipt

    dispatch(dict(event), host)  # Same delivery id; not another tool call with a new id.
    assert receipts.read_receipt(root, event["request_id"]) == receipt
    assert receipts.read_receipt(root, "previous") == previous
    assert maintenance_jobs.job(root, REQUEST_JOB) == previous_job
    assert not said and not logs and owner._thread is prior_thread
    assert scratch.read_bytes() == original_bytes


@pytest.mark.parametrize("prior", ["fresh", "addressed", "legacy", "effect-first", "refusal-first"])
def test_busy_free_admission_publishes_an_addressed_refusal_without_erasing_effects(tmp_path, monkeypatch, prior):
    from contextlib import closing

    from ouroboros import store, storage_free_receipts as receipts
    from supervisor import events
    from tests._store_journal_shared import exclusive_hold, use_journal

    root = tmp_path / "data"
    use_journal(monkeypatch, "PERSIST")
    _drives(root, [("one", "direct", "completed", OLD)])
    owner = FreeSpace()
    _call, sent, said, _ = _through_supervisor(owner, root, monkeypatch)
    host = SimpleNamespace(DRIVE_ROOT=root, load_state=lambda: {"owner_chat_id": 1},
                           send_with_budget=lambda *args, **kwargs: said.append(args), append_jsonl=lambda *_: None)
    event = {"request_id": "this-request", "task_id": "mind-test", "type": "free_storage", "dry_run": False}
    before = {"request_id": "this-request", "actor": "mind:first", "state": "done", "outcome": {"removed": 1}}
    write = receipts.write_receipt
    write(root, {"request_id": "another-request", "actor": "mind:first", "state": "done"})
    if prior == "addressed":
        write(root, before)
    elif prior == "legacy":
        with store.open_store(root, write=True) as txn:
            txn.set_meta(maintenance_jobs.PREFIX + REQUEST_JOB, before)
    last_job = maintenance_jobs.job(root, REQUEST_JOB)
    publishing, resume, published = (threading.Event() for _ in range(3))
    publications = []

    def gate(root, receipt, **options):
        assert receipt["refusal"] == "receipt_unreadable"
        publications.append(receipt["request_id"])
        publishing.set()
        assert resume.wait(10)  # leave the real publisher between dequeue and its write
        result = write(root, receipt, **options)
        if result != "busy":
            published.set()
        return result

    def not_admitted(*_args, **_options):
        pytest.fail("neither the refused delivery nor its duplicate may start Free")

    monkeypatch.setattr(receipts, "write_receipt", gate)
    monkeypatch.setattr(owner, "_begin", not_admitted)
    monkeypatch.setattr(owner, "start", not_admitted)
    try:
        with ThreadPoolExecutor(max_workers=1) as worker:
            with closing(exclusive_hold(store.store_path(root))) as hold:
                worker.submit(events.dispatch_event, event, host).result(timeout=3)
                assert publishing.wait(3), "the handler returned and queued a write while PERSIST still blocks reads"
                hold.execute("ROLLBACK")
            worker.submit(events.dispatch_event, event, host).result(timeout=3)
            if prior == "effect-first":
                write(root, before)  # original operation's result reaches disk before the refusal publisher
            resume.set()
            assert published.wait(5)
    finally:
        resume.set()

    result = receipts.read_receipt(root, event["request_id"])
    if prior in ("fresh", "refusal-first"):
        assert result["state"] == "failed" and result["refusal"] == "receipt_unreadable"
        assert maintenance_jobs.job(root, REQUEST_JOB) == last_job
    if prior == "refusal-first":
        write(root, before)  # a real late result supersedes the admission-only receipt; it is never rerun
    if prior != "fresh":
        write(root, {"request_id": "later-unrelated", "actor": "mind:other", "state": "done"})
        assert receipts.read_receipt(root, event["request_id"]) == before
    assert publications == [event["request_id"]] and not sent and not said and owner._thread is None
    assert (root / "task_drives" / "one").is_dir()


@pytest.mark.parametrize("actor", ["readonly_child", "cyber_child", "unverified_place", "place_without_grant", "place_with_grant"])
def test_scoped_free_uses_the_registry_grant_and_returns_counts(tmp_path, monkeypatch, actor):
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.presence_authority import presence_ceiling_payload
    from tests._presence_authority_fixtures import _resolution
    from tests.frozen_presence_authority import build_presence_capability_ceiling
    from tests.frozen_presence_capabilities import PresenceToolTarget
    from tests.test_acting_subagents import _enable_cyber_mode_for_test

    root = tmp_path / "data"
    _drives(root, [("another-root", "direct", "completed", OLD)])
    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("work_folders",))
    granted = actor in {"unverified_place", "place_with_grant"}
    ceiling = build_presence_capability_ceiling(skill_name="fixture", skill_content_hash="c" * 64,
        state_fingerprint="d" * 64, resolution=_resolution(*([PresenceToolTarget("builtin", "free_storage")] if granted else [])))
    child = actor.endswith("_child")
    metadata = ({"parent_task_id": "parent", "delegation_role": "subagent"} if child else
                {"presence": {} if actor == "unverified_place" else {"binding_id": "fixture-place"}})
    context = {"is_direct_chat": False, "task_metadata": metadata}
    if actor == "cyber_child":
        _enable_cyber_mode_for_test(monkeypatch)
        context["task_constraint"] = TaskConstraint(mode="acting_subagent", surface="self_worktree",
                                                    write_root=str(tmp_path / "repo"))
    if not child:
        context["task_contract"] = {"capability_ceiling": presence_ceiling_payload(ceiling)}
    call, sent, said, _ = _through_supervisor(owner, root, monkeypatch, registry=True, task_id="actor", context=context)
    if actor in {"place_with_grant", "cyber_child"}:
        preview = call(dry_run=True, wait_sec=8)
        _join(owner)
        assert preview["ok"] and preview["receipt"]["preview"]["pool"]["count"] == 1
        assert "another-root" not in json.dumps(preview) and "groups" not in preview["receipt"]["preview"]
        assert "page" not in preview["receipt"]
        for args in ({"plan_id": "held"}, {"plan_id": "held", "items": ["direct:another-root"]},
                     {"request_id": preview["request_id"]}):
            answer = call(**args, wait_sec=0)
            assert (answer["ok"], answer["status"], answer["reason"]) == (False, "refused", "access_blocked")
            assert "Ask in Main" in answer["note"] and "another-root" not in json.dumps(answer)
        assert len(sent) == len(said) == 1
        assert (root / "task_drives" / "another-root").is_dir()
        run = call(wait_sec=8)
        _join(owner)
        assert run["ok"] and run["receipt"]["outcome"]["selected"] == 1 and "another-root" not in json.dumps(run)
        assert len(said) == 2 and [event["type"] for event in sent] == ["free_storage", "free_storage"]
        assert not (root / "task_drives" / "another-root").exists()
    else:
        refusal = call(dry_run=True, wait_sec=0)
        assert (refusal["reason"] == "access_blocked" if isinstance(refusal, dict) else "free_storage" in refusal)
        assert not sent and not said and (root / "task_drives" / "another-root").is_dir()


@pytest.mark.parametrize("event_type", [" free_storage ", "free_storage_plan "], ids=["legacy-padding", "plan-padding"])
def test_free_dispatch_refuses_noncanonical_type(tmp_path, monkeypatch, event_type):
    from ouroboros.storage_free_receipts import INVALID_REQUEST
    from supervisor import events

    calls, receipts, diagnostics = [], [], []
    monkeypatch.setattr(storage_free, "free", SimpleNamespace(
        request=lambda *args, **kwargs: calls.append("request"),
        items=lambda *args, **kwargs: calls.append("items"),
    ))
    monkeypatch.setattr("ouroboros.storage_free_receipts.queue_receipt",
                        lambda root, row, **kwargs: receipts.append((root, row, kwargs)))
    host = SimpleNamespace(DRIVE_ROOT=tmp_path, append_jsonl=lambda _path, row: diagnostics.append(row))
    events.dispatch_event({"type": event_type, "task_id": "fixture", "request_id": "fixture-1",
                           "dry_run": False}, host)
    assert not calls and not diagnostics
    assert receipts == [(tmp_path, {"request_id": "fixture-1", "actor": "mind:fixture",
                                   "state": "failed", "refusal": INVALID_REQUEST}, {"page_only": False})]


@pytest.mark.parametrize("lane", ["main", "deferred", "worker"])
def test_old_free_consumer_accepts_transport_stamps_and_rejects_mixed_frames(tmp_path, monkeypatch, lane):
    import time

    from ouroboros.storage_free_receipts import read_receipt
    from ouroboros.tools.control_events import drain_pending_events
    from ouroboros.tools.control_storage import _free_storage
    from supervisor import events
    from supervisor.event_observation import ObservedEventQueue
    from supervisor.log_addressing import TASK_LINEAGE_FIELDS, task_event_queue

    root = tmp_path / "data"
    _drives(root, [(name, "direct", "completed", OLD) for name in ("one", "two")])
    owner = FreeSpace(live=lambda _task: False, guard=_guard, offered=("work_folders",))
    monkeypatch.setattr(storage_free, "free", owner)
    monkeypatch.setattr("ouroboros.server_maintenance.DATA_DIR", root)
    monkeypatch.setattr("ouroboros.tool_access_paths.canonical_data_root", lambda _ctx: root)
    said, logs, bus = [], [], ObservedEventQueue()
    host = SimpleNamespace(DRIVE_ROOT=root, load_state=lambda: {"owner_chat_id": 1},
                           send_with_budget=lambda *args, **kwargs: said.append(args),
                           append_jsonl=lambda _path, row: logs.append(row))
    direct = lane != "worker"
    task = {"id": f"free-{lane}", "chat_id": 1 if direct else 0, "_is_direct_chat": direct,
            "_execution_owner": {"lane": "conversation" if direct else "pool"},
            **dict.fromkeys(TASK_LINEAGE_FIELDS, "fixture")}
    endpoint = task_event_queue(bus, task, initiator="consciousness" if lane == "deferred" else "")
    ctx = SimpleNamespace(task_id=task["id"], drive_root=root, budget_drive_root=root, pending_events=[],
                          event_queue=endpoint if lane == "main" else None, is_direct_chat=direct,
                          task_metadata={"root_task_id": task["id"], "delegation_role": "root"})

    def emit(**args):
        answer = json.loads(_free_storage(ctx, wait_sec=0, **args))
        assert answer["status"] == ("requested" if lane == "main" else "queued")
        if lane == "deferred":
            drain_pending_events(ctx, lambda row: endpoint.put({**row, "worker_id": 5}))
        elif lane == "worker":
            drain_pending_events(ctx, lambda row: endpoint.put({**row, "worker_id": 6}))
        ((frame, _, _, _),) = bus.drain(1)
        assert frame["request_id"] == answer["request_id"]
        if "plan_id" not in args:
            assert type(frame["dry_run"]) is bool
        else:
            assert frame["type"] == "free_storage_plan" and "dry_run" not in frame
        if direct:
            assert frame["chat_id"] == 1 and frame["_is_direct_chat"] is True
            assert all(frame[key] == task[key] for key in TASK_LINEAGE_FIELDS)
        if lane == "deferred":
            assert frame["initiator"] == "consciousness" and frame["worker_id"] == 5
        if lane == "worker":
            assert frame["worker_id"] == 6 and "chat_id" not in frame
        return frame

    def receipt(rid):
        until = time.monotonic() + 6
        while True:
            # A PERSIST writer can block the read itself while publishing the refusal.
            row = read_receipt(root, rid, wait_sec=max(0, until - time.monotonic()))
            remaining = until - time.monotonic()
            if row is not None or remaining <= 0:
                return row
            time.sleep(min(.02, remaining))

    preview = emit(dry_run=True)
    events.dispatch_event(preview, host)
    _join(owner)
    assert receipt(preview["request_id"])["preview"]["pool"]["count"] == 2
    last_job = maintenance_jobs.job(root, REQUEST_JOB)
    for extra in ({"selection": None}, {"plan": "held"}, {"request": {}}, {"items": []}, {"plan_id": None},
                  {"itzms": ["direct:one"]}, {"dry_run": None}, {"dry_run": 0}, {}):
        event = {**emit(), **extra}
        if not extra:
            del event["dry_run"]
        events.dispatch_event(event, host)
        outcome = receipt(event["request_id"])
        assert (outcome["state"], outcome["refusal"]) == ("failed", "invalid_request")
        assert (root / "task_drives" / "one").is_dir() and owner.projection(root)["state"] == "ready"
    assert maintenance_jobs.job(root, REQUEST_JOB) == last_job and len(said) == 1 and not logs
    plan = owner.projection(root)["plan"]
    page = emit(plan_id=plan)
    events.dispatch_event(page, host)
    assert receipt(page["request_id"])["page"]["items"][0]["id"] == "direct:one"
    assert maintenance_jobs.job(root, REQUEST_JOB) == last_job and len(said) == 1
    late_plan = emit(plan_id=plan, items=["direct:one"])
    assert late_plan["request"] == {"action": "remove", "plan_id": plan, "items": ["direct:one"]}
    with monkeypatch.context() as old:
        old.delitem(events.EVENT_HANDLERS, "free_storage_plan")  # the old receiver's missing dispatch key
        events.dispatch_event(late_plan, host)
    assert [(row["type"], row["event_type"]) for row in logs] == [("unknown_worker_event", "free_storage_plan")]
    assert read_receipt(root, late_plan["request_id"]) is None and (root / "task_drives" / "one").is_dir()
    mixed = {**emit(plan_id=plan, items=["direct:one"]), "dry_run": False}
    events.dispatch_event(mixed, host)
    assert receipt(mixed["request_id"])["refusal"] == "invalid_request"
    assert maintenance_jobs.job(root, REQUEST_JOB) == last_job and (root / "task_drives" / "one").is_dir()
    exact = emit(plan_id=plan, items=["direct:one"])
    events.dispatch_event(exact, host)
    _join(owner)
    assert receipt(exact["request_id"])["items"] == ["direct:one"]
    assert not (root / "task_drives" / "one").exists() and (root / "task_drives" / "two").is_dir()
    whole = emit()
    assert whole["dry_run"] is False
    events.dispatch_event(whole, host)
    _join(owner)
    _join(owner)
    run = receipt(whole["request_id"])
    assert run["state"] == "done" and run["outcome"]["selected"] == 1 and len(said) == 3
    assert not (root / "task_drives" / "two").exists()
    assert not (root / "task_drives" / "one").exists()
