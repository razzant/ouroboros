"""Admission evidence survives promotion, conversion and repeated recovery."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

from ouroboros import projects_registry as registry
from ouroboros.task_results import load_task_result, write_task_result
from tests._store_shared import unreadable_result
from tests.test_schedule_occurrence import _row
from tests.test_swarm_host_admission import host  # noqa: F401



def convert(host, tid="converted"):  # noqa: F811
    from ouroboros.gateway.projects import api_project_from_task

    async def body():
        return {"task_id": tid, "id": "chosen", "name": "Chosen"}
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=host.root)), json=body)
    response = host.run_async(api_project_from_task(request))
    return response, json.loads(response.body)


def admit(host, tmp_path, *, scoped=False, tid="converted"):  # noqa: F811
    from supervisor import queue

    folder = tmp_path / "prepared-folder"
    folder.mkdir(exist_ok=True)
    basis = registry.project_scope_admission(host.root, workspace_root=str(folder) if scoped else "")
    row = queue.enqueue_task({"id": tid, "type": "task", "text": "Synthetic work", "chat_id": 1,
                              "root_task_id": tid, "project_id": basis["project_id"],
                              "workspace_root": str(folder), "_project_admission": basis})
    assert not row.get("_admission_blocked")
    return row


@pytest.mark.parametrize("authority", ["malformed", "missing", "readable"])
def test_bare_promotion_checks_scope_before_drive_effects(host, tmp_path, monkeypatch, authority):  # noqa: F811
    from ouroboros import headless
    from supervisor.events_project_routing import _handle_promote_chat_to_task

    folder = tmp_path / "bare-workspace"
    folder.mkdir()
    path = registry._registry_path(host.root)
    if authority != "missing":
        registry.create_project(host.root, "unrelated")
    if authority == "malformed":
        path.write_text("{torn", encoding="utf-8")
    if authority == "unreadable":
        original_open = type(path).open
        def denied(self, *args, **kwargs):
            if self == path:
                raise PermissionError("synthetic authority failure")
            return original_open(self, *args, **kwargs)
        monkeypatch.setattr(type(path), "open", denied)
    drives = []
    prepare = headless.prepare_task_drive
    def captured(*args, **kwargs):
        drives.append(args)
        return prepare(*args, **kwargs)
    monkeypatch.setattr(headless, "prepare_task_drive", captured)
    result = _handle_promote_chat_to_task({"task_id": "bare", "routing_token": "ours",
        "objective": "Use this folder", "workspace_root": str(folder), "chat_id": 1}, host.ctx)
    if authority in {"malformed", "unreadable"}:
        assert result["reason"] == "project_routing_fence_lookup_failed"
        assert not host.pending and not drives
        assert load_task_result(host.root, "bare")["admission_outcome"] == "never_admitted"
    else:
        assert result["status"] == "scheduled" and len(drives) == 1
        [queued] = host.pending
        assert queued["project_id"].startswith("proj_")
        assert queued["_project_admission"]["project"] is None
        assert queued["workspace_root"] == str(folder)


def test_a_start_in_a_folder_whose_id_a_deleted_project_reserved_is_not_that_projects_work(host, tmp_path):  # noqa: F811
    """#6787: a Project holding a folder's hash id with another folder (live, deleting or tombstoned) keeps
    its own chat, shelf and deletion fence; bare starts in the unclaimed folder through POST /api/tasks and
    promotion take the folder's first free derived generation without registering a Project, while genuine
    folder owners still route into their room."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import config
    from ouroboros.gateway.tasks import api_tasks_create
    from ouroboros.headless import HEADLESS_TASKS_DIR
    from ouroboros.project_facts import resolve_project_id, unbound_project_id
    from supervisor import queue, workers
    from supervisor.events_project_routing import _handle_promote_chat_to_task

    assert config.DATA_DIR == host.root
    garden, shed = tmp_path / "garden", tmp_path / "shed"
    garden.mkdir()
    shed.mkdir()
    stray = registry.project_scope_admission(host.root, workspace_root=str(garden))["project_id"]
    chat = registry.create_project(host.root, stray, working_dir=str(shed))["chat_id"]
    gen1 = registry.project_scope_admission(host.root, workspace_root=str(garden))["project_id"]
    assert gen1 != stray
    assert [unbound_project_id({"workspace_root": str(folder)}) for folder in (garden, shed)] == [gen1, stray]
    app = Starlette(routes=[Route("/api/tasks", api_tasks_create, methods=["POST"])])
    app.state.drive_root, app.state.repo_dir = host.root, workers.REPO_DIR

    def post(tid, **scope):
        with TestClient(app) as client:
            return client.post("/api/tasks", json={"task_id": tid, "description": "Synthetic work",
                                                   "memory_mode": "empty", **scope})

    def queued():
        [row] = host.pending  # exactly one start since the last look
        host.pending.clear()
        return row

    def api_start(tid, folder):
        response = post(tid, workspace_root=str(folder))
        assert response.status_code == 200, response.text
        row, record = queued(), load_task_result(host.root, tid)
        assert (record["status"], record["project_id"], record["chat_id"]) == (
            "scheduled", row["project_id"], row["chat_id"])
        owner = row["_project_admission"]["project"]
        return row["project_id"], row["chat_id"], owner and owner["id"]

    def promote(tid, **scope):
        return _handle_promote_chat_to_task({"task_id": tid, "routing_token": tid, "objective": "Synthetic work",
                                             "chat_id": 1, **scope}, host.ctx)

    assert api_start("garden-api", garden) == (gen1, 0, None)
    assert api_start("shed-api", shed) == (stray, chat, stray)
    assert [row["id"] for row in registry.list_projects(host.root)] == [stray]

    registry.begin_project_deletion(host.root, stray)
    assert resolve_project_id({"id": "legacy-deleting", "workspace_root": str(garden)}) == gen1
    assert promote("garden-deleting", workspace_root=str(garden))["status"] == "scheduled"
    assert queued()["project_id"] == gen1
    registry.complete_project_deletion(host.root, stray)
    assert resolve_project_id({"id": "legacy-deleted", "workspace_root": str(garden)}) == gen1

    assert api_start("garden-after-api", garden) == (gen1, 0, None)
    response = post("tombstoned-api", project_id=stray)
    assert response.status_code == 409, response.text
    admission = response.json()["admission"]
    assert (admission["reason_code"], admission["project_lifecycle"]) == ("project_routing_fence", "tombstoned")
    record = load_task_result(host.root, "tombstoned-api")
    assert (record["admission_outcome"], record["reason_code"]) == ("never_admitted", "project_routing_fence")
    assert "tombstoned-api" not in queue.ADMISSION_RESERVATIONS and not host.pending
    assert not (host.root / HEADLESS_TASKS_DIR / "tombstoned-api").exists()

    result = promote("garden-work", workspace_root=str(garden))
    assert result["status"] == "scheduled", result
    row = queued()
    assert (row["project_id"], row["_project_admission"]["project"], row["workspace_root"]) == (
        gen1, None, str(garden))
    refused = promote("names-the-id", project_id=stray)
    assert (refused["status"], refused.get("reason")) == ("needs_manual_target", "project_routing_fence"), refused
    assert not host.pending and registry.list_projects(host.root) == []  # nothing registered for the new work
    assert registry.project_scope_admission(host.root, project_id=stray)["project"]["lifecycle"] == "tombstoned"


@pytest.mark.parametrize("opened_by", ["its own start", "a person", "the host"])
def test_sleeping_work_outlives_a_restart_after_its_id_became_a_project(host, tmp_path, monkeypatch, opened_by):  # noqa: F811
    """Work admitted under an id that no Project had: taken from its folder, or named through the task API. One is
    registered under it later: by new work that it starts in a second folder under this very id, by a person, or by
    the host, which registers the shelf such work writes its notes on. Asleep through a restart, the work goes on
    from its saved point as it was admitted: its own folder, its own chat, no room."""
    from starlette.requests import Request
    from ouroboros.gateway.tasks import _create_task_from_body
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.tools.project_journal import append_journal_milestone
    from supervisor import queue, workers
    from supervisor.events_project_routing import _handle_promote_chat_to_task
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests._budget_pause_exact_helpers import cold_park
    from tests.worker_pool_support import worker

    registry.create_project(host.root, "unrelated")

    def start(tid, **event):
        folder = tmp_path / tid
        folder.mkdir()
        answer = _handle_promote_chat_to_task({"task_id": tid, "routing_token": tid, "objective": "Use this folder",
                                               "workspace_root": str(folder), "chat_id": 1, **event}, host.ctx)
        assert answer["status"] == "scheduled", answer

    if opened_by == "its own start":
        start("first")
    else:
        request = Request({"type": "http", "app": SimpleNamespace(state=SimpleNamespace(
            drive_root=host.root, repo_dir=workers.REPO_DIR))})
        response = _create_task_from_body(request, {"task_id": "first", "description": "Check seedlings",
                                                    "project_id": "garden-notes", "memory_mode": "empty"})
        assert response.status_code == 200, response.body
    [first] = host.pending
    scope = first["project_id"]
    assert first["_project_admission"]["project"] is None
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    if opened_by == "its own start":
        start("second", project_id=scope)
        host.pending.clear()
    elif opened_by == "a person":
        registry.create_project(host.root, scope, name="Garden Notes")
    else:
        assert append_journal_milestone(scope, "note", "Beds are ready", task_id="first")
        assert registry.reconcile_projects(host.root) == 1
    assert registry.get_project(host.root, scope)["lifecycle"] == "active"
    cold_park(host.root, monkeypatch, workers, queue, "first", wake_after_sec=3600)
    assert queue.persist_queue_snapshot()
    host.pending.clear()

    assert queue.restore_pending_from_snapshot() == 1
    [row] = host.pending
    assert row["_budget_pause"]["reason"] == "sleep" and not row.get("_project_admission_restore_hold")
    assert write_owner_message(row["drive_root"], "Go on", "first", msg_id="wake")
    [wake] = wake_ready_sleepers(queue, only="first")
    assert wake["ok"], wake
    workers.WORKERS[0].busy_task_id = None
    workers.assign_tasks()
    assert [task["id"] for task in sent] == ["first", "first"] and sent[1]["_budget_pause_resume"]["grant_id"]
    kept = ("project_id", "chat_id", "workspace_root", "drive_root", "_project_admission")
    assert {key: sent[1].get(key) for key in kept} == {key: first.get(key) for key in kept}
    assert registry.project_binding_for_task(host.root, "first", strict=True) is None


def test_explicit_promotion_cannot_write_into_replacement_incarnation(host, tmp_path, monkeypatch):  # noqa: F811
    from ouroboros import workspace_admission
    from supervisor.events_project_routing import _handle_promote_chat_to_task

    original = registry.create_project(host.root, "target")
    folder = tmp_path / "explicit-folder"
    folder.mkdir()
    resolve = workspace_admission.resolve_room_workspace
    def replace(*args, **kwargs):
        resolved = resolve(*args, **kwargs)
        registry._registry_path(host.root).write_text('{"projects": []}', encoding="utf-8")
        registry.create_project(host.root, "target")
        return resolved
    monkeypatch.setattr(workspace_admission, "resolve_room_workspace", replace)
    result = _handle_promote_chat_to_task({"task_id": "replacement", "routing_token": "ours",
        "objective": "Use chosen folder", "project_id": "target", "workspace_root": str(folder),
        "chat_id": 1}, host.ctx)
    assert result["reason"] == "project_routing_fence_changed" and not host.pending
    replacement = registry.get_reserved_project(host.root, "target")
    assert replacement["routing_incarnation"] != original["routing_incarnation"]
    assert replacement["working_dir"] == ""


@pytest.mark.parametrize("scoped", [False, True])
def test_ui_conversion_keeps_prepared_resource_through_recovery(host, tmp_path, monkeypatch, scoped):  # noqa: F811
    from supervisor import queue

    prepared = admit(host, tmp_path, scoped=scoped)
    write_task_result(host.root, "converted", "scheduled")
    folder = prepared["workspace_root"]
    response, answer = convert(host)
    assert response.status_code == 200
    chosen = answer["project"]
    assert prepared["_project_admission"] == registry.project_admission_basis("chosen", chosen, frozen=True)
    basis = copy.deepcopy(prepared["_project_admission"])
    registry.update_project(host.root, "chosen", working_dir=str(tmp_path / "new-default"))
    assert queue.persist_queue_snapshot()
    host.pending.clear()
    assert queue.restore_pending_from_snapshot() == 1
    [recovered] = host.pending
    assert recovered["project_id"] == "chosen" and recovered["workspace_root"] == folder
    current = registry.project_admission_basis(
        "chosen", registry.get_reserved_project(host.root, "chosen"), frozen=True)
    assert current["project"]["routing_incarnation"] == basis["project"]["routing_incarnation"]
    assert current != basis  # placement refreshes the room, never the prepared working folder
    assert recovered["_project_admission"] == current
    assert not recovered.get("_project_admission_restore_hold")


@pytest.mark.parametrize("stale", [False, True])
def test_api_conversion_binding_overrides_old_result_scope_on_restore(host, tmp_path, monkeypatch, stale):  # noqa: F811
    from starlette.requests import Request
    from ouroboros.gateway.tasks import _create_task_from_body
    from supervisor import queue, workers
    from tests.test_project_hold_recovery import resume_after_app_stop, worker

    folder = tmp_path / "api-folder"
    folder.mkdir()
    request = Request({"type": "http", "app": SimpleNamespace(state=SimpleNamespace(
        drive_root=host.root, repo_dir=workers.REPO_DIR))})
    response = _create_task_from_body(request, {
        "task_id": "converted", "description": "Keep the original API work",
        "workspace_root": str(folder), "memory_mode": "empty"})
    assert response.status_code == 200, response.body
    original = load_task_result(host.root, "converted")
    assert original["project_id"].startswith("proj_")
    response, answer = convert(host)
    assert response.status_code == 200, answer
    assert registry.project_binding_for_task(host.root, "converted")["project_id"] == "chosen"
    assert load_task_result(host.root, "converted")["project_id"] == original["project_id"]
    prepared = copy.deepcopy(host.pending[0])
    assert queue.persist_queue_snapshot()
    if stale:
        alive = queue.QUEUE_SNAPSHOT_PATH.with_name("queue.alive")
        snapshot = json.loads(alive.read_text(encoding="utf-8"))
        snapshot["ts"] = "2000-01-01T00:00:00Z"
        alive.write_text(json.dumps(snapshot), encoding="utf-8")
    host.pending.clear()
    assert queue.restore_pending_from_snapshot() == 1
    assert bool(host.pending[0].get("_project_admission_restore_hold")) is stale
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent
    resume_after_app_stop(host, "converted")
    workers.assign_tasks()
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["converted"]
    for key in ("project_id", "drive_root", "text"):
        assert sent[0].get(key) == prepared.get(key)
    assert sent[0]["workspace_root"] == str(folder)  # Placement keeps the explicit API folder, not the room's none.
    assert sent[0]["_project_admission"] == registry.project_admission_basis("chosen", answer["project"], frozen=True)
    assert load_task_result(host.root, "converted")["status"] == "running"
    assert not host.attempts


@pytest.mark.parametrize("scoped", [False, True])
def test_in_task_conversion_uses_chosen_row_for_retry(host, tmp_path, scoped):  # noqa: F811
    from supervisor import queue
    from supervisor.worker_promotion import ensure_project_scope

    prepared = admit(host, tmp_path, scoped=scoped)
    original = copy.deepcopy(prepared)
    host.pending.clear()
    host.running[prepared["id"]] = {"task": prepared}
    # A sibling's origin is provenance only; the explicit target still names the room.
    if scoped:
        from ouroboros.project_dialogue import build_owner_message_ref
        ref = build_owner_message_ref(chat_id=1, client_message_id="origin", ts="2026-01-01T00:00:00Z", text="Work")
        prepared.update(origin_message_ref=ref, origin_message_text="Work")
        original = copy.deepcopy(prepared)
        registry.create_project(host.root, "chosen")
        registry.bind_task_to_project(host.root, "sibling", "chosen", origin={"ref": ref, "text": "Work"})
    result = ensure_project_scope({"task_id": "converted", "project_id": "chosen"}, host.ctx)
    assert result["status"] == "delivered"
    chosen = registry.get_reserved_project(host.root, "chosen")
    assert prepared == original  # RUNNING execution resources do not move.
    host.running.clear()
    retried = queue.enqueue_task(prepared)
    assert not retried.get("_admission_blocked") and retried["workspace_root"] == prepared["workspace_root"]
    assert retried["_project_admission"] == registry.project_admission_basis("chosen", chosen, frozen=True)


@pytest.mark.parametrize("carrier", ["absent", "main", "derived"])
def test_conversion_bind_failure_preserves_scope_and_exact_carrier(host, tmp_path, monkeypatch, carrier):  # noqa: F811
    from supervisor import queue

    prepared = admit(host, tmp_path, scoped=carrier == "derived")
    if carrier == "absent":
        prepared.pop("_project_admission")
    before = copy.deepcopy(prepared)
    assert queue.persist_queue_snapshot()
    saved = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    marked = []
    def refuse(*args, **kwargs):
        marked.append(copy.deepcopy(prepared))
        raise ValueError("synthetic refused bind")
    monkeypatch.setattr(registry, "bind_task_to_project", refuse)
    response, _ = convert(host)
    assert marked == [before]  # Binding commits before any pending mark, so no rollback is needed.
    assert response.status_code >= 400 and prepared == before
    assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved


@pytest.mark.parametrize(("schedule", "timestamp"), [(False, "old"), (False, "absent"), (True, "invalid")])
def test_project_hold_survives_early_restore_pruning(host, tmp_path, monkeypatch, timestamp, schedule):  # noqa: F811
    from supervisor import queue

    registry.create_project(host.root, "chosen")
    if schedule:
        _row(SimpleNamespace(queue=queue), project_id="chosen", intent={"kind": "explicit_none"})
        queue.check_scheduled_tasks()
        [prepared] = host.pending
    else:
        prepared = queue.enqueue_task({"id": "held", "type": "task", "text": "Work",
                                      "project_id": "chosen", "chat_id": 1})
    assert queue.persist_queue_snapshot()
    registry._registry_path(host.root).write_text("{torn", encoding="utf-8")
    host.pending.clear()
    queue.restore_pending_from_snapshot()
    [held] = host.pending
    assert held["_project_admission_restore_hold"]
    if schedule:
        unreadable_result(monkeypatch, prepared["id"])  # its result row cannot be read: the hold still survives
    snapshot = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    if timestamp == "absent":
        snapshot.pop("ts", None)
    else:
        snapshot["ts"] = "2000-01-01T00:00:00Z" if timestamp == "old" else "invalid"
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snapshot), encoding="utf-8")
    host.pending.clear()
    assert queue.restore_pending_from_snapshot() == 1
    [retained] = host.pending
    assert retained["id"] == prepared["id"]
    assert retained["_project_admission"] == held["_project_admission"]
    assert retained["_project_admission_restore_hold"] == held["_project_admission_restore_hold"]
    assert not retained.get("_terminalization_retry")
    assert queue.persist_queue_snapshot(reason="startup")
    assert json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))["pending"][0]["task"]["id"] == prepared["id"]


@pytest.mark.parametrize("present", [False, True])
def test_absent_and_historical_null_carriers_remain_distinct(host, present):  # noqa: F811
    from supervisor import queue

    registry.create_project(host.root, "chosen")
    raw = {"id": "legacy", "type": "task", "text": "Work", "chat_id": 1, "project_id": "chosen"}
    if present:
        raw["_project_admission"] = None
    host.pending.append(raw)
    assert queue.persist_queue_snapshot()
    saved = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))["pending"][0]["task"]
    assert ("_project_admission" in saved) == present
    host.pending.clear()
    queue.restore_pending_from_snapshot()
    [restored] = host.pending
    if present:
        assert restored["_project_admission"] is None and restored["_project_admission_restore_hold"]
        assert not load_task_result(host.root, "legacy")
    else:
        # A legacy snapshot has no positive pre-handoff proof. Retention must
        # preserve absence, not capture today's identity to enable replay.
        assert "_project_admission" not in restored
        assert restored["_project_admission_restore_hold"]


def test_present_null_is_refused_before_current_identity_capture(host):  # noqa: F811
    from supervisor import queue

    registry.create_project(host.root, "chosen")
    denied = queue.enqueue_task({"id": "null", "type": "task", "chat_id": 1,
                                "project_id": "chosen", "_project_admission": None})
    assert denied["_admission_blocked"] == "project_routing_fence_lookup_failed"
    assert not host.pending


@pytest.mark.parametrize("ending", ["completed", "cancelled", "cancel_intent"])
def test_project_hold_keeps_terminal_and_cancel_authority_independent(host, tmp_path, ending):  # noqa: F811
    from ouroboros.cancel_intents import request_cancel
    from supervisor import queue

    row = admit(host, tmp_path)
    row["_project_admission_restore_hold"] = {"reason": "project_routing_fence_lookup_failed"}
    assert queue.persist_queue_snapshot()
    snapshot = json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))
    snapshot["ts"] = "2000-01-01T00:00:00Z"
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps(snapshot), encoding="utf-8")
    if ending == "cancel_intent":
        request_cancel(host.root, row["id"], reason="owner stopped")
    else:
        write_task_result(host.root, row["id"], ending, result="settled")
    host.pending.clear()
    queue.restore_pending_from_snapshot()
    assert not host.pending


def test_historical_null_does_not_acquire_a_replacement_room_identity(host):  # noqa: F811
    from supervisor import queue

    original = registry.create_project(host.root, "chosen")
    registry.bind_task_to_project(host.root, "legacy", "chosen", origin={"absent": "system"})
    registry._registry_path(host.root).write_text('{"projects": []}', encoding="utf-8")
    replacement = registry.create_project(host.root, "chosen")
    assert original["routing_incarnation"] != replacement["routing_incarnation"]
    host.pending.extend([
        {"id": "legacy", "type": "task", "chat_id": 1, "project_id": "chosen", "_project_admission": None},
        {"id": "healthy", "type": "task", "chat_id": 1},
    ])
    queue.persist_queue_snapshot()
    host.pending.clear()
    queue.restore_pending_from_snapshot()
    rows = {r["id"]: r for r in host.pending}
    assert set(rows) == {"legacy", "healthy"}
    assert rows["legacy"]["_project_admission"] is None
    assert "unknown historical identity" in rows["legacy"]["_project_admission_restore_hold"]["detail"]
    host.pending.clear()
    queue.restore_pending_from_snapshot()
    assert next(r for r in host.pending if r["id"] == "legacy")["_project_admission"] is None


def test_main_promotion_preserves_absence_in_queue_snapshot_and_result(host):  # noqa: F811
    from supervisor import queue
    from supervisor.events_project_routing import _handle_promote_chat_to_task

    result = _handle_promote_chat_to_task({"task_id": "main", "routing_token": "ours",
        "objective": "Ordinary Main work", "chat_id": 1}, host.ctx)
    assert result["status"] == "scheduled"
    assert "_project_admission" not in result
    assert "_project_admission" not in host.pending[0]
    assert "_project_admission" not in load_task_result(host.root, "main")
    assert "_project_admission" not in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))["pending"][0]["task"]


def test_admission_under_the_queue_lock_waits_on_the_bindings_no_longer_than_a_slice(host, tmp_path, monkeypatch):  # noqa: F811
    """enqueue_task reads the bindings under Q: a busy store answers typed within the short slice (the existing
    refusal), never after the store's full wait; a readable store admits."""
    from ouroboros import store, store_bindings
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from supervisor import queue

    real, waits = store_bindings._current, []

    def busy(*args, **kwargs):
        waits.append(store.bounded_wait(store.STORE_WAIT_SEC))
        raise store.StoreBusy("database is locked", reason="contention")

    monkeypatch.setattr(store_bindings, "_current", busy)
    row = queue.enqueue_task({"id": "busy-1", "type": "task", "text": "Synthetic work", "chat_id": 1, "root_task_id": "busy-1"})
    assert (row.get("_admission_blocked"), row.get("_admission_contention")) == ("contention", True), row  # the hold path
    assert waits == [ACQUISITION_SLICE_SEC]
    monkeypatch.setattr(store_bindings, "_current", real)
    assert not admit(host, tmp_path, tid="calm-1").get("_admission_blocked")
