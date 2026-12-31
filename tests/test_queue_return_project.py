"""One never-dispatched Project root across a version switch and ordinary boots."""

from queue import SimpleQueue
from unittest.mock import patch

import pytest

from ouroboros import project_admission, project_registry_recovery, projects_registry, queue_observation, store_switch
from ouroboros.project_admission import project_hold_fact
from ouroboros.task_results import load_task_result
from ouroboros.utils import utc_now_iso
from ouroboros.work_stop import current_stop
from ouroboros.workspace_admission import protected_overlap
from supervisor import dispatch_choice, git_ops, queue, queue_publication, queue_transfer, worker_assignment, workers
from tests._budget_pause_exact_helpers import _install_queue
from tests._queue_transfer import ALIVE, INTENT, _read, _receipt, _results, _save, _write
from tests._queue_transfer import boot as boot
from tests._queue_transfer import root as root


@pytest.fixture
def profile(tmp_path, monkeypatch):
    # The shared root and boot fixtures use this drive, beside the repo and workspace.
    drive, repo = tmp_path.resolve() / "data", tmp_path.resolve() / "repo"
    (drive / "state").mkdir(parents=True)
    repo.mkdir()
    for module in (git_ops, workers):
        monkeypatch.setattr(module, "REPO_DIR", repo)
    # A semantic refusal reports the unissued task on the next pass. No process-backed bus here.
    bus = SimpleQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda **kw: bus)
    monkeypatch.setattr(queue, "INITIALIZED", False)
    monkeypatch.setattr(queue_publication, "_TRANSFER", None)
    monkeypatch.setattr(queue_transfer, "_COLD", {})
    _write(drive / "state/install.json", {"root": str(drive), "id": "synthetic-install"})
    return drive


def _prepare(root, folder, route):
    folder.mkdir()
    assert not protected_overlap(folder, system_repo_dir=workers.REPO_DIR, drive_root=root)
    room = projects_registry.create_project(root, "target", working_dir=str(folder), settings={})
    projects_registry.bind_task_to_project(root, "waiting", "target", origin={"absent": "system"})
    address = dict(project_id="target", chat_id=room["chat_id"], workspace_root=str(folder),
                   _project_admission=project_admission.project_scope_admission(root, project_id="target"),
                   root_task_id="waiting", admitted_dispatch="none")
    _results(root, waiting=dict(address, task_attempt=1))
    _save(root, dict(address, id="waiting", type="task", text="Check the garden", _attempt=1,
                     workspace_mode="external"))
    # Identical fresh input for the ordinary and transfer paths. _save's old stamp is the stale control.
    if route != "stale":
        alive = root / "state" / ALIVE
        _write(alive, {**_read(alive), "ts": utc_now_iso()})
    if route == "return":
        _write(root / store_switch.INTENT_REL, INTENT)
        queue_transfer.freeze(root, intent=INTENT)
        step = queue_transfer.isolate(root, intent=INTENT)
        _receipt(root, step)
        queue_transfer.validate(root, intent=INTENT, step=step)
        (root / store_switch.INTENT_REL).unlink()
        queue_transfer._COLD.clear()  # the next process, as in _queue_transfer._switch
    return address


def _preview():
    # _install_queue supplies an empty pool with growth disabled. Only the preview has capacity.
    assert not workers.WORKERS and not workers.RUNNING
    assert worker_assignment._assign_before_capacity() is not None
    return dispatch_choice.choose(queue, 5.0)


def _assert_unissued(drive, row, address):
    assert queue.PENDING == [row] and row["id"] == "waiting" and not workers.RUNNING and not workers.WORKERS
    assert all(row[key] == value for key, value in address.items())
    binding = projects_registry.project_binding_for_task(drive, "waiting", strict=True)
    assert (binding["project_id"], binding["project_chat_id"]) == (row["project_id"], row["chat_id"])
    card = load_task_result(drive, "waiting", strict=True)
    assert card["status"] == "scheduled" and card["admitted_dispatch"] == "none" and not card.get("started_at")
    assert not card.get("admitted_dispatch_mark")


@pytest.mark.parametrize("route", ["ordinary", "stale", "return"])
@pytest.mark.parametrize("missing", [False, True])
def test_project_checks_while_awaiting_resume(root, boot, tmp_path, monkeypatch, route, missing):
    folder = tmp_path.resolve() / "assigned"
    address = _prepare(root, folder, route)
    if missing:
        folder.rename(folder.with_name("away"))
    outcome, _ = boot()
    assert outcome["status"] == "published", outcome
    saved = queue_observation.load_queue_document(root)
    stamp = queue_observation.queue_stamp(saved, boot=True)
    assert stamp and bool(saved.get("queue_return")) == (route == "return")
    assert ("ts" not in stamp) == (route == "return")
    q, state, _ = _install_queue(root, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    assert q.restore_pending_from_snapshot() == 1
    [row] = q.PENDING
    deferred = route != "ordinary"
    assert bool(project_hold_fact(row)) == deferred
    # Only the deferred verifier checks the saved folder. The chooser alone tests lane contention.
    blocked = deferred and missing
    stop = current_stop(row)
    assert stop["door"] == "app_stop"
    assert _preview() == []
    assert current_stop(row) == stop and bool(project_hold_fact(row)) == blocked
    with patch.object(project_admission, "read_document", wraps=project_admission.read_document) as read:
        assert _preview() == []
        assert current_stop(row) == stop and bool(project_hold_fact(row)) == blocked
        if not blocked:
            read.assert_not_called()  # Waiting for Resume alone must not re-read the registry.
    answer = q.resume_budget_paused_task(row["id"])
    assert answer["ok"] and not current_stop(row), answer
    assert bool(answer.get("project_admission_hold")) == blocked
    assert _preview() == ([] if blocked else [row])
    _assert_unissued(root, row, address)
    assert folder.exists() == (not missing)
    if blocked:
        assert project_hold_fact(row)["reason"] == "project_routing_fence_lookup_failed"
        folder.with_name("away").rename(folder)
        assert _preview() == [row] and not project_hold_fact(row)
        _assert_unissued(root, row, address)


def test_return_cannot_resume_into_another_incarnation(root, boot, tmp_path, monkeypatch):
    folder = tmp_path.resolve() / "assigned"
    address = _prepare(root, folder, "return")
    folder.rename(folder.with_name("away"))
    data = _read(project_registry_recovery.registry_path(root))
    data["projects"][0]["routing_incarnation"] = "replacement"  # same id, chat, folder and timestamps
    project_registry_recovery.save(root, data)
    assert boot()[0]["status"] == "published"
    q, state, _ = _install_queue(root, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    assert q.restore_pending_from_snapshot() == 1
    [row] = q.PENDING
    # Resume arrives before the first assignment pass. It can only lift the application stop.
    answer = q.resume_budget_paused_task("waiting")
    assert answer["ok"] and answer["project_admission_hold"] and not current_stop(row), answer
    assert _preview() == []
    refusal = project_hold_fact(row)
    assert (refusal["reason"], refusal["ending"]) == ("project_routing_fence_changed", "failed")
    _assert_unissued(root, row, address)
    folder.with_name("away").rename(folder)
    assert _preview() == [] and not q.PENDING and not workers.RUNNING and not workers.WORKERS
    card = load_task_result(root, "waiting", strict=True)
    assert card["status"] == "failed" and not card.get("admitted_dispatch_mark")
