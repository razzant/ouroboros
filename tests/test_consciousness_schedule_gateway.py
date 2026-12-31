"""The owner's schedule controls seen from outside the store: what a lifecycle
action says about a run already admitted, how a worker answers when it cannot
see the live queue, and the gateway that carries the same seam as the agent's
tool. Companion of ``test_consciousness_schedule_controls`` (store, suppression,
transaction and projection), split so each file stays inside one reading window.
"""

from __future__ import annotations

import json
import pathlib

import pytest

from ouroboros import utils as ouro_utils
from supervisor import queue_schedules, schedule_lifecycle
from tests.test_consciousness_schedule_controls import (
    _Queue, _bind, _events, _once_row, _ready, _rows, _skill, _skill_row, _write,
)
from tests._shared import write_queue_document
from tests._schedule_inputs import _gateway


# --- a lifecycle action governs dispatch, not a run already admitted ---------------


def test_disabling_a_schedule_reports_the_run_it_does_not_stop(tmp_path, monkeypatch):
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [{"id": "cron-1", "name": "cron", "enabled": True,
                       "trigger": {"type": "cron", "expr": "0 * * * *"},
                       "task": {"type": "task", "text": "run"}}])
    _Queue.RUNNING = {"w1": {"task": {"metadata": {"schedule_id": "cron-1"}}}}
    outcome = schedule_lifecycle.mutate_scheduled_task("disable", "cron-1", reason="stop future runs",
                                                    actor="agent", drive_root=tmp_path)
    assert outcome["ok"] and outcome["running_or_queued"] is True
    assert _rows(tmp_path)[0]["enabled"] is False


def test_a_worker_reports_unknown_rather_than_claiming_no_run_is_in_flight(tmp_path, monkeypatch):
    """PENDING/RUNNING belong to the SUPERVISOR process, not to every caller.

    ``manage_schedules`` runs in a worker, where those dicts are this process's
    own empty copies; answering False from there would claim nothing this
    schedule started is alive. The worker reads the durable queue snapshot — the
    file the supervisor rewrites on exactly those transitions — and says unknown
    when it is not there.
    """
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [{"id": "cron-1", "name": "cron", "enabled": True,
                       "trigger": {"type": "cron", "expr": "0 * * * *"},
                       "task": {"type": "task", "text": "run"}}])
    monkeypatch.setattr(queue_schedules, "in_worker_process", lambda: True)

    # No snapshot to read: unknown, not "nothing is running".
    unknown = schedule_lifecycle.mutate_scheduled_task("disable", "cron-1", reason="pause",
                                                    actor="agent", drive_root=tmp_path)
    assert unknown["ok"] is True and unknown["running_or_queued"] is None

    snapshot = tmp_path / "state" / "queue_snapshot.json"
    write_queue_document(snapshot, {
        "ts": ouro_utils.utc_now_iso(), "pending": [], "running": [
            {"id": "task-1", "task": {"id": "task-1", "metadata": {"schedule_id": "cron-1"}}}],
    })
    seen = schedule_lifecycle.mutate_scheduled_task("restore", "cron-1", reason="back",
                                                 actor="agent", drive_root=tmp_path)
    assert seen["running_or_queued"] is True

    write_queue_document(snapshot, {
        "ts": ouro_utils.utc_now_iso(), "pending": [
            {"id": "task-2", "task": {"id": "task-2", "metadata": {"schedule_id": "other"}}}],
        "running": [],
    })
    clear = schedule_lifecycle.mutate_scheduled_task("disable", "cron-1", reason="pause again",
                                                  actor="agent", drive_root=tmp_path)
    assert clear["running_or_queued"] is False

    # In the supervisor process the live queue is the authority, as before.
    monkeypatch.setattr(queue_schedules, "in_worker_process", lambda: False)
    _Queue.PENDING = [{"id": "task-3", "metadata": {"schedule_id": "cron-1"}}]
    live = schedule_lifecycle.mutate_scheduled_task("restore", "cron-1", reason="back again",
                                                 actor="agent", drive_root=tmp_path)
    assert live["running_or_queued"] is True


@pytest.mark.parametrize("snapshot", [
    {},
    {"ts": "2000-01-01T00:00:00+00:00", "pending": [], "running": []},
])
def test_worker_does_not_treat_malformed_or_stale_snapshot_as_proof_of_no_run(
        tmp_path, monkeypatch, snapshot):
    """Only a fresh, structurally complete snapshot can answer ``False``."""
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [{"id": "cron-1", "name": "cron", "enabled": True,
                       "trigger": {"type": "cron", "expr": "0 * * * *"},
                       "task": {"type": "task", "text": "run"}}])
    monkeypatch.setattr(queue_schedules, "in_worker_process", lambda: True)
    (tmp_path / "state" / "queue_snapshot.json").write_text(
        json.dumps(snapshot), encoding="utf-8")
    outcome = schedule_lifecycle.mutate_scheduled_task(
        "disable", "cron-1", reason="pause", actor="agent", drive_root=tmp_path)
    assert outcome["ok"] is True
    assert outcome["running_or_queued"] is None


def test_the_tick_waits_out_an_unknown_in_flight_run_instead_of_re_dispatching(tmp_path, monkeypatch):
    """Unknown is not permission to fire a schedule whose last run may be alive."""
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [{"id": "cron-1", "name": "cron", "enabled": True,
                       "trigger": {"type": "cron", "expr": "* * * * *"},
                       "next_run_at": "2020-01-01T00:00:00+00:00",
                       "task": {"type": "task", "text": "run"}}])
    monkeypatch.setattr(queue_schedules, "_schedule_running_or_queued", lambda *_a, **_k: None)
    enqueued: list = []
    _Queue.enqueue_task = staticmethod(lambda task: enqueued.append(task) or task)
    _Queue.load_state = staticmethod(lambda: {})
    _Queue.persist_queue_snapshot = staticmethod(lambda reason="": True)
    try:
        queue_schedules.check_scheduled_tasks()
    finally:
        for name in ("enqueue_task", "load_state", "persist_queue_snapshot"):
            delattr(_Queue, name)
    assert enqueued == []
    assert _rows(tmp_path)[0]["next_run_at"] == "2020-01-01T00:00:00+00:00"


@pytest.mark.parametrize(("action", "schedule_id", "reason", "status"), [
    ("explode", "cron-1", "why", "invalid_action"),
    ("disable", "", "why", "missing_schedule_id"),
    ("disable", "cron-1", "   ", "reason_required"),
])
def test_a_malformed_or_impossible_action_is_typed_and_writes_nothing(
        tmp_path, monkeypatch, action, schedule_id, reason, status):
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [{"id": "cron-1", "enabled": True, "trigger": {"type": "cron", "expr": "0 * * * *"}}])
    outcome = schedule_lifecycle.mutate_scheduled_task(action, schedule_id, reason=reason,
                                                    actor="agent", drive_root=tmp_path)
    assert outcome["ok"] is False and outcome["status"] == status
    assert outcome["audit"] == "not_written" and _events(tmp_path) == []
    assert _rows(tmp_path)[0]["enabled"] is True


# --- the owner's buttons and the agent's tool are the same seam --------------------


@pytest.mark.parametrize("line,notice,expected", [
    ("Проверка завершена.", False, "Проверка завершена."),
    ("Проверка завершена.\n42 строки в /tmp/result.csv. Следующий шаг за владельцем.", False, "Проверка завершена."),
    ("Host cause. Keep its detail.", True, "Host cause. Keep its detail."),
    ("", False, ""),
])
def test_schedule_ui_projects_the_opening_without_shortening_the_next_runs_cache(tmp_path, monkeypatch, line, notice, expected):
    _bind(monkeypatch, tmp_path)
    row = _skill_row()
    row.update(last_task_id="previous", last_outcome={"task_id": "previous", "state": "completed",
                                                   "notice": notice, "line": line, "report_only": False})
    _write(tmp_path, [row])
    response = _gateway(tmp_path).get("/api/schedules")
    assert response.status_code == 200
    assert response.json()["tasks"][0]["last_outcome"]["line"] == expected
    assert response.json()["tasks"][0]["outcome"]["line"] == expected
    assert _rows(tmp_path)[0]["last_outcome"]["line"] == line


def test_the_gateway_action_and_the_agent_tool_mean_the_same_thing(tmp_path, monkeypatch):
    _bind(monkeypatch, tmp_path)
    _ready(monkeypatch)
    monkeypatch.setattr("ouroboros.config.get_skills_repo_path", lambda: "")
    monkeypatch.setattr("ouroboros.skill_loader.discover_skills", lambda *_a, **_k: [_skill()])
    client = _gateway(tmp_path)

    _write(tmp_path, [_skill_row()])
    by_owner = client.post("/api/schedules/skill-demo-daily/action",
                           json={"action": "disable", "reason": "owner paused it"}).json()
    owner_row = dict(_rows(tmp_path)[0])
    _write(tmp_path, [_skill_row()])
    by_agent = schedule_lifecycle.mutate_scheduled_task(
        "disable", "skill-demo-daily", reason="agent paused it", actor="agent", drive_root=tmp_path)
    agent_row = dict(_rows(tmp_path)[0])

    assert by_owner["status"] == by_agent["status"] == "updated"
    assert by_owner["ok"] is by_agent["ok"] is True
    assert "writer_kind" not in owner_row and "writer_origin" not in owner_row
    ignore = {"updated_at"}
    assert {k: v for k, v in owner_row.items() if k not in ignore} == \
           {k: v for k, v in agent_row.items() if k not in ignore}
    # Both wrote the same audit shape; only the actor and the reason differ.
    owner_event, agent_event = _events(tmp_path)[1], _events(tmp_path)[3]
    assert owner_event["actor"] == "owner:gateway" and agent_event["actor"] == "agent"
    assert owner_event.keys() == agent_event.keys()


@pytest.mark.parametrize("door", ["action", "upsert"])
@pytest.mark.parametrize("torn", [False, True])
def test_the_gateway_reports_unconfirmed_intent_without_saving_the_table(tmp_path, monkeypatch, door, torn):
    import errno
    from types import SimpleNamespace

    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [_skill_row()])
    client = _gateway(tmp_path)
    path = tmp_path / "state/scheduled_tasks.json"
    audit_path = tmp_path / "logs/events.jsonl"
    before = path.read_bytes(), path.stat().st_mtime_ns
    opener, writer = ouro_utils._open_jsonl_append, ouro_utils._write_fd_fully
    attempted = []

    def failing_handle(target):
        if target != audit_path:
            return opener(target)
        handle = target.open("ab", buffering=0)

        def close():
            handle.close()
            if not torn:
                raise OSError(errno.EIO, "journal close failed")

        return SimpleNamespace(fileno=handle.fileno, close=close)

    def failing_write(fd, data, target):
        if target == audit_path:
            attempted.append(json.loads(data))
            if torn:
                writer(fd, data[:5], target)
                raise OSError(errno.EIO, "journal write failed partway")
        return writer(fd, data, target)

    with monkeypatch.context() as patch:
        patch.setattr(ouro_utils, "_open_jsonl_append", failing_handle)
        patch.setattr(ouro_utils, "_write_fd_fully", failing_write)
        if door == "action":
            response = client.post("/api/schedules/skill-demo-daily/action", json={"action": "disable", "reason": "pause"})
            assert response.status_code == 200 and response.json()["changed"] is False
            assert response.json()["ok"] is False and response.json()["status"] == "audit_unavailable"
        else:
            response = client.post("/api/schedules", json={"id": "another", "name": "Another",
                                   "trigger": {"type": "cron", "expr": "0 * * * *"}, "enabled": True})
            assert response.status_code == 409 and response.json()["error"]

    [intent] = attempted
    receipt = response.json()
    assert receipt["audit"] == "unconfirmed"
    assert receipt["operation_id"] == intent["operation_id"] and intent["phase"] == "intent"
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    if torn:
        assert audit_path.read_bytes() == b"    \n", "the half that landed is a blank line"
    else:
        assert _events(tmp_path) == [intent]

    new = client.post("/api/schedules/skill-demo-daily/action", json={"action": "disable", "reason": "pause later"}).json()
    assert new["ok"] and new["operation_id"] != receipt["operation_id"]
    prefix, *rows = audit_path.read_bytes().splitlines()
    if not torn:
        assert json.loads(prefix) == intent
    assert [(row["phase"], row["operation_id"]) for row in map(json.loads, rows)] == [
        ("intent", new["operation_id"]), ("outcome", new["operation_id"])]


def test_consumed_schedule_keeps_no_change_proof_when_its_audit_outcome_is_unconfirmed(tmp_path, monkeypatch):
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [_once_row()])
    path = tmp_path / "state/scheduled_tasks.json"
    before = path.read_bytes(), path.stat().st_mtime_ns
    append = ouro_utils.append_jsonl

    def lose_outcome_receipt(target, row, **kwargs):
        written = append(target, row, **kwargs)
        return written and row.get("phase") != "outcome"

    monkeypatch.setattr(ouro_utils, "append_jsonl", lose_outcome_receipt)
    response = _gateway(tmp_path).post("/api/schedules/once-1/action", json={"action": "restore", "reason": "try restore"})
    receipt = response.json()
    assert (receipt["ok"], receipt["changed"], receipt["status"], receipt["audit"]) == (
        False, False, "consumed_not_rearmed", "incomplete")
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert [event["operation_id"] for event in _events(tmp_path)] == [receipt["operation_id"]] * 2


@pytest.mark.parametrize('door', ['action', 'upsert'])
def test_refused_schedule_change_keeps_separately_saved_skill_adoption(tmp_path, monkeypatch, door):
    _bind(monkeypatch, tmp_path)
    legacy = _skill_row(manual_override='disabled', skill_content_hash='old')
    _write(tmp_path, [legacy])
    append = ouro_utils.append_jsonl

    def keep_intent_but_lose_its_receipt(path, event, **kwargs):
        persisted = append(path, event, **kwargs)
        return persisted and (event.get('phase'), event.get('action')) != (
            'intent', 'restore' if door == 'action' else 'edit')

    with _gateway(tmp_path) as client:
        with monkeypatch.context() as patch:
            patch.setattr(ouro_utils, 'append_jsonl', keep_intent_but_lose_its_receipt)
            if door == 'action':
                reply = client.post(f"/api/schedules/{legacy['id']}/action", json={'action': 'restore', 'reason': 'Return'})
                assert reply.status_code == 200
                assert reply.json()['changed'] is True and reply.json()['status'] == 'audit_unavailable'
                assert 'conversion was saved' in reply.json()['detail']
            else:
                reply = client.post('/api/schedules', json={
                    'id': legacy['id'], 'name': 'New name', 'trigger': legacy['trigger'], 'enabled': True,
                })
                assert reply.status_code == 409 and 'requested schedule change was not saved' in reply.json()['error']
                assert 'conversion was saved' in reply.json()['error']
        assert reply.json()['audit'] == 'unconfirmed'
        [adopt_intent, adopt_outcome, refused_intent] = _events(tmp_path)
        assert adopt_intent['operation_id'] == adopt_outcome['operation_id'] != refused_intent['operation_id']
        assert adopt_outcome['result'] == 'adopted' and reply.json()['operation_id'] == refused_intent['operation_id']
        assert reply.json()['adoption_operation_id'] == adopt_intent['operation_id']
        assert reply.json()['adoption_audit'] == 'recorded' and reply.json()['adopted'] is True
        [saved] = _rows(tmp_path)
        assert saved['name'] == legacy['name'] and saved['enabled'] is False
        assert 'manual_override' not in saved and 'skill_content_hash' not in saved


def test_the_gateway_action_requires_a_named_action_and_a_reason(tmp_path, monkeypatch):
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [_skill_row()])
    client = _gateway(tmp_path)
    assert client.post("/api/schedules/skill-demo-daily/action", json={"reason": "x"}).status_code == 400
    assert client.post("/api/schedules/skill-demo-daily/action",
                       json={"action": "explode", "reason": "x"}).status_code == 400
    assert client.post("/api/schedules/skill-demo-daily/action",
                       json={"action": "disable"}).status_code == 400
    assert _rows(tmp_path)[0]["enabled"] is True
    # A reason is a fact about this decision, not a command: it cannot select one.
    from ouroboros.gateway import schedules as gateway_schedules

    source = pathlib.Path(gateway_schedules.__file__).read_text(encoding="utf-8")
    assert "activity_toggle" not in source and "activity_restore" not in source


def test_the_delete_endpoint_reports_the_withdrawal_it_applied(tmp_path, monkeypatch):
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [_skill_row()])
    body = _gateway(tmp_path).delete("/api/schedules/skill-demo-daily").json()
    assert body["ok"] is True and body["status"] == "withdrawn"
    assert _rows(tmp_path)[0]["delete_requested_at"]


def test_the_gateway_list_carries_the_lifecycle_words_the_ui_renders(tmp_path, monkeypatch):
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [_skill_row("c", enabled=False, delete_requested_at="2026-10-21T00:00:00+00:00"), _once_row()])
    rows = _gateway(tmp_path).get("/api/schedules").json()["tasks"]
    assert {r["status"] for r in rows} == {"delete_pending", "consumed"}
    assert all(r["retained"] for r in rows)


def test_an_unreadable_table_refuses_the_gateway_too(tmp_path, monkeypatch):
    _bind(monkeypatch, tmp_path)
    (tmp_path / "state" / "scheduled_tasks.json").write_text("{ broken", encoding="utf-8")
    client = _gateway(tmp_path)
    upsert = client.post("/api/schedules", json={
        "id": "new", "trigger": {"type": "cron", "expr": "0 * * * *"},
        "task": {"type": "task", "text": "x"}})
    assert upsert.status_code == 409 and "readable" in upsert.json()["error"]
    action = client.post("/api/schedules/new/action", json={"action": "disable", "reason": "x"})
    assert action.json()["status"] == "store_unreadable"
    # "No schedules" would be a claim; an unreadable table reads as UNKNOWN, which
    # is what the Activity section's own failed-read state is there to say.
    listed = client.get("/api/schedules")
    assert listed.status_code == 503 and "readable" in listed.json()["error"]
    assert (tmp_path / "state" / "scheduled_tasks.json").read_text(encoding="utf-8") == "{ broken"


def test_the_legacy_delete_contract_name_survives_beside_the_action_one():
    """Additive only: a published contract name is not removed by a richer reply."""
    from ouroboros.gateway import contracts
    from ouroboros.gateway.schedule_contracts import ScheduleDeleteResponse

    assert contracts.ScheduleDeleteResponse is ScheduleDeleteResponse
    assert set(ScheduleDeleteResponse.__annotations__) == {"ok"}
    for name in ("ScheduleDeleteResponse", "ScheduleActionResponse", "ScheduleUpsertConflict",
                 "ScheduleUpsertResponse", "ScheduledTasksResponse"):
        assert name in contracts.__all__, name


def test_the_action_outcome_contract_names_the_fields_the_runtime_emits(tmp_path, monkeypatch):
    """Item 17: the runtime outcome carries exactly the contract's declared fields."""
    from ouroboros.gateway.contracts import ScheduleActionResponse

    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [{"id": "cron-1", "enabled": True, "name": "cron",
                       "trigger": {"type": "cron", "expr": "0 * * * *"},
                       "task": {"type": "task", "text": "run"}}])
    outcome = _gateway(tmp_path).post("/api/schedules/cron-1/action",
                                      json={"action": "disable", "reason": "why"}).json()
    declared = set(ScheduleActionResponse.__annotations__)
    assert set(outcome) <= declared, sorted(set(outcome) - declared)
    assert {"ok", "changed", "status", "schedule_id", "audit"} <= set(outcome)


def test_a_missed_schedule_lock_is_a_typed_refusal_not_a_bare_timeout(tmp_path, monkeypatch):
    """The lock bound is a refusal like an unreadable table: nothing changed, the
    state is unknown. The lifecycle action answers it as a typed outcome; the
    upsert raises the typed class, which the owner surfaces already catch."""
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [{"id": "cron-1", "name": "cron", "enabled": True,
                       "trigger": {"type": "cron", "expr": "0 * * * *"},
                       "task": {"type": "task", "text": "run"}}])
    monkeypatch.setattr(queue_schedules, "acquire_exclusive_file_lock", lambda *_a, **_k: None)
    outcome = schedule_lifecycle.mutate_scheduled_task("disable", "cron-1", reason="pause",
                                                    actor="agent", drive_root=tmp_path)
    assert outcome["ok"] is False and outcome["changed"] is False
    assert outcome["status"] == "lock_timeout" and outcome["audit"] == "not_written"
    assert _rows(tmp_path)[0]["enabled"] is True and _events(tmp_path) == []
    with pytest.raises(queue_schedules.ScheduleStoreUnreadable) as refusal:
        schedule_lifecycle.upsert_scheduled_task({"id": "new", "trigger": {"type": "cron", "expr": "0 * * * *"}},
                                                 drive_root=tmp_path)
    assert isinstance(refusal.value, TimeoutError)
    # The gateway turns it into the same 409 an unreadable table gets, not a 500.
    client = _gateway(tmp_path)
    response = client.post("/api/schedules", json={"id": "new", "name": "n", "trigger": {"type": "cron", "expr": "0 * * * *"},
                                                   "task": {"type": "task", "text": "x"}})
    assert response.status_code == 409 and "schedule lock" in response.json()["error"]
