"""Isolated schedule tables, clocks, and edit/admission fixtures."""

import datetime
import json
import pathlib
import threading
from types import SimpleNamespace

import pytest


class _Queue:
    DRIVE_ROOT = pathlib.Path(".")
    SCHEDULED_TASKS_FILE = pathlib.Path("state") / "scheduled_tasks.json"
    _queue_lock = threading.RLock()
    PENDING: list = []
    RUNNING: dict = {}


def _bind(monkeypatch, root):
    from supervisor import queue_schedules

    _Queue.DRIVE_ROOT = root
    _Queue.PENDING, _Queue.RUNNING = [], {}
    monkeypatch.setattr(queue_schedules, "_queue", lambda: _Queue)
    (root / "state").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)


def _write(root, tasks):
    (root / "state" / "scheduled_tasks.json").write_text(
        json.dumps({"schema_version": 1, "tasks": tasks}), encoding="utf-8"
    )


def _rows(root):
    from supervisor import queue_schedules

    return queue_schedules.list_scheduled_tasks(root)["tasks"]


def _events(root):
    path = root / "logs" / "events.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _skill_row(schedule_id="skill-demo-daily", **extra):
    return {"id": schedule_id, "name": "demo/daily", "enabled": True, "source": "skill_manifest",
            "skill": "demo", "trigger": {"type": "cron", "expr": "0 * * * *"}, "timezone": "UTC",
            "task": {"type": "task", "text": "run"}, "next_run_at": "2026-09-22T00:00:00+00:00",
            **extra}


def _once_row(**extra):
    return {"id": "once-1", "name": "once", "enabled": False,
            "completed_at": "2026-09-21T00:00:00+00:00",
            "trigger": {"type": "once", "run_at": "2026-09-20T00:00:00+00:00"},
            "task": {"type": "task", "text": "run"}, **extra}


@pytest.fixture
def q(tmp_path, monkeypatch):
    from supervisor import queue, state, workers

    root = tmp_path / "data"  # project folders live beside, never inside, the data root
    root.mkdir()
    state.init(root)
    state.save_state({"owner_chat_id": 1})
    queue.init(root)
    pending: list = []
    queue.init_queue_refs(pending, {}, {"value": 0})
    monkeypatch.setattr(workers, "REPO_DIR", tmp_path / "repo")
    (tmp_path / "repo").mkdir()
    monkeypatch.setattr("ouroboros.config.get_bg_wakeup_min_sec", lambda: 0)  # waits end at once here
    return SimpleNamespace(queue=queue, pending=pending, root=root)


def _project(q, pid="proj", folder=None):
    from ouroboros.projects_registry import create_project

    return create_project(q.root, pid, name="Room", working_dir=str(folder or ""))


def _clock(monkeypatch):
    from ouroboros import retention
    from supervisor import queue_schedules, schedule_occurrence, schedule_time

    class Clock(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.instant.astimezone(tz) if tz else cls.instant.replace(tzinfo=None)

    Clock.instant = Clock(2026, 9, 27, 12, tzinfo=datetime.timezone.utc)
    clock_module = SimpleNamespace(datetime=Clock, timezone=datetime.timezone, timedelta=datetime.timedelta)
    for module in (queue_schedules, schedule_occurrence, schedule_time):
        monkeypatch.setattr(module, "datetime", clock_module)
    # One-shot GC must see the same clock, or it prunes rows just marked complete.
    real_cutoff = retention.age_cutoff
    monkeypatch.setattr(retention, "age_cutoff", lambda days, now=None: real_cutoff(
        days, Clock.instant.timestamp() if now is None else now))
    return Clock


def _owner_root(tmp_path, metadata=None):
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data", task_id="root-1",
                      task_metadata={"root_task_id": "root-1", "delegation_role": "root", **(metadata or {})},
                      task_contract={"objective": "x", "delegation_role": "root"})
    (tmp_path / "repo").mkdir(exist_ok=True)
    (tmp_path / "data").mkdir(exist_ok=True)
    return ctx


def _gateway(tmp_path):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.schedules import (
        api_schedules_action, api_schedules_delete, api_schedules_list, api_schedules_upsert,
    )

    app = Starlette(routes=[
        Route("/api/schedules", endpoint=api_schedules_list, methods=["GET"]),
        Route("/api/schedules", endpoint=api_schedules_upsert, methods=["POST"]),
        Route("/api/schedules/{schedule_id}/action", endpoint=api_schedules_action, methods=["POST"]),
        Route("/api/schedules/{schedule_id}", endpoint=api_schedules_delete, methods=["DELETE"]),
    ])
    app.state.drive_root = tmp_path
    return TestClient(app)
