"""Project rooms, charges and stage probes for work after a root's answer."""
import json
from types import SimpleNamespace

import pytest

from ouroboros import agent_task_pipeline as pipeline


@pytest.fixture
def room(tmp_path, monkeypatch):
    from ouroboros import projects_registry as projects
    from supervisor import terminal_delivery
    from supervisor.event_observation import ObservedEventQueue

    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    projects.create_project(root, "plot")
    garden = projects.create_project(root, "garden")
    sent, bus = [], ObservedEventQueue()

    def send(root, event, **kwargs):
        sent.append(event)
        terminal_delivery.register_delivery(root, event["delivery_id"], emitted=event)
        return True

    monkeypatch.setattr("supervisor.workers.get_event_q", lambda *, create=True: bus)
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery", send)
    return SimpleNamespace(root=root, sent=sent, chat=garden["chat_id"], bus=bus)


def _end(drive, tid, **fields):
    task = {"id": tid, "type": "task", "chat_id": 1, "title": "Harvest", **fields}
    return pipeline._store_task_result(SimpleNamespace(drive_root=drive, repo_dir=drive), task,
        "Harvested.", {"rounds": 1}, {"tool_calls": [], "reasoning_notes": []})


def _close(root, tid, **extra):
    from ouroboros.task_results import load_task_result, write_task_result

    row = load_task_result(root, tid, strict=True)
    return write_task_result(root, tid, row["status"], root_phase_checkpoint={
        **row["root_phase_checkpoint"], "post_task_synthesis": "completed"}, **extra)


def _move(root, tid, *, from_main=False, chat_id=None):
    from ouroboros import projects_registry as projects
    from ouroboros.project_dialogue import build_owner_message_ref

    origin = {"absent": "system"}
    if from_main:
        origin = {"text": "Harvest", "ref": build_owner_message_ref(
            chat_id=1, client_message_id="opening", ts="2026-01-01T00:00:00Z", text="Harvest")}
    projects.bind_task_to_project(root, tid, "garden", chat_id, origin=origin)


def _rows(pid="garden"):
    from ouroboros.tools import project_journal as journal

    path = journal.project_journal_path(pid)
    return [json.loads(line) for line in path.read_bytes().splitlines()] if path.exists() else []


def _charge(root, tid, *, synthesis=False):
    from ouroboros import usage_accounting as money

    held = money.reserve_attempt(money.AttemptRequest(
        model="test", provider="test", task_id=tid, root_task_id=tid, drive_root=root,
        category="post_task" if synthesis else "project_naming",
        source="post_task_synthesis" if synthesis else "project_naming",
        reservation_usd=0.25, global_limit_usd=10, allow_live_fetch=False))
    money.mark_dispatched(held)
    money.settle_attempt(held, {}, cost_usd=0.25, cost_final=True)


def _stubbed_stages(monkeypatch, calls, *, on_first=None):
    """Record the free facts row and the two paid stages in order; ``on_first`` runs
    INSIDE stage 1 (the Stop lands after the synthesis has begun, past the entry snapshot)."""
    import ouroboros.llm as llm_mod
    import ouroboros.post_task_evolution as pte

    monkeypatch.setattr(llm_mod, "LLMClient", lambda *a, **k: object())

    def _stage(name, ret=None):
        def _f(*a, **k):
            calls.append(name)
            if name == "memory_fallback_draft" and on_first is not None:
                on_first()
            return ret
        return _f

    monkeypatch.setattr(pipeline, "_run_memory_fallback_draft", _stage("memory_fallback_draft"))
    monkeypatch.setattr(pipeline, "_record_task_facts", _stage("facts"))
    monkeypatch.setattr(pte, "maybe_promote", _stage("promotion"))
