"""Shared fixtures of the owner-words flows: a root holding my human's words, one real schedule of an API helper,
the child's run that schedule starts, one mailbox drain, and the count of whole bodies a model input shows."""
from __future__ import annotations

import json
import pathlib
import queue

import pytest

from ouroboros.contracts.task_contract import build_task_contract
from ouroboros.loop_messages import _initialize_owner_directives, _record_owner_directive
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.task_results import load_task_result
from ouroboros.tools import control
from ouroboros.tools.control_scheduling import _schedule_task
from ouroboros.tools.registry import ToolContext
from supervisor.task_dispatch import build_scheduled_task_payload

ASKED = "Build the quarterly report\nwith the regional split"
LATER = "Add the charts too"
LATEST = "Use last week's numbers"
ORIGIN_REF = {"chat_id": 1, "ts": "2026-10-04T05:00:00+00:00", "client_message_id": "msg-1"}


def _settings(*rows):
    return {
        "OUROBOROS_SUBAGENTS": json.dumps({"enabled": True, "items": list(rows)}),
    }


def _api_row(row_id="api-builder", model="openai/gpt-5.6-sol", effort="high"):
    return {
        "subagent_id": row_id,
        "name": "API builder",
        "recommended_use": "Exact recursive API actor.",
        "route": {"kind": "api_model", "target_id": model},
        "effort": effort,
    }


@pytest.fixture(autouse=True)
def _one_api_actor(monkeypatch):
    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row()))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")


def _root(tmp_path, *, metadata=None, owner_said=True):
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, current_task_type="task")
    ctx.task_id, ctx.event_queue = "root", queue.Queue()
    ctx.task_metadata = {"root_task_id": "root", **(metadata if metadata is not None else
                                                      {"origin_message_ref": dict(ORIGIN_REF)})}
    ctx.task_contract = build_task_contract({"id": "root", "type": "task", "text": ASKED})
    if owner_said:
        _initialize_owner_directives(ctx, [{"role": "user", "content": ASKED}])
        _record_owner_directive(ctx, source="owner_mailbox", content=LATER, msg_id="mail-1", origin={"mail_kind": "owner_text"})
    return ctx


def _schedule(ctx, objective="Collect the Q3 figures", subagent_id="api-builder", **extra):
    """One real schedule: the tool's event, its requested record and the supervisor's payload."""
    result = _schedule_task(ctx, subagent_id=subagent_id, objective=objective,
                            expected_output="figures", memory_mode="empty", **extra)
    assert not result.startswith("⚠️"), result
    event = ctx.event_queue.get_nowait()
    stored = load_task_result(ctx.budget_drive_root or ctx.drive_root, event["task_id"])
    payload = build_scheduled_task_payload({**event, "tid": event["task_id"], "parent_id": ctx.task_id,
                                            "text": event["objective"], "desc": event["objective"]})
    return event, stored, payload


def _child(tmp_path, payload):
    """The child's run as its worker builds it: metadata from the payload, corpus from its first user turn."""
    ctx = ToolContext(repo_dir=tmp_path, drive_root=pathlib.Path(payload["drive_root"]),
                      budget_drive_root=str(tmp_path), current_task_type="task")
    ctx.task_id, ctx.task_depth, ctx.event_queue = payload["id"], payload["depth"], queue.Queue()
    ctx.task_metadata, ctx.task_contract = dict(payload["metadata"]), payload["task_contract"]
    _initialize_owner_directives(ctx, [{"role": "user", "content": payload["text"]}])
    return ctx


def _drain(ctx, messages=None):
    """One mailbox drain of ``ctx`` as its loop runs it; ``(messages, controls)``."""
    messages = [] if messages is None else messages
    seen = getattr(ctx, "_loop_mailbox_seen_ids", None)
    seen = seen if isinstance(seen, set) else set()
    return messages, _drain_incoming_messages(messages, queue.Queue(), ctx.drive_root, ctx.task_id, None, seen,
                                              owner_ctx=ctx)


def _copies(text, words=ASKED):
    """Whole bodies in a model input, the JSON contract's escaped objective included."""
    return text.count(words) + text.count(json.dumps(words)[1:-1])


# --- a configured agent-session row, the chosen supervisor's API row, and one root that schedules through them ---


def _session_row(row_id="session-builder", target="codex=gpt-5.6-sol", effort="high"):
    return {
        "subagent_id": row_id,
        "name": "Session builder",
        "recommended_use": "Subscription-backed implementation.",
        "route": {
            "kind": "agent_session",
            "target_id": target,
            "credential_profile_id": "profile-1",
        },
        "effort": effort,
    }


def cognition_row():
    row = _api_row("cognition", "claudexor::codex=gpt-5.6-sol", "high")
    row["route"]["credential_profile_id"] = "account-a"
    row["processing_preference"] = "economy"
    return row


def root_context(tmp_path, settings, monkeypatch):
    from tests._shared import saved_settings

    monkeypatch.setattr(control, "load_settings", lambda: settings)
    saved_settings(monkeypatch, tmp_path, **settings)  # route keys (a row's key) read the saved document
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root")
    ctx.active_model, ctx.active_effort, ctx.active_use_local = "openai::parent", "xhigh", False
    ctx.task_metadata = {"root_task_id": "root"}
    return ctx


def schedule(ctx, **extra):
    return _schedule_task(ctx, subagent_id="session-builder", objective="Inspect the assigned files",
                          expected_output="Findings", memory_mode="empty", **extra)


def _supervisor(drive):
    """A supervisor with a real scheduling event handler and an inert worker queue."""
    from types import SimpleNamespace
    from ouroboros.utils import append_jsonl

    sent, pending = [], []
    return SimpleNamespace(
        DRIVE_ROOT=drive, PENDING=pending, RUNNING={}, WORKERS={0: SimpleNamespace(busy_task_id=None)}, sent=sent,
        load_state=lambda: {"owner_chat_id": 7}, save_state=lambda _state: None,
        enqueue_task=lambda task: pending.append(task) or task,
        persist_queue_snapshot=lambda **_kw: None, sort_pending=lambda: None,
        append_jsonl=append_jsonl, bridge=SimpleNamespace(push_log=lambda _row: None),
        send_with_budget=lambda chat_id, text, **kw: sent.append((chat_id, text, kw)),
    )
