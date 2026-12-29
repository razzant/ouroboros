"""Shared Plan handler fixture with real storage and scripted council replies."""
from __future__ import annotations

import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import plan_record
from ouroboros.tools import plan_ask
from ouroboros.tools.registry import ToolContext

CLEAN = json.dumps({"prose": "Looks sound to me.", "objections": [], "withdrawn": []})


def _slots(*specs):
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewSlot
    from ouroboros.tools.plan_review_runtime import PLAN_REVIEW_MAX_TOKENS

    out = []
    for spec in specs:
        sid, model = spec[0], spec[1]
        session = len(spec) > 2 and spec[2] == "session"
        out.append(ReviewSlot(
            slot_id=sid, model=model, effort="high", role_hint="plan reviewer", subagent_id=sid,
            route=ReviewRouteKind.AGENT_SESSION if session else ReviewRouteKind.API_CHAT,
            session_target="cursor=grok" if session else "", max_tokens=PLAN_REVIEW_MAX_TOKENS, default_temperature=0.2,
            native_retrieval_override=None if session else False))
    return out


class _Substrate:
    """Fake ``run_review_request``: per-slot answers (text, dict row overrides, or callable(request))."""

    def __init__(self, answers):
        self.answers = answers
        self.calls: list = []

    def __call__(self, request, *, slots, drive_root, llm, usage_ctx=None, bind_pending_invocation=None, reserved_operations=None):
        self.usage_ctx = usage_ctx
        self.calls.append({"request": request, "slots": list(slots), "checkpoint": bind_pending_invocation})
        actors = []
        for slot in slots:
            answer = self.answers.get(slot.slot_id, CLEAN)
            answer = answer(request) if callable(answer) else answer
            row = {"slot_id": slot.slot_id, "model": slot.model, "status": "ok", "raw_text": "", "error": "",
                   "usage": {"prompt_tokens": 10, "completion_tokens": 5, "resolved_model": slot.model,
                             "physical_attempt_state": "settled", "cost": 0.01},
                   "prompt_ref": {}, "response_ref": {}, "operation_id": f"op-{slot.slot_id}-{len(self.calls)}",
                   "operation_state": "settled"}
            if isinstance(answer, dict):
                row.update(answer)
            else:
                row["raw_text"] = answer or ""
                if not answer:
                    row.update(status="error", error="transport died")
            actors.append(row)
        return SimpleNamespace(actors=actors)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    # LF on every host, as a checkout keeps them (.gitattributes): attachments carry a file's own bytes, and a Windows
    # text-mode write would make them CRLF.
    system = tmp_path / "repo"
    (system / "docs").mkdir(parents=True)
    (system / "BIBLE.md").write_text("# BIBLE.md\n\n## Principle 0: Agency\n\nbe.\n", encoding="utf-8", newline="\n")
    (system / "docs" / "ARCHITECTURE.md").write_text("# Ouroboros vX — Architecture\n\n## 1. Runtime\n\nthe loop.\n",
                                                     encoding="utf-8", newline="\n")
    (system / "docs" / "CHECKLISTS.md").write_text(
        "## Plan Review Checklist\n\nFIXTURE CHECKLIST ROW: the bar.\n\n## Coupling questions\n\nx\n", encoding="utf-8",
        newline="\n")
    (system / "ouroboros").mkdir()
    (system / "ouroboros" / "loop.py").write_text("x = 1\n", encoding="utf-8", newline="\n")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / "notes.md").write_text("deck notes\n", encoding="utf-8", newline="\n")
    drive = tmp_path / "data"
    (drive / "logs").mkdir(parents=True)
    events: queue.Queue = queue.Queue()
    progress: list = []

    def make_ctx(*, active_workspace=True, task_id="task-1", force_plan=False):
        ctx = ToolContext(
            repo_dir=system, system_repo_dir=system, drive_root=drive, task_id=task_id,
            workspace_root=workspace if active_workspace else None, workspace_mode="external" if active_workspace else "",
            task_metadata={"root_task_id": task_id, **({"force_plan": True} if force_plan else {})},
            task_contract={"objective": "Deliver the thing"}, event_queue=events)
        ctx.emit_progress_fn = lambda text, **_kw: progress.append(text)
        return ctx

    state = {"slots": _slots(("s1", "m/a"), ("s2", "m/b"), ("s3", "m/c"))}
    monkeypatch.setattr(plan_ask, "plan_review_slots", lambda default_effort="": list(state["slots"]))
    monkeypatch.setattr("ouroboros.tools.plan_dialogue.session_input_limits", lambda _slots: {})
    monkeypatch.setattr("ouroboros.tools.review_checklist.REPO_ROOT", system)

    def install(answers):
        import ouroboros.review_substrate as rs

        sub = _Substrate(answers)
        monkeypatch.setattr(rs, "run_review_request", sub)
        return sub

    return SimpleNamespace(system=system, workspace=workspace, drive=drive, events=events, progress=progress,
                           make_ctx=make_ctx, state=state, install=install, monkeypatch=monkeypatch)


def _record(h, task_id="task-1"):
    return plan_record.load_plan_record(h.drive, task_id)
