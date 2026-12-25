"""One real pool worker process for the place-conversation work consumer; never an installation.

Started by ``tests/test_place_conversation_work.py`` with ``multiprocessing``'s ``spawn`` context, as the
supervisor spawns its workers: the production ``supervisor.worker_process.worker_main`` reads its input queue,
runs the promoted root in its own process and writes its frames to its event queue. Only the model transport is
scripted (``tests.test_presence_continuation_bootstrap``) and extension reload is skipped. Each scripted call
writes what it saw to ``<facts_dir>/call-<n>.json``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path


def run(in_q, out_q, repo: str, data: str, facts_dir: str) -> None:
    import pytest

    from ouroboros import agent as agent_module, extension_loader, model_sleep
    from supervisor import worker_process
    from tests.test_presence_continuation_bootstrap import install_bootstrap_harness

    patch = pytest.MonkeyPatch()
    h = install_bootstrap_harness(patch, Path(data), repo=Path(repo), review_mode="off")
    patch.setattr(agent_module, "make_agent", h.factory)  # the production constructor, observed
    patch.setattr(extension_loader, "reload_all", lambda *_a, **_kw: None)
    patch.setattr(worker_process, "_adopt_published_extensions", lambda *_a: None)
    facts, calls = Path(facts_dir), []
    wake_reason = model_sleep.wake_reason
    reported = False

    def observe_empty_mailbox(ctx, chosen, **kwargs):
        nonlocal reported
        if reported or kwargs or chosen != {"any_mail": True}:
            return wake_reason(ctx, chosen, **kwargs)
        waits = [key for key in getattr(ctx, "_in_slot_waits", {}) if key.startswith("mail:")]
        if len(waits) != 1:
            return wake_reason(ctx, chosen, **kwargs)
        read = {}
        result = wake_reason(ctx, chosen, mailbox_read=read)
        if result == "" and read.get("complete") is True:
            reported = True
            out_q.put({"type": "fixture_empty_mailbox", "task_id": str(ctx.task_id), "task_attempt": ctx.task_attempt,
                       "operation_id": f"{model_sleep.IN_SLOT_WAIT_KIND}:{waits[0]}"})
        return result

    patch.setattr(model_sleep, "wake_reason", observe_empty_mailbox)

    def tool(name, arguments):
        return {"content": None, "tool_calls": [{"id": f"{name}-{len(calls)}", "type": "function",
                                                  "function": {"name": name, "arguments": json.dumps(arguments)}}]}

    def model(messages):
        calls.append(1)
        ctx = h.agents[-1].tools._ctx
        row = {"pid": os.getpid(), "task": str(ctx.task_id), "attempt": ctx.task_attempt,
               "in_worker": os.environ.get("OUROBOROS_IN_WORKER"), "messages": json.dumps(messages, ensure_ascii=False)}
        tmp = facts / f"call-{len(calls)}.json.tmp"
        tmp.write_text(json.dumps(row), encoding="utf-8")
        tmp.replace(facts / f"call-{len(calls)}.json")
        if len(calls) == 1:
            # An ordinary wait in its slot, named: a worker has a continuation owner, and an unnamed wait would
            # take the default sleep instead, whose wake needs a supervisor this test does not run (#4878).
            return tool("await_messages", {"timeout_sec": 90, "mode": "in_slot"})
        return tool("finish_task", {"action": "finish", "answer": "Noted: the backup job too."})

    h.script = model
    worker_process.worker_main(0, in_q, out_q, repo, data)


def run_carrier(in_q, out_q, repo: str, data: str, facts_dir: str, key: str) -> None:
    """The production worker carrying a real Presence turn: its first call asks a private question and waits."""
    import pytest

    from ouroboros import agent as agent_module, extension_loader
    from ouroboros.conversation_lease import live_author
    from supervisor import worker_process
    from tests.test_presence_continuation_bootstrap import install_bootstrap_harness

    patch = pytest.MonkeyPatch()
    h = install_bootstrap_harness(patch, Path(data), repo=Path(repo), review_mode="off")
    patch.setattr(agent_module, "make_agent", h.factory)
    patch.setattr(extension_loader, "reload_all", lambda *_a, **_kw: None)
    patch.setattr(worker_process, "_adopt_published_extensions", lambda *_a: None)
    patch.setattr("supervisor.workers.get_event_q", lambda *, create=True: type("Sink", (), {"put": lambda self, _event: None})())
    facts, calls = Path(facts_dir), []

    def tool(name, arguments):
        return {"content": None, "tool_calls": [{"id": f"{name}-{len(calls)}", "type": "function",
                                                  "function": {"name": name, "arguments": json.dumps(arguments)}}]}

    def model(messages):
        calls.append(1)
        row = {"pid": os.getpid(), "holder": live_author(key, drive_root=Path(data)),
               "messages": json.dumps(messages, ensure_ascii=False)}
        tmp = facts / f"carrier-{len(calls)}.json.tmp"
        tmp.write_text(json.dumps(row), encoding="utf-8")
        tmp.replace(facts / f"carrier-{len(calls)}.json")
        if len(calls) == 1:
            return tool("escalate", {"question": "May I start?", "options": [{"label": "Yes"}], "wait_for_answer": True,
                                     "max_wait_minutes": 2, "request_id": "q1"})
        return tool("finish_task", {"action": "finish", "answer": "Noted."})

    h.script = model
    worker_process.worker_main(7, in_q, out_q, repo, data)
