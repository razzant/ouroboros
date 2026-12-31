"""Attempt 1 of a correspondent's turn that an update's kill cuts, for ``test_presence_return_after_stop``.

Run as a process of its own (``cut``): the real Host runner, loop and working checkpoint up to the tool call named by
``ending``, then this process dies as the kill leaves it. The author's loop is the harness of
``tests/test_presence_continuation.py`` with the saved step read as ``agent.py`` reads it; scripted are the model's
words and a connector's three tools.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import queue as stdqueue
import sys
from types import SimpleNamespace

ENDINGS = ("reaction", "half_the_work", "sent_letter", "ready_answer", "before_any_call")
ASKED, AGAIN = "Could you look at the report?", "Any news?"
SENT, READY = "Looking, back in a moment.", "The report is fine."
FINAL = "The report is fine. Sorry for the pause: an update stopped me."


def admission():
    from ouroboros.presence_authority import PresenceCapabilityCeiling, PresenceToolGrant, presence_ceiling_payload
    from tests.test_presence_runner import _admission

    base = _admission()
    grants = tuple(sorted((*base.capability_ceiling.tool_grants, *map(PresenceToolGrant, ("room_send", "room_react", "room_work"))),
                          key=lambda grant: grant.name))
    ceiling = PresenceCapabilityCeiling(**{**base.capability_ceiling.__dict__, "tool_grants": grants, "digest": "0" * 64})
    ceiling = PresenceCapabilityCeiling(**{**ceiling.__dict__, "digest": presence_ceiling_payload(ceiling)["digest"]})
    return dataclasses.replace(base, capability_ceiling=ceiling)


def event(number=42, text=ASKED):
    from tests.test_presence_continuation import event as make

    return make(number, text, version=0)


def call(name, identifier, **arguments):
    return {"id": identifier, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def receipt(root, task_id, delivery_id, *, text="", reaction=None):
    from ouroboros.presence_delivery import PresenceDeliveryRecorder

    return PresenceDeliveryRecorder(root).record("telegram-bot", {
        "schema_version": 1, "delivery_id": delivery_id, "part_id": "0", "state": "delivered", "provider": "telegram",
        "account_id": "bot-1", "conversation_id": "room-1", "thread_id": "topic-1", "text": text, "format": "markdown",
        "message": {"provider_message_id": "43", **({"reaction": reaction} if reaction else {})},
        "origin": {"kind": "tool", "task_id": task_id}})


def author(root, repo, model, seen, tools, *, before_call=None):
    """The turn's author: the real loop over ``tools`` (name -> handler(task)), ``model(messages)`` its scripted words."""
    from ouroboros import agent_task_pipeline as pipeline, loop
    from ouroboros.model_wait import task_model_wait_scope
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolEntry
    from tests.presence_legacy_helpers import legacy_registry

    class Author:
        def handle_task(self, task):
            registry = legacy_registry(repo_dir=repo, drive_root=root)
            ctx = registry._ctx
            ctx.is_direct_chat, ctx.task_metadata, ctx.task_contract = True, dict(task["metadata"]), dict(task["task_contract"])
            ctx.task_attempt, ctx.current_chat_id = int(task.get("_attempt") or 1), task["chat_id"]
            ctx.working_recovery = (task.get("_working_recovery") or {}) if "_working_recovery" in task else None
            write_task_result(root, task["id"], "running", task_attempt=ctx.task_attempt, root_task_id=task["id"],
                              metadata=task["metadata"], chat_id=task["chat_id"], source="presence", _is_direct_chat=True)
            for name, handler in tools.items():
                registry.register(ToolEntry(name=name, handler=handler(task), safety_policy="skip", schema={
                    "name": name, "description": name, "parameters": {"type": "object", "properties": {"text": {"type": "string"}}}}))
            registry.override_handler("chat_history", lambda *_a, **_k: "history: nothing earlier")
            task["_skip_post_task_synthesis"] = True
            if before_call is not None:
                before_call()
            seen.append(ctx)
            with task_model_wait_scope(task=task, drive_root=root, event_queue=None, worker_slot_held=False) as waiter:
                ctx.model_wait_context, waiter.tool_context = waiter, ctx
                text, usage, trace = loop.run_llm_loop(
                    [{"role": "system", "content": "Presence turn."}, {"role": "user", "content": task["text"]}],
                    registry, SimpleNamespace(default_model=lambda: "fixture/main"), root / "logs",
                    lambda *_a, **_k: None, stdqueue.Queue(), task_id=task["id"], drive_root=root)
            out = []
            pipeline.emit_task_results(SimpleNamespace(drive_root=root, repo_dir=repo), None, None, out, task, text, usage,
                                       trace, 0.0, root / "logs", ctx=ctx)
            return out

    def scripted(_llm, messages, *_a, **_k):
        from tests.presence_legacy_helpers import focus_response

        response = model(messages)
        if seen and seen[-1].task_metadata.get("wake_cause") == "focus":
            response = focus_response(response)
        return response, 0.0

    return Author, scripted


def install(root, monkeypatch):
    """An isolated server's queue and pool tables over ``root``, as the worker-recovery tests install them."""
    from ouroboros import loop
    from supervisor import message_bus
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._worker_recovery_helpers import _pool_events
    from tests.test_presence_project_activity import _Bridge

    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    queue, _state, workers = _install_queue(root, monkeypatch)
    monkeypatch.setattr(message_bus, "_BRIDGE", _Bridge())
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_a: False)
    _pool_events(workers, monkeypatch)
    return queue, workers


def cut(root, repo, ending):
    """Attempt 1; the process dies inside the call the ending names, never by itself."""
    import pytest

    from ouroboros import loop
    from ouroboros.presence_runner import capture_presence_event, run_presence_turn

    def die():
        sys.stdout.flush()
        os._exit(9)

    def room_send(task):
        def handler(_ctx, text=""):
            from ouroboros.tool_custody import external_handoff

            external_handoff("extension_process")  # as a connector's own process registers its call: no one confirms it now
            receipt(root, task["id"], "send:one", text=text)  # the letter left and the provider confirmed it
            die()
        return handler

    def room_react(task):
        def handler(_ctx, text=""):
            receipt(root, task["id"], "react:one", reaction={
                "schema_version": 1, "operation": "set", "effect": "applied", "old": [],
                "new": [{"type": "emoji", "value": "👀"}], "target": {"message_id": "42"}})
            return "reacted"
        return handler

    monkeypatch = pytest.MonkeyPatch()
    install(root, monkeypatch)
    first = {"content": None, "tool_calls": [call("room_react" if ending == "reaction" else "chat_history", "call-1")]}
    second = {"content": None, "tool_calls": [call("room_send", "call-2", text=SENT) if ending == "sent_letter" else
                                              call("room_work", "call-2")]}
    script = [first, second]
    if ending == "ready_answer":  # chosen, and cut before its terminal stood: nobody may send it unread
        from ouroboros import agent_task_pipeline

        script = [{"content": None, "tool_calls": [call("presence_finish", "call-1", outcome="message", message=READY)]}]
        monkeypatch.setattr(agent_task_pipeline, "emit_task_results", lambda *_a, **_k: die())
    Author, scripted = author(root, repo, lambda _messages: script.pop(0), [], {
        "room_send": room_send, "room_react": room_react, "room_work": lambda _task: lambda _ctx, text="": die()},
        before_call=die if ending == "before_any_call" else None)
    monkeypatch.setattr(loop, "call_llm_with_retry", scripted)
    capture_presence_event(admission(), event(), drive_root=root)
    run_presence_turn(admission=admission(), event=event(), repo_dir=repo, drive_root=root, agent_factory=lambda **_k: Author())
    raise SystemExit("attempt 1 ended by itself")


if __name__ == "__main__":
    cut(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3])
