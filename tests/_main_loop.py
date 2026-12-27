"""Main loop fixtures: the loop itself, for the authored-view and first-request consumers, and the context a forced last
answer is priced and sent from."""
from copy import deepcopy
from dataclasses import replace
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import loop, usage_accounting as ua
from ouroboros.tools.registry import ToolRegistry
from tests._context_fit_fixtures import _plan


def call(name, arguments, identifier):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": identifier, "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)}}]}


def _forced_ctx(client, root, model):
    return SimpleNamespace(
        tools=SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, context_fit_plan=None, model_turn_state=None)),
        llm=client, messages=[{"role": "user", "content": "finish the report"}], active_model=model,
        tool_schemas=None, active_effort="high", max_retries=1, drive_logs=root / "logs", task_id="processing",
        round_idx=3, event_queue=queue.Queue(), accumulated_usage={}, task_type="task", active_use_local=False,
        deadline_ts=None, model_role=""), loop


@pytest.fixture
def main_loop(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "max")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "12")
    monkeypatch.setenv("MCP_ENABLED", "false")
    monkeypatch.setattr(loop, "_maybe_inject_finalization_nudges", lambda *_args: False)
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry._ctx.repo_dir.mkdir()
    effort = "medium"  # The synthetic fit and first send price the same request shape.
    registry._ctx.context_fit_plan = replace(_plan(preferred="max", window=900_000), model="openai::test-model",
                                             start_reasoning_effort=effort)
    source = "Exact original evidence with its trailing conclusion.\n" * 160
    (registry._ctx.repo_dir / "evidence.txt").write_text(source, encoding="utf-8")
    f = SimpleNamespace(registry=registry, ctx=registry._ctx, source=source,
                        inputs=[], progress=[], incoming=queue.Queue(), events=queue.Queue())
    f.messages = f.ctx.context_fit_plan.messages_for("max")

    def run(responses, *, initial_effort=effort, first_projection=None, first_candidate=None, usages=()):
        replies, reported = iter(responses), iter(usages)  # ``usages``: each reply's own counts over the default ones

        class Provider:
            def default_model(self):
                return f.ctx.context_fit_plan.model

            def chat(self, **kwargs):
                from ouroboros.llm_attempt import _physical_candidate, _attempt_request
                from ouroboros.model_send_seal import persist_physical_candidate

                ua.adopt_physical_attempt_capture(None)
                if first_projection is not None and not f.inputs:
                    kwargs["messages"] = first_projection(kwargs["messages"])
                f.inputs.append(deepcopy(kwargs))
                reply = next(replies)
                if isinstance(reply, Exception):
                    raise reply
                message = reply(kwargs) if callable(reply) else deepcopy(reply)
                candidate = _physical_candidate({key: kwargs[key] for key in ("messages", "tools", "model")})
                target = {"provider": "openai", "usage_model": kwargs["model"]}
                if first_candidate is not None and len(f.inputs) == 1:
                    # the lane's own sealed shape of the accepted send, and the layout its sender stamped on the target
                    candidate, layout = first_candidate(candidate)
                    target.update({"wire_layout": layout} if layout else {})
                request = _attempt_request(target, candidate)
                attempt_id = f"authored-send-{len(f.inputs)}"
                # sealed as ``_candidate_before_dispatch`` does: with where the send put its system blocks
                persisted = persist_physical_candidate(f.ctx.drive_root, task_id="authored-main",
                    attempt_id=attempt_id, candidate=candidate, candidate_facts=dict(request.sealed_layout or {}))
                ua.adopt_physical_attempt_capture(ua.PhysicalAttemptCapture(
                    attempt_id, kwargs["model"], "openai", "settled", "canonical_json_v1",
                    candidate_manifest_ref=persisted["manifest_ref"], physical_context=request.physical_context,
                    candidate_raw_sha256=request.candidate_raw_sha256, candidate_raw_size_bytes=request.candidate_raw_size_bytes,
                    candidate_context_sha256=request.candidate_context_sha256,
                    candidate_context_size_bytes=request.candidate_context_size_bytes))
                return message, {"prompt_tokens": 100, "completion_tokens": 10,
                                 "cost": 0.0, "provider": "openai", **next(reported, {})}

        return loop.run_llm_loop(
            messages=f.messages, tools=f.registry, llm=Provider(),
            initial_effort=initial_effort,
            drive_logs=f.ctx.drive_root / "logs", drive_root=f.ctx.drive_root,
            emit_progress=lambda text, **kw: f.progress.append(text), incoming_messages=f.incoming,
            task_id="authored-main", event_queue=f.events)

    f.run = run
    return f
