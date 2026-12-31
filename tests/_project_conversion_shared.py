"""Shared synthetic fixtures for the project-conversion tests: the conversion request, the owner's opening, the one
Light pair a naming call is sent with, and stub naming clients. Fictional settings only; nothing leaves the process."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace


def admit_main(host, producer="promotion", tid="main"):
    if producer == "promotion":
        from supervisor.events_project_routing import _handle_promote_chat_to_task
        result = _handle_promote_chat_to_task({"task_id": tid, "routing_token": tid + "-token",
            "objective": "Ordinary Main work", "chat_id": 1}, host.ctx)
        assert result["status"] == "scheduled"
    else:
        from starlette.requests import Request
        from supervisor import workers

        from ouroboros.gateway.tasks import _create_task_from_body
        request = Request({"type": "http", "app": SimpleNamespace(state=SimpleNamespace(
            drive_root=host.root, repo_dir=workers.REPO_DIR))})
        response = _create_task_from_body(request, {"task_id": tid, "description": "Ordinary Main work"})
        assert response.status_code == 200, response.body
    return next(row for row in host.pending if row["id"] == tid)


def _request(tmp_path, body):
    async def _json():
        return body

    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)), json=_json)


def _convert(tmp_path, **body):
    reply = asyncio.run(_post(tmp_path, body))
    return reply.status_code, json.loads(reply.body)


async def _post(tmp_path, body):
    from ouroboros.gateway.projects import api_project_from_task

    return await api_project_from_task(_request(tmp_path, body))


def _origin(text, client_id="owner-start"):
    from ouroboros.project_dialogue import build_owner_message_ref

    return build_owner_message_ref(chat_id=1, client_message_id=client_id, ts="2026-06-18T00:00:00Z", text=text)


_ROUTE_KEYS = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS", "USE_LOCAL_MAIN", "USE_LOCAL_LIGHT",
               "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENAI_COMPATIBLE_API_KEY",
               "OPENAI_COMPATIBLE_BASE_URL", "OUROBOROS_MODEL_ACCOUNTS", "OUROBOROS_CONNECTIONS")
_COMPATIBLE = {"OPENAI_COMPATIBLE_BASE_URL": "https://compatible.invalid/v1", "OPENAI_COMPATIBLE_API_KEY": "fixture"}
# Fictional settings; ``(settings, (model, lane))``: the one Light pair the naming call is sent with. The fallback is a
# credentialed slot a separate credential check would have swapped the model for.
_LIGHT_PAIRS = {
    "a named Light": ({"OUROBOROS_MODEL": "openai::fictional-main", "OPENAI_API_KEY": "fixture",
                       "OUROBOROS_MODEL_LIGHT": "openai-compatible::fictional-light", **_COMPATIBLE},
                      ("openai-compatible::fictional-light", False)),
    "an empty Light under a configured compatible server without OpenRouter": (
        {"OUROBOROS_MODEL": "openai-compatible::fictional-main", **_COMPATIBLE,
         "OUROBOROS_MODEL_FALLBACKS": "anthropic::fictional-fallback", "ANTHROPIC_API_KEY": "fixture"},
        ("openai-compatible::fictional-main", False)),
    "an empty Light inheriting a named connection's route": (
        {"OUROBOROS_MODEL": "openai@work::fictional-main",
         "OUROBOROS_MODEL_FALLBACKS": "anthropic::fictional-fallback", "ANTHROPIC_API_KEY": "fixture",
         "OUROBOROS_CONNECTIONS": json.dumps([{"kind": "openai", "name": "work", "api_key": "fixture", "enabled": True}])},
        ("openai@work::fictional-main", False)),
    "an empty Light under a local Main": (
        {"OUROBOROS_MODEL": "fictional-local-main", "USE_LOCAL_MAIN": "true",
         "OUROBOROS_MODEL_FALLBACKS": "anthropic::fictional-fallback", "ANTHROPIC_API_KEY": "fixture"},
        ("fictional-local-main", True)),
}


def _light_settings(monkeypatch, settings):
    for key in _ROUTE_KEYS:
        monkeypatch.delenv(key, raising=False)
    for key, value in settings.items():
        monkeypatch.setenv(key, value)


class _TitleClient:
    """The model client the naming call is handed: it records each request and answers with a title."""

    def __init__(self, title="Harbor map"):
        self.calls, self.title = [], title

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        return {"role": "assistant", "content": self.title}, {"response_finish_reason": "stop"}


def _light_client(monkeypatch, first):
    """The naming call is handed ``first`` as its model client; set ``.client`` to hand it another for a later press."""
    from ouroboros import project_naming

    holder, real = SimpleNamespace(client=first), project_naming.llm_project_name
    monkeypatch.setattr(project_naming, "llm_project_name", lambda *a, **k: real(*a, **{**k, "llm_client": holder.client}))
    return holder


class _RefusingClient:
    """A model client whose call ends as ``error`` says, after ``delay`` seconds, or answers ``content``."""

    def __init__(self, error=None, content="", delay=0.0):
        self.error, self.content, self.delay, self.calls = error, content, delay, []

    def chat(self, **kwargs):
        import time

        self.calls.append(kwargs)
        time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return {"role": "assistant", "content": self.content}, {"response_finish_reason": "stop"}
