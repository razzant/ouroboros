"""Built-in web_search doubles: a Responses event stream, a tool context, the search environment and a fake OpenAI SDK.

Owned here so a module meets ``ouroboros.tools.search._web_search`` without importing another test module."""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest


def _make_event(etype: str, **kwargs):
    return types.SimpleNamespace(type=etype, **kwargs)


def _make_completed_event(input_tokens: int = 100, output_tokens: int = 50):
    usage = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    # SDK model_dump returns finite data. An unconstrained MagicMock instead
    # creates another model_dump mock recursively during citation extraction.
    resp_obj = types.SimpleNamespace(
        usage=types.SimpleNamespace(model_dump=lambda: dict(usage)),
        model_dump=lambda: {"usage": dict(usage), "output": []},
    )
    return _make_event("response.completed", response=resp_obj)


class _FakeStream:
    """Iterable that yields pre-built streaming events."""

    def __init__(self, events):
        self._events = events

    def __iter__(self):
        return iter(self._events)


@pytest.fixture
def ctx():
    c = MagicMock()
    c.pending_events = []
    c.emit_progress_fn = MagicMock()
    c.task_id = "task-web"
    c.task_metadata = {
        "root_task_id": "root-web",
        "parent_task_id": "parent-web",
        "delegation_role": "subagent",
    }
    return c


@pytest.fixture
def patch_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    # Deterministic cascade: disable the optional ddgs backend so tests do not
    # depend on whether `ddgs` happens to be installed (and do not make real
    # network calls). Tests that exercise ddgs inject their own fake module.
    monkeypatch.setitem(sys.modules, "ddgs", None)


@pytest.fixture
def mock_openai():
    """Inject a fake openai module so the lazy import inside _web_search works."""
    mock_client = MagicMock()
    mock_module = MagicMock()
    mock_module.OpenAI.return_value = mock_client
    with patch.dict(sys.modules, {"openai": mock_module}):
        yield mock_client
