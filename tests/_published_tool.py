"""The published-tool fixture: a live extension's published manifest and descriptor for a tool call whose
effect authority is its published generation.

Moved out of ``tests/test_tool_effects.py``, which imports it back, so other suites read it here, never
through a test module.
"""

from types import SimpleNamespace

import pytest

from ouroboros import extension_registry_state as registry
from ouroboros.extension_surface_names import extension_surface_name


@pytest.fixture
def published_tool(monkeypatch):
    name = extension_surface_name("connector", "operate")
    descriptor = {"skill": "connector", "extension_generation": "generation-one"}
    manifest = SimpleNamespace(raw_extra={"tools": []})
    bundle = registry._ExtensionRegistrations(generation_digest="generation-one", loaded_skill=SimpleNamespace(manifest=manifest))
    monkeypatch.setitem(registry._tools, name, descriptor)
    monkeypatch.setitem(registry._extensions, "connector", bundle)

    def publish(effect="read", **kwargs):
        manifest.raw_extra["tools"] = [{"name": "operate", "effect": effect, **kwargs}]
        return name, descriptor

    publish.bundle = bundle
    return publish
