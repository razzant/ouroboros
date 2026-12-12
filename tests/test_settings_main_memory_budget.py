"""``GET /api/settings?main_memory_budget=1``: the Models meter reads one revision and writes nothing."""
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.gateway import settings as settings_mod

METER = "/api/settings?main_memory_budget=1"
MEASURED = {"status": "measured", "used_tokens": 10, "available_tokens": 20, "excess_tokens": 0, "too_small": False,
            "low_headroom": False, "write_limited": False, "scope": "main_nano"}


@pytest.fixture
def meter(monkeypatch, tmp_path):
    state = {"raw": {"OUROBOROS_MODEL": "a"}, "unreadable": False, "after": None}
    calls = []

    def read(*, snapshot_out=None, **_):
        shown = state["after"] or {"raw": state["raw"], "unreadable": state["unreadable"]}
        if snapshot_out is not None:
            snapshot_out.update(shown)
        return state["raw"], state["raw"]
    monkeypatch.setattr(settings_mod, "settings_read_view", read)
    monkeypatch.setattr(settings_mod, "apply_runtime_provider_defaults", lambda settings: (settings, None, None))

    def measure(settings, drive_root, **_):
        calls.append((dict(settings), Path(drive_root)))
        state["after"] = state.pop("move", None)  # what the read after the capture sees
        return state.pop("fact", dict(MEASURED))
    monkeypatch.setattr("ouroboros.memory_budget.measure_main_memory_budget", measure)
    app = Starlette(routes=[Route("/api/settings", settings_mod.api_settings_get, methods=["GET"])])
    app.state.drive_root = tmp_path
    return SimpleNamespace(client=TestClient(app), calls=calls, state=state, root=tmp_path)


def test_a_figure_comes_with_the_tokens_of_the_settings_it_measured_and_is_never_stored(meter):
    answer = meter.client.get(METER)
    assert answer.status_code == 200 and answer.headers["cache-control"] == "no-store"
    fact = answer.json()
    assert fact["status"] == "measured" and fact["used_tokens"] == 10 and fact["write_limited"] is False
    assert fact["settings_tokens"]["OUROBOROS_MODEL"], "the page compares these with the tokens of its own settings read"
    assert meter.calls == [({"OUROBOROS_MODEL": "a"}, meter.root)]


def test_settings_saved_by_another_device_during_the_capture_leave_no_figure(meter):
    meter.state["move"] = {"raw": {"OUROBOROS_MODEL": "b"}, "unreadable": False}
    fact = meter.client.get(METER).json()
    assert fact["status"] == "unavailable" and fact["reason"] == "settings_changed"
    assert "used_tokens" not in fact, "a count of the settings before a save is not shown under the saved ones"


def test_unreadable_settings_never_reach_the_capture(meter):
    meter.state["unreadable"] = True
    answer = meter.client.get(METER)
    assert answer.json() == {"status": "unavailable", "reason": "settings_unavailable"}
    assert answer.headers["cache-control"] == "no-store" and meter.calls == []


def test_the_meter_query_and_its_envelope_are_in_the_published_settings_contract():
    from ouroboros.gateway.client_contracts import MainMemoryBudgetResponse
    from ouroboros.gateway.endpoint_index import HTTP_SHAPES
    from ouroboros.gateway.schema import json_schema_for

    shape = HTTP_SHAPES["GET /api/settings"]
    assert "main_memory_budget" in shape.query.split() and "200:SettingsReadResponse|MainMemoryBudgetResponse" in shape.responses
    properties = json_schema_for(MainMemoryBudgetResponse)["properties"]
    assert {"status", "reason", "settings_tokens", "used_tokens", "available_tokens"} <= properties.keys()
    assert properties["reference"] == {"type": "string"}
    assert properties["pending"]["properties"]["used_tokens"] == {"type": "integer"}
