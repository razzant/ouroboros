"""The model-route previews are a Python contract with real producers.

The browser has no JSDoc twin of ``ouroboros/gateway/model_route_contracts.py``.
These tests check that the real producers emit exactly the declared fields.
"""
from __future__ import annotations

import json
import typing
from dataclasses import asdict
from types import SimpleNamespace

from ouroboros.gateway import model_route_contracts as contracts
from tests._settings_http import isolated_settings as isolated_settings, settings_app


def _py_fields(cls) -> set[str]:
    return set(typing.get_type_hints(cls, include_extras=True))


def _required(cls) -> set[str]:
    # Postponed annotations hide NotRequired from ``__required_keys__``; the resolved hints keep it.
    hints = typing.get_type_hints(cls, include_extras=True)
    return {name for name, hint in hints.items() if typing.get_origin(hint) is not contracts.NotRequired}


def test_the_real_producers_emit_exactly_the_declared_fields(tmp_path, monkeypatch):
    from ouroboros.response_limits import ResponseLimit, record_response_ack, response_limit_preview
    from ouroboros.search_routes import resolve_web_search_route

    route = resolve_web_search_route(settings={"OUROBOROS_WEBSEARCH_BACKEND": "auto", "OPENROUTER_API_KEY": "synthetic",
                                               "OUROBOROS_WEBSEARCH_MODEL": "vendor/future"})
    assert _required(contracts.WebSearchRoute) <= set(route) <= _py_fields(contracts.WebSearchRoute)
    assert route["legs"] and all(set(leg) == _required(contracts.WebSearchLeg) for leg in route["legs"])
    assert route["unavailable"] and all(set(leg) == _required(contracts.WebSearchLeg) | {"unavailable_reason"}
                                        for leg in route["unavailable"])
    refused = resolve_web_search_route(settings={"OUROBOROS_WEBSEARCH_BACKEND": "openai",
                                                 "OUROBOROS_WEBSEARCH_MODEL": "anthropic::future"})
    assert "error" in refused and set(refused) <= _py_fields(contracts.WebSearchRoute)
    named = resolve_web_search_route(settings={"OUROBOROS_WEBSEARCH_BACKEND": "deepseek", "OUROBOROS_WEBSEARCH_MODEL": "deepseek@work::",
                                               "OUROBOROS_CONNECTIONS": [{"kind": "deepseek", "name": "work", "api_key": "k"}]})
    assert set(named["legs"][0]) == _py_fields(contracts.WebSearchLeg) - {"unavailable_reason"}  # every optional fact

    assert set(asdict(ResponseLimit())) == _py_fields(contracts.ResponseLimit)
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://compatible.invalid/v1")
    preview = response_limit_preview(tmp_path, {"provider": "openai-compatible", "model": "openai-compatible::m",
                                                "base_url": "https://compatible.invalid/v1", "use_local": False})
    assert set(preview) == _py_fields(contracts.ResponseLimitPreview)
    assert set(preview["route"]) == _py_fields(contracts.ResponseLimitRoute)
    assert set(preview["response_limit"]) == _py_fields(contracts.ResponseLimit)
    assert set(preview["response_ceiling"]) == _py_fields(contracts.ResponseCeiling)
    ack = record_response_ack(tmp_path, provider="openai-compatible", model="openai-compatible::m",
                              base_url="https://compatible.invalid/v1", max_output_tokens=4096)
    assert set(ack) == _py_fields(contracts.ResponseLimit)
    json.dumps(preview)  # the wire shape is JSON as declared


def test_skill_search_preview_and_model_projection_follow_the_typed_contract(isolated_settings, monkeypatch):
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import extension_liveness, search_routes, search_sources
    from ouroboros.gateway.settings import api_settings_get

    backend, source_id = search_sources.SOURCE_KEY, "plugin:Finder"
    model_key, model = "OUROBOROS_WEBSEARCH_MODEL", "openai::gpt-5.5"
    host = "https://finder.example:8443"
    provider = {
        "entry": {"title": "Finder", "endpoint": {"url": host + "/private/search"}, "required_settings": []},
        "manifest": SimpleNamespace(env_from_settings=[], permissions=[]),
        "publication": {"content_hash": "a" * 64, "installation": "here", "generation": "fixture-generation"},
        "state": {"desired_live": True, "live_loaded": True, "grant_status": {}},
    }
    monkeypatch.setattr(extension_liveness, "live_providers", lambda _kind, _root, *, skill_name=None:
                        {"Finder": provider} if skill_name in (None, "Finder") else {})
    isolated_settings.write_text(json.dumps({backend: "ddgs", model_key: model}), encoding="utf-8")
    app = settings_app(monkeypatch, isolated_settings)
    app.state.bind_host = "127.0.0.1"
    app.routes.append(Route("/api/settings", api_settings_get, methods=["GET"]))

    route_fields = typing.get_type_hints(contracts.WebSearchRoute, include_extras=True)
    assert route_fields["extension_source"] == contracts.NotRequired[contracts.WebSearchSource]
    statuses = typing.get_args(typing.get_type_hints(contracts.WebSearchSource)["status"])
    leg_reason = typing.get_type_hints(contracts.WebSearchLeg, include_extras=True)["unavailable_reason"]
    leg_reasons = typing.get_args(typing.get_args(leg_reason)[0])

    with TestClient(app) as client:
        def projections(status, reason):
            response = client.get("/api/settings", params={"websearch_preview": "1", "backend": f" {source_id} "})
            assert response.status_code == 200, response.text
            preview = response.json()
            model_view = search_routes.resolve_web_search_route(backend=source_id, model=model)
            for route, owner in ((preview, True), (model_view, False)):
                assert set(route) == _required(contracts.WebSearchRoute) | {"extension_source", "unapplied_model"}
                assert set(route) <= _py_fields(contracts.WebSearchRoute)
                assert route["source"] == source_id and route["unapplied_model"] == route["model"] == model
                extension = route["extension_source"]
                token_field = {"confirmation_token"} if owner and status == "needs_confirmation" else set()
                assert set(extension) == _required(contracts.WebSearchSource) | token_field
                assert set(extension) <= _py_fields(contracts.WebSearchSource)
                assert extension["id"] == source_id and extension["title"] == "Finder"
                assert extension["status"] == status and status in statuses
                assert extension["reason"] == reason
                recipient = host + (" (path hidden)" if owner else "") if status != "unavailable" else ""
                assert extension["recipient"] == recipient and "/private/search" not in json.dumps(route)
                if status == "ready":
                    assert not route["unavailable"] and len(route["legs"]) == 1
                    leg = route["legs"][0]
                    assert set(leg) == _required(contracts.WebSearchLeg)
                else:
                    assert not route["legs"] and len(route["unavailable"]) == 1
                    leg = route["unavailable"][0]
                    assert set(leg) == _required(contracts.WebSearchLeg) | {"unavailable_reason"}
                    assert leg["unavailable_reason"] == status and status in leg_reasons
                assert leg["source"] == source_id and leg["model"] == ""
            return preview["extension_source"].get("confirmation_token")

        token = projections("needs_confirmation", "")
        assert isinstance(token, str) and token
        body = {backend: f"\t{source_id} ", "websearch_confirmation_token": token}
        response = client.post("/api/settings", json=body)
        assert response.status_code == 200, response.text
        saved = json.loads(isolated_settings.read_text(encoding="utf-8"))
        assert saved[backend] == source_id and saved[model_key] == model
        assert saved[search_sources.APPROVAL_KEY] == {source_id: token}

        projections("ready", "")
        provider["entry"]["endpoint"]["url"] = host + "/another/search"
        renewal = projections("needs_confirmation", "It was updated or its address changed after it was confirmed.")
        assert isinstance(renewal, str) and renewal and renewal != token

        provider["state"].update(desired_live=False, reason="disabled")
        projections("unavailable", "It is off. Turn it on in Skills.")
        builtin = " DDGS "
        response = client.post("/api/settings", json={backend: builtin})
        assert response.status_code == 200, response.text
        assert json.loads(isolated_settings.read_text(encoding="utf-8"))[backend] == builtin
