from __future__ import annotations

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import get_version
from ouroboros.gateway.router import collect_routes
from ouroboros.gateway.state import api_health


def test_gateway_core_routes_and_health_shape(tmp_path):
    routes = collect_routes(data_dir=tmp_path)
    paths = {getattr(route, "path", "") for route in routes}
    assert "/api/health" in paths
    assert "/api/state" in paths
    assert "/api/settings" in paths
    assert "/api/ui/preferences" in paths
    assert "/ws" in paths
    assert "/api/extensions" in paths
    assert "/api/widgets" in paths
    app = Starlette(routes=routes)
    with TestClient(app) as client:
        response = client.get("/api/health")
        widgets = client.get("/api/widgets")
    assert widgets.status_code == 200
    assert set(widgets.json()) == {"ui_tabs"}
    assert isinstance(widgets.json()["ui_tabs"], list)
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["version"] == payload["runtime_version"]
    assert callable(api_health)


@pytest.mark.parametrize("launcher_stamp, app_version", [(None, ""), ("  ", ""), (f" {get_version()} ", get_version())],
                         ids=["absent", "blank", "equal-to-runtime"])
def test_health_app_version_is_the_launchers_stamp_or_empty(monkeypatch, launcher_stamp, app_version):
    """#1795: ``app_version`` is the ``OUROBOROS_APP_VERSION`` a launcher stamped, stripped, also when it equals the
    runtime version; absent or blank (a server no launcher started) it is ``""``, never the runtime version."""
    if launcher_stamp is None:
        monkeypatch.delenv("OUROBOROS_APP_VERSION", raising=False)
    else:
        monkeypatch.setenv("OUROBOROS_APP_VERSION", launcher_stamp)
    with TestClient(Starlette(routes=[Route("/api/health", api_health)])) as client:
        payload = client.get("/api/health").json()
    assert (payload["runtime_version"], payload["app_version"]) == (get_version(), app_version)
