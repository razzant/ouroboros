"""Unit tests for versioned project-entry observer URL classification in the built-in browser."""
from __future__ import annotations

import types

from ouroboros.tools import browser


def test_observer_url_marks_versioned_project_entry_and_root_on_main_ui(monkeypatch):
    monkeypatch.setattr(browser.browser_policy, "runtime_service_kind", lambda _url, _ctx: "main")
    ctx = types.SimpleNamespace()

    entry = "http://127.0.0.1:8765/static/project-entry-v1.html?ouro_project=alpha&ouro_room=12&ouro_scope=0123456789abcdef"
    assert browser._observer_url(entry, ctx) == f"{entry}&observer=1"

    new_entry = "http://127.0.0.1:8765/static/project-entry-v1.html?ouro_new_project=1"
    assert browser._observer_url(new_entry, ctx) == f"{new_entry}&observer=1"

    # Root UI paths remain marked and preserve fragments/existing params.
    assert browser._observer_url("http://127.0.0.1:8765/", ctx) == "http://127.0.0.1:8765/?observer=1"
    assert browser._observer_url("http://127.0.0.1:8765", ctx) == "http://127.0.0.1:8765?observer=1"
    assert browser._observer_url(f"{entry}#section", ctx) == f"{entry}&observer=1#section"

    # Already-marked entry stays byte-identical; observer=0 cannot bypass observer mode.
    already = f"{entry}&observer=1"
    assert browser._observer_url(already, ctx) == already
    bypass_attempt = f"{entry}&observer=0"
    assert browser._observer_url(bypass_attempt, ctx) == f"{bypass_attempt}&observer=1"

    # Non-entry static assets and API paths are untouched.
    assert browser._observer_url("http://127.0.0.1:8765/static/app.js", ctx) == "http://127.0.0.1:8765/static/app.js"
    assert browser._observer_url("http://127.0.0.1:8765/api/projects", ctx) == "http://127.0.0.1:8765/api/projects"


def test_observer_url_leaves_non_main_and_unknown_targets_unchanged(monkeypatch):
    ctx = types.SimpleNamespace()
    entry = "https://other.example/static/project-entry-v1.html?ouro_new_project=1"

    for identity in ("", "unknown", "other_service"):
        monkeypatch.setattr(browser.browser_policy, "runtime_service_kind", lambda _u, _c, ident=identity: ident)
        assert browser._observer_url(entry, ctx) == entry
        assert browser._observer_url("https://other.example/", ctx) == "https://other.example/"

    def _boom(_url, _ctx):
        raise RuntimeError("policy unavailable")

    monkeypatch.setattr(browser.browser_policy, "runtime_service_kind", _boom)
    assert browser._observer_url(entry, ctx) == entry


def test_production_static_handler_returns_404_for_missing_versioned_entry_on_old_ui(tmp_path):
    from starlette.applications import Starlette
    from starlette.responses import FileResponse
    from starlette.routing import Mount, Route
    from starlette.testclient import TestClient

    from ouroboros.server_web import NoCacheStaticFiles

    old_web = tmp_path / "old_web"
    old_web.mkdir()
    (old_web / "index.html").write_text("<!doctype html><main id='old-ui'>Older server</main>", encoding="utf-8")
    (old_web / "app.js").write_text("console.log('old ui');\n", encoding="utf-8")

    app = Starlette(
        routes=[
            Route("/", lambda _request: FileResponse(old_web / "index.html")),
            Mount("/static", app=NoCacheStaticFiles(directory=str(old_web))),
        ]
    )
    client = TestClient(app)
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    missing = client.get("/static/project-entry-v1.html?ouro_new_project=1")
    assert missing.status_code == 404
