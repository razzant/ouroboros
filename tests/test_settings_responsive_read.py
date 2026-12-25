"""``GET /api/settings``: a slow document read holds its own worker, never the event loop.

The read the browser waits on can sit behind a settings file writer on the same lock;
before the worker move it ran on the event loop, and every other request waited until
Settings had answered. Each shape of the GET is proven the same way on one loop: the
document read is held open in its worker, an unrelated request is answered while it is
still held, and the shape's own answer arrives whole once the read is released. On the
old code the held read blocks the loop itself, the entered-signal or the parallel
request times out, and the test fails instead of hanging (the read's wait is bounded).
"""
from __future__ import annotations

import asyncio
import json
import threading

import httpx
import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from tests._settings_http import isolated_settings as isolated_settings

from ouroboros.gateway import settings as settings_mod

READS = ("", "?websearch_preview=1", "?response_limit_preview=1")
HOLD_SECONDS = 5.0  # the held read gives up after this, so a failure cannot hang the run


async def _elsewhere(request):
    """The request that must not wait for Settings: nothing it needs is held."""
    return JSONResponse({"elsewhere": True})


@pytest.fixture
def held_read(isolated_settings, monkeypatch):
    """Hold every ``settings_read_view`` call until released; the rest of the GET stays real.

    The hold reports itself to the running loop through ``call_soon_threadsafe`` (an
    ``asyncio.Event`` cannot be set from the worker) and waits on a ``threading.Event``
    with a bound: on the old code the read runs on the loop itself, so nothing could
    ever release it — the bound, not a hang, ends that run.
    """
    state = {"loop": None, "entered": None, "release": threading.Event(),
             "timed_out": False, "threads": []}
    real = settings_mod.settings_read_view

    def read(*args, **kwargs):
        state["threads"].append(threading.get_ident())
        if state["loop"] is not None:
            state["loop"].call_soon_threadsafe(state["entered"].set)
        if not state["release"].wait(HOLD_SECONDS):
            state["timed_out"] = True  # the loop itself was held: nothing could ever release it
        return real(*args, **kwargs)

    monkeypatch.setattr(settings_mod, "settings_read_view", read)
    monkeypatch.setattr(settings_mod, "apply_runtime_provider_defaults", lambda s: (s, False, []))
    monkeypatch.setattr("ouroboros.search_routes.resolve_web_search_route",
                        lambda **_: {"preview": "websearch"})
    monkeypatch.setattr("ouroboros.response_limits.response_limit_preview",
                        lambda *_, **__: {"preview": "response_limit"})
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(isolated_settings.parent))
    isolated_settings.write_text(json.dumps({"OUROBOROS_MODEL": "openai/gpt-5.6-sol"}),
                                 encoding="utf-8")
    app = Starlette(routes=[Route("/api/settings", settings_mod.api_settings_get, methods=["GET"]),
                            Route("/elsewhere", _elsewhere, methods=["GET"])])
    app.state.drive_root = isolated_settings.parent
    app.state.repo_dir = isolated_settings.parent
    app.state.port_file = isolated_settings.parent / "port"  # absent: this app has no real port file
    state["app"] = app
    return state


@pytest.mark.parametrize("query", READS, ids=("plain", "websearch-preview", "response-limit-preview"))
def test_every_get_shape_answers_an_unrelated_request_while_its_read_is_held(held_read, query):
    """One loop, one scenario per request shape: the parallel request is served, then the held shape answers."""

    async def scenario():
        held_read["loop"] = asyncio.get_running_loop()
        held_read["entered"] = asyncio.Event()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=held_read["app"]),
                                     base_url="http://test") as client:
            pending = asyncio.ensure_future(client.get(f"/api/settings{query}"))
            await asyncio.wait_for(held_read["entered"].wait(), HOLD_SECONDS)
            elsewhere = await asyncio.wait_for(client.get("/elsewhere"), HOLD_SECONDS)
            held = not pending.done()
            held_read["release"].set()
            return elsewhere, held, await asyncio.wait_for(pending, HOLD_SECONDS)

    elsewhere, held, answer = asyncio.run(scenario())
    assert elsewhere.status_code == 200 and elsewhere.json() == {"elsewhere": True}
    assert held, "the document read was still held when the other request was answered"
    assert not held_read["timed_out"], "the read outlived its bound: the loop itself was held"
    assert answer.status_code == 200, answer.text
    payload = answer.json()
    if query == "?websearch_preview=1":
        assert payload == {"preview": "websearch"}, "the websearch preview's own payload"
    elif query == "?response_limit_preview=1":
        assert payload == {"preview": "response_limit"}, "the response-limit preview's own payload"
    else:
        assert "_meta" in payload, "the settings document the page reads"
    assert held_read["threads"], "the document read ran"
    assert all(thread != threading.get_ident() for thread in held_read["threads"]), \
        "the read ran off the loop's thread"


def test_full_get_distinguishes_an_unreadable_document_from_absence_and_unstable_coverage(
    held_read, isolated_settings, monkeypatch,
):
    held_read["release"].set()

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=held_read["app"]),
                                     base_url="http://test") as client:
            async def get(query=""):
                answer = await client.get(f"/api/settings{query}")
                assert answer.status_code == 200, answer.text
                return answer.json()

            broken = b'{"OUROBOROS_MODEL_SAFETY":'
            isolated_settings.write_bytes(broken)
            assert (await get())["_meta"]["unreadable"] is True
            assert await get("?websearch_preview=1") == {"preview": "websearch"}
            assert await get("?response_limit_preview=1") == {"preview": "response_limit"}
            assert isolated_settings.read_bytes() == broken

            isolated_settings.unlink()
            assert "unreadable" not in (await get())["_meta"]

            isolated_settings.write_text('{"OUROBOROS_MODEL_SAFETY": "openai/test-checker"}', encoding="utf-8")
            changes = iter(("off", "light", "full"))
            monkeypatch.setattr("ouroboros.safety_config.supervisor_process_inputs",
                                lambda: {"OUROBOROS_SAFETY_MODE": next(changes)})
            payload = await get()
            assert payload["OUROBOROS_MODEL_SAFETY"] == "openai/test-checker"
            assert "OUROBOROS_SAFETY_MODE" not in payload["_meta"]["tokens"]
            assert "unreadable" not in payload["_meta"]

    asyncio.run(scenario())
