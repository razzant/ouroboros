from __future__ import annotations
from tests._dialogue import advance_room_revision

import asyncio
import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette

from ouroboros.gateway.router import collect_routes


def test_ui_preferences_round_trip_and_normalization(tmp_path):
    from starlette.testclient import TestClient

    from ouroboros.projects_registry import create_project

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        initial = client.get("/api/ui/preferences")
        assert initial.status_code == 200
        assert initial.json() == {
            "voice": {"stt": "", "tts": "", "tts_voice": ""},
            "contributions": {"hidden": [], "order": []},
            "widget_order": [],
            "widget_start_mode": {},
            "widget_size": {},
            "nested_subagents_expanded": False,
            "sidebar_width": 0,
            "project_panel_width": 0,
            "project_seen_revision": {},
            "main_seen_revision": None,
            "read_ahead_revisions": {},
            "welcome": {"mode": "default", "text": ""},
            "model_recents": [],
            "model_pins": [],
        }

        create_project(tmp_path, "racer", name="Racer")
        create_project(tmp_path, "site", name="Site")
        advance_room_revision(tmp_path, project_id="racer")
        advance_room_revision(tmp_path, project_id="racer")
        advance_room_revision(tmp_path, project_id="site")

        # Paint ACKs merge monotonically. A future value is clamped to the current
        # visible revision; stale tabs cannot move a cursor backwards.
        a = client.post("/api/ui/preferences", json={"project_seen_revision": {"racer": 1}})
        assert a.status_code == 200
        assert a.json()["project_seen_revision"] == {"racer": 1}
        b = client.post("/api/ui/preferences", json={"project_seen_revision": {"site": 999}})
        assert b.json()["project_seen_revision"] == {"racer": 1, "site": 1}
        stale = client.post("/api/ui/preferences", json={"project_seen_revision": {"racer": 0}})
        assert stale.json()["project_seen_revision"]["racer"] == 1
        future = client.post("/api/ui/preferences", json={"project_seen_revision": {"racer": 999}})
        assert future.json()["project_seen_revision"]["racer"] == 2
        unknown = client.post("/api/ui/preferences", json={"project_seen_revision": {"missing": 8}})
        assert "missing" not in unknown.json()["project_seen_revision"]
        assert client.get("/api/ui/preferences").json()["project_seen_revision"]["racer"] == 2

        # ABI 7.0 (ABI-3): the one-minor deprecation window is CLOSED — the
        # retired keys answer the ordinary unknown-key 400 and never appear in
        # any response payload.
        legacy = client.post(
            "/api/ui/preferences",
            json={"project_hidden": {"racer": True}},
        )
        assert legacy.status_code == 400
        assert "project_hidden" in legacy.json()["error"]
        current = client.get("/api/ui/preferences").json()
        assert "project_hidden" not in current and "project_last_viewed" not in current
        # A STORED legacy file still loads: unknown stored keys are ignored on
        # read and dropped on the next write, never fatal.
        import json as _json
        prefs_path = tmp_path / "state" / "ui_preferences.json"
        stored_now = _json.loads(prefs_path.read_text(encoding="utf-8"))
        stored_now["project_last_viewed"] = {"racer": "2026-06-15T01:00:00Z"}
        prefs_path.write_text(_json.dumps(stored_now), encoding="utf-8")
        tolerated = client.get("/api/ui/preferences")
        assert tolerated.status_code == 200
        assert "project_last_viewed" not in tolerated.json()

        # Resizable side-section widths round-trip and clamp (v6.33.0).
        widths = client.post(
            "/api/ui/preferences",
            json={"sidebar_width": 99999, "project_panel_width": 10},
        )
        assert widths.status_code == 200
        assert widths.json()["sidebar_width"] == 560  # clamped to max
        assert widths.json()["project_panel_width"] == 320  # clamped to min
        zero = client.post("/api/ui/preferences", json={"sidebar_width": 0})
        assert zero.status_code == 200
        assert zero.json()["sidebar_width"] == 0

        response = client.post(
            "/api/ui/preferences",
            json={
                "widget_order": ["skill:two", "skill:one", "skill:two", ""],
                "nested_subagents_expanded": False,
            },
        )
        assert response.status_code == 200
        assert response.json()["widget_order"] == ["skill:two", "skill:one"]
        assert response.json()["nested_subagents_expanded"] is False

        persisted = client.get("/api/ui/preferences")
        assert persisted.status_code == 200
        assert persisted.json()["widget_order"] == ["skill:two", "skill:one"]
        assert persisted.json()["nested_subagents_expanded"] is False

        partial_order = client.post(
            "/api/ui/preferences",
            json={"widget_order": ["skill:three"]},
        )
        assert partial_order.status_code == 200
        assert partial_order.json()["widget_order"] == ["skill:three"]
        assert partial_order.json()["nested_subagents_expanded"] is False

        partial_nested = client.post(
            "/api/ui/preferences",
            json={"nested_subagents_expanded": True},
        )
        assert partial_nested.status_code == 200
        assert partial_nested.json()["widget_order"] == ["skill:three"]
        assert partial_nested.json()["nested_subagents_expanded"] is True

        assert client.post("/api/ui/preferences", json=[]).status_code == 400
        assert client.post("/api/ui/preferences", json={"widget_order": "bad"}).status_code == 400
        assert client.post("/api/ui/preferences", json={"project_seen_revision": {"racer": "bad"}}).status_code == 400
        assert client.post("/api/ui/preferences", json={"unknown": True}).status_code == 400

        # The interface language is an install-wide SETTING (OUROBOROS_UI_LANGUAGE via
        # /api/ui/i18n/language), never a UI preference: here it is an unknown key.
        assert client.post("/api/ui/preferences", json={"language": "ru"}).status_code == 400
        assert "language" not in client.get("/api/ui/preferences").json()


def test_empty_chat_welcome_preference_round_trip_and_refusals(tmp_path):
    from starlette.testclient import TestClient

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        assert client.get("/api/ui/preferences").json()["welcome"] == {"mode": "default", "text": ""}
        custom = {"mode": "custom", "text": "Привет <b>мир</b>\nagain"}
        response = client.post("/api/ui/preferences", json={"welcome": custom})
        assert response.status_code == 200
        assert response.json()["welcome"] == custom
        assert client.get("/api/ui/preferences").json()["welcome"] == custom
        for invalid in ({"mode": "custom", "text": "  "}, {"mode": "custom", "text": "x" * 501},
                        {"mode": "other", "text": "x"}, {"mode": "custom"}, None):
            assert client.post("/api/ui/preferences", json={"welcome": invalid}).status_code == 400
            assert client.get("/api/ui/preferences").json()["welcome"] == custom
        hidden = {"mode": "hidden", "text": custom["text"]}
        assert client.post("/api/ui/preferences", json={"welcome": hidden}).json()["welcome"] == hidden
        assert client.post("/api/ui/preferences", json={"widget_order": ["skill:x"]}).json()["welcome"] == hidden
        default = {"mode": "default", "text": custom["text"]}
        assert client.post("/api/ui/preferences", json={"welcome": default}).json()["welcome"] == default


def test_hand_edited_welcome_is_read_without_disturbing_other_keys(tmp_path):
    """`welcome` has no Settings control: the owner edits the file (docs/DESIGN.md)."""
    from starlette.testclient import TestClient

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    path = tmp_path / "state" / "ui_preferences.json"
    path.parent.mkdir(parents=True)
    with TestClient(app) as client:
        for welcome in ({"mode": "hidden", "text": ""}, {"mode": "custom", "text": "Доброе утро"},
                        {"mode": "default", "text": ""}):
            path.write_text(json.dumps({"sidebar_width": 300, "welcome": welcome}), encoding="utf-8")
            prefs = client.get("/api/ui/preferences").json()
            assert prefs["welcome"] == welcome and prefs["sidebar_width"] == 300
        # A value the POST contract refuses reads as the default instead of resetting every
        # other key, and cannot block their writes; the next write stores the default.
        for invalid in ({"mode": "Hidden", "text": ""}, {"mode": "custom", "text": " "},
                        {"mode": "custom", "text": "x" * 501}, {"mode": "custom"},
                        {"mode": "hidden", "text": "", "extra": 1}, "hidden", None):
            path.write_text(json.dumps({"sidebar_width": 300, "welcome": invalid}), encoding="utf-8")
            prefs = client.get("/api/ui/preferences").json()
            assert prefs["welcome"] == {"mode": "default", "text": ""} and prefs["sidebar_width"] == 300
            assert "unreadable" not in prefs, "the file was read: the other keys are the owner's"
        response = client.post("/api/ui/preferences", json={"nested_subagents_expanded": True})
        assert response.status_code == 200 and response.json()["sidebar_width"] == 300
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["welcome"] == {"mode": "default", "text": ""} and stored["nested_subagents_expanded"] is True


def test_welcome_text_with_a_lone_surrogate_is_refused_and_read_as_default(tmp_path):
    """JSON's "\\ud800" escape parses to a str UTF-8 cannot encode; it never reaches a response or the file."""
    from starlette.testclient import TestClient

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    path = tmp_path / "state" / "ui_preferences.json"
    path.parent.mkdir(parents=True)
    lone = {"mode": "custom", "text": "Hello \ud800 there"}
    # json.dumps escapes non-ASCII, so the file carries the astral emoji as a "🌅" pair.
    normal = {"mode": "custom", "text": "Доброе утро 🌅 中文"}
    with TestClient(app) as client:
        path.write_text(json.dumps({"sidebar_width": 300, "welcome": normal}), encoding="utf-8")
        assert client.get("/api/ui/preferences").json()["welcome"] == normal
        response = client.post("/api/ui/preferences", json={"welcome": normal})
        assert response.status_code == 200 and response.json()["welcome"] == normal
        stored = path.read_bytes()
        response = client.post("/api/ui/preferences", content=json.dumps({"welcome": lone}),
                               headers={"Content-Type": "application/json"})
        assert response.status_code == 400
        assert response.json()["error"] == "welcome text must be valid Unicode"
        assert path.read_bytes() == stored
        # A hand edit carrying one reads as the default without costing the other keys,
        # and an unrelated write succeeds and stores the default.
        path.write_text(json.dumps({"sidebar_width": 300, "welcome": lone}), encoding="utf-8")
        prefs = client.get("/api/ui/preferences").json()
        assert prefs["welcome"] == {"mode": "default", "text": ""} and prefs["sidebar_width"] == 300
        response = client.post("/api/ui/preferences", json={"nested_subagents_expanded": True})
        assert response.status_code == 200, response.text
        assert response.json()["sidebar_width"] == 300
        stored = json.loads(path.read_text(encoding="utf-8"))
        assert stored["welcome"] == {"mode": "default", "text": ""}
        assert stored["sidebar_width"] == 300 and stored["nested_subagents_expanded"] is True


def test_ui_preferences_concurrent_paint_acks_are_monotonic(tmp_path):
    from ouroboros.gateway.ui_preferences import api_ui_preferences_post
    from ouroboros.projects_registry import create_project

    create_project(tmp_path, "race", name="Race")
    for _ in range(5):
        advance_room_revision(tmp_path, project_id="race")
    barrier = threading.Barrier(2)

    def _post(revision: int) -> int:
        async def _json():
            barrier.wait(timeout=5)
            return {"project_seen_revision": {"race": revision}}

        request = SimpleNamespace(
            app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)),
            json=_json,
        )
        return asyncio.run(api_ui_preferences_post(request)).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(_post, (2, 5)))
    assert statuses == [200, 200]
    stored = json.loads((tmp_path / "state" / "ui_preferences.json").read_text(encoding="utf-8"))
    assert stored["project_seen_revision"]["race"] == 5


def test_project_acks_include_closed_active_rooms_and_preserve_cursor_order_at_the_bound(tmp_path):
    from starlette.testclient import TestClient

    from ouroboros import projects_registry as registry

    for pid in ("open", "closed", "deleting", "gone", "third"):
        registry.create_project(tmp_path, pid)
        advance_room_revision(tmp_path, project_id=pid)
    longest = "x" * 64
    registry.create_project(tmp_path, longest)
    registry.update_project(tmp_path, "closed", closed={"at": "2026-10-30T12:00:00Z", "by": "owner", "note": ""})
    registry.begin_project_deletion(tmp_path, "deleting")
    registry.begin_project_deletion(tmp_path, "gone")
    registry.complete_project_deletion(tmp_path, "gone")
    path = tmp_path / "state/ui_preferences.json"
    prior = {f"older-{n}": 1 for n in range(998)}
    path.write_text(json.dumps({"project_seen_revision": prior}), encoding="utf-8")
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        asked = {"closed": 99, "gone": 99, "deleting": 99, "unknown": 99, longest + "-other": 99, "third": 99, "open": 99}
        response = client.post("/api/ui/preferences", json={"project_seen_revision": asked})
        assert response.status_code == 200, response.text
        seen = response.json()["project_seen_revision"]
        # 998 + 3 evicts just the oldest. Request order differs from registry order.
        expected = [*list(prior)[1:], "closed", "third", "open"]
        assert list(seen.items()) == [(pid, 1) for pid in expected]
        assert list(client.get("/api/ui/preferences").json()["project_seen_revision"].items()) == list(seen.items())
        stale = client.post("/api/ui/preferences", json={"project_seen_revision": {"closed": 0, "unknown": 1}})
        assert stale.json()["project_seen_revision"] == seen
        assert list(client.get("/api/ui/preferences").json()["project_seen_revision"]) == expected


def test_cancelled_write_settles_once_and_does_not_block_a_conditional_get(tmp_path, monkeypatch):
    """While a cancelled write settles, GET sees the last commit and successive reorders wait their turn."""
    from contextlib import contextmanager
    from unittest.mock import AsyncMock

    import httpx

    from ouroboros.gateway import ui_preferences as prefs, ws

    url = "/api/ui/preferences"
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    path = tmp_path / "state/ui_preferences.json"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(b'{"sidebar_width":300}')
    read, lock, write = prefs._read_preferences_bytes, prefs._preferences_lock, prefs.atomic_write_json
    reads, locks, writes, frames = [], [], [], []
    entered, release = threading.Event(), threading.Event()

    def read_file(target):
        reads.append(threading.get_ident())
        return read(target)

    @contextmanager
    def tracked_lock(target):
        with lock(target):
            locks.append(threading.get_ident())
            yield
        locks.append(threading.get_ident())

    def hold_write(*args, **kwargs):
        writes.append(threading.get_ident())
        entered.set()
        assert release.wait(5), "the request blocked its event loop"
        write(*args, **kwargs)

    def notify(frame):
        frames.append((threading.get_ident(), frame, json.loads(path.read_bytes())["contributions"]["hidden"]))

    monkeypatch.setattr(prefs, "_read_preferences_bytes", read_file)
    monkeypatch.setattr(prefs, "_preferences_lock", tracked_lock)
    monkeypatch.setattr(prefs, "atomic_write_json", hold_write)
    monkeypatch.setattr(ws, "broadcast_ws_sync", notify)

    async def scenario():
        accepted = asyncio.Queue()
        parse = prefs.request_json_or
        dispatch = AsyncMock(wraps=prefs.run_sync_to_completion)

        async def read_body(request, default):
            body = await parse(request, default)
            if "widget_order" in body:
                accepted.put_nowait(body["widget_order"])
            return body

        monkeypatch.setattr(prefs, "request_json_or", read_body)
        monkeypatch.setattr(prefs, "run_sync_to_completion", dispatch)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            tag = (await client.get(url)).headers["etag"]
            pending = asyncio.create_task(client.post(url, json={
                "main_seen_revision": 0, "contributions": {"hide": ["menu"]}}))
            orders = [["a", "b"], ["b", "a"]]
            queued = []
            try:
                assert await asyncio.to_thread(entered.wait, 5)
                pending.cancel()
                for order in orders:
                    queued.append(asyncio.create_task(client.post(url, json={"widget_order": order})))
                    assert await asyncio.wait_for(accepted.get(), 5) == order
                pending.cancel()
                held = await asyncio.wait_for(client.get(url, headers={"If-None-Match": tag}), 5)
                assert (held.status_code, held.content, held.headers["etag"]) == (304, b"", tag)
                assert not pending.done() and not frames
                assert dispatch.await_count == 1, "both reorders must wait before taking a worker"
            finally:
                release.set()
                await asyncio.wait_for(asyncio.gather(pending, *queued, return_exceptions=True), 5)
            with pytest.raises(asyncio.CancelledError):
                pending.result()
            assert [task.result().json()["widget_order"] for task in queued] == orders
            assert len(writes) == 3 and locks[::2] == locks[1::2] == writes
            assert frames == [(writes[0], {"type": "ui_preferences_changed", "keys": ["contributions"]}, ["menu"])]
            current = await client.get(url, headers={"If-None-Match": tag})
            assert current.status_code == 200 and current.headers["etag"] != tag
            assert current.json()["widget_order"] == orders[-1]
            assert current.json()["main_seen_revision"] == 0
            assert current.json()["sidebar_width"] == 300 and current.json()["contributions"]["hidden"] == ["menu"]
            assert len(reads) == 3 and threading.get_ident() not in [*reads, *writes]

    asyncio.run(scenario())


def test_ui_preferences_widget_start_mode_override(tmp_path):
    """Owner per-card launch-policy override: bounds only, whole-map replace, stale keys kept."""
    from starlette.testclient import TestClient

    from ouroboros.extension_ui_validation import WIDGET_START_MODES

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        assert client.get("/api/ui/preferences").json()["widget_start_mode"] == {}

        # Round trip. Keys are NOT checked against live widgets: a key of a disabled or
        # removed skill is kept on purpose so a temporary disable never loses the choice.
        stored = {"game:main": "retain", "gone_skill:old": "manual", "gauge:live": "auto"}
        saved = client.post("/api/ui/preferences", json={"widget_start_mode": stored})
        assert saved.status_code == 200
        assert saved.json()["widget_start_mode"] == stored
        assert client.get("/api/ui/preferences").json()["widget_start_mode"] == stored

        # POST replaces the whole map (widget_order semantics); other keys are untouched.
        replaced = client.post("/api/ui/preferences", json={"widget_start_mode": {"game:main": "manual"}})
        assert replaced.status_code == 200
        assert replaced.json()["widget_start_mode"] == {"game:main": "manual"}
        other = client.post("/api/ui/preferences", json={"widget_order": ["game:main"]})
        assert other.json()["widget_start_mode"] == {"game:main": "manual"}
        assert other.json()["widget_order"] == ["game:main"]

        # Values come from the validator's enum; any other shape is a 400 and stores nothing.
        for bad in (
            {"widget_start_mode": {"game:main": "always"}},
            {"widget_start_mode": {"game:main": 1}},
            {"widget_start_mode": {"game:main": None}},
            {"widget_start_mode": ["game:main"]},
            {"widget_start_mode": "retain"},
            {"widget_start_modes": {}},  # unknown key stays 400
        ):
            assert client.post("/api/ui/preferences", json=bad).status_code == 400, bad
        assert client.get("/api/ui/preferences").json()["widget_start_mode"] == {"game:main": "manual"}

        # Blank or oversized keys are dropped; whitespace around keys and values is trimmed
        # (the validator trims render.start the same way); null clears the map.
        trimmed = client.post(
            "/api/ui/preferences",
            json={"widget_start_mode": {"": "auto", "x" * 201: "auto", " game:main ": "retain", "gauge:live": " auto "}},
        )
        assert trimmed.json()["widget_start_mode"] == {"game:main": "retain", "gauge:live": "auto"}
        assert client.post("/api/ui/preferences", json={"widget_start_mode": None}).json()["widget_start_mode"] == {}

        # Bounded like widget_order: at most 200 entries are kept.
        many = {f"skill:{i}": WIDGET_START_MODES[i % len(WIDGET_START_MODES)] for i in range(250)}
        bounded = client.post("/api/ui/preferences", json={"widget_start_mode": many})
        assert bounded.status_code == 200
        kept = bounded.json()["widget_start_mode"]
        assert len(kept) == 200
        assert all(many[key] == mode for key, mode in kept.items())


def test_ui_preferences_widget_size_merges_by_card_and_clamps(tmp_path):
    """Owner Widgets card sizes: a POST merges by card key and null deletes one,
    widths clamp to the 12-column board (0: the author's span), heights to their
    bounds (0: as tall as the content), a size with neither is none, keys are
    never checked against live widgets, the map is bounded, and there is no
    conditional write: the last write wins, like widget_order."""
    from starlette.testclient import TestClient

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        def sizes():
            return client.get("/api/ui/preferences").json()["widget_size"]

        assert sizes() == {}
        first = client.post("/api/ui/preferences", json={"widget_size": {
            "game:main": {"w": 12, "h": 0}, "gone_skill:old": {"w": 6, "h": 0},
        }})
        assert first.status_code == 200
        assert first.json()["widget_size"] == {"game:main": {"w": 12, "h": 0}, "gone_skill:old": {"w": 6, "h": 0}}
        # Merge: a write names only the card it changes; the others stay.
        second = client.post("/api/ui/preferences", json={"widget_size": {"gauge:live": {"w": 4}}})
        assert second.json()["widget_size"] == {
            "game:main": {"w": 12, "h": 0}, "gone_skill:old": {"w": 6, "h": 0}, "gauge:live": {"w": 4, "h": 0},
        }
        # A null value deletes one key (the card falls back to its author span).
        assert client.post("/api/ui/preferences", json={"widget_size": {"gone_skill:old": None}}).json()["widget_size"] == {
            "game:main": {"w": 12, "h": 0}, "gauge:live": {"w": 4, "h": 0},
        }
        # Other keys leave the sizes alone, and a size write leaves the order alone.
        assert client.post("/api/ui/preferences", json={"widget_order": ["gauge:live", "game:main"]}).json()["widget_size"] == sizes()
        assert client.post("/api/ui/preferences", json={"widget_size": {"game:main": {"w": 8, "h": 0}}}).json()["widget_order"] == [
            "gauge:live", "game:main",
        ]
        # The file is the store: a revisit (and a restart) reads the same widths back.
        stored = json.loads((tmp_path / "state" / "ui_preferences.json").read_text(encoding="utf-8"))
        assert stored["widget_size"] == {"game:main": {"w": 8, "h": 0}, "gauge:live": {"w": 4, "h": 0}}

        # Out-of-range widths clamp to 0..12 and heights to 120..8192 (0 stays natural); a size
        # with neither axis is none; keys are trimmed; blank and oversized keys and extra
        # fields are dropped.
        clamped = client.post("/api/ui/preferences", json={"widget_size": {
            " wide:card ": {"w": 99, "h": 640, "x": 3}, "tiny:card": {"w": -5}, "short:card": {"w": 0, "h": 40},
            "tall:card": {"w": 2, "h": 99999}, "": {"w": 4}, "x" * 201: {"w": 4},
        }})
        assert clamped.status_code == 200
        stored_sizes = clamped.json()["widget_size"]
        assert {key: stored_sizes[key] for key in ("wide:card", "short:card", "tall:card")} == {
            "wide:card": {"w": 12, "h": 640}, "short:card": {"w": 0, "h": 120}, "tall:card": {"w": 2, "h": 8192},
        }
        assert "tiny:card" not in stored_sizes, "no width and no height is no size"
        assert "" not in stored_sizes and "x" * 201 not in stored_sizes

        # The axes are independent writes of one card: a height alone keeps the author's width,
        # a later width keeps the height, and a size with neither deletes the card's entry.
        assert client.post("/api/ui/preferences", json={"widget_size": {"axes:card": {"w": 0, "h": 432}}}).json()[
            "widget_size"]["axes:card"] == {"w": 0, "h": 432}
        assert client.post("/api/ui/preferences", json={"widget_size": {"axes:card": {"w": 3, "h": 432}}}).json()[
            "widget_size"]["axes:card"] == {"w": 3, "h": 432}
        assert "axes:card" not in client.post("/api/ui/preferences", json={"widget_size": {
            "axes:card": {"w": 0, "h": 0}}}).json()["widget_size"]

        # Any other shape is a 400 and stores nothing; the PR-era condition key is unknown.
        before = sizes()
        for bad in (
            {"widget_size": ["game:main"]},
            {"widget_size": "wide"},
            {"widget_size": {"game:main": [4, 0]}},
            {"widget_size": {"game:main": {"h": 0}}},
            {"widget_size": {"game:main": {"w": "4"}}},
            {"widget_size": {"game:main": {"w": 4.5}}},
            {"widget_size": {"game:main": {"w": True}}},
            {"widget_size": {"game:main": {"w": 4, "h": None}}},
            {"widget_sizes": {}},
            {"widget_size": {"game:main": {"w": 4}}, "widget_layout_if": {}},
        ):
            assert client.post("/api/ui/preferences", json=bad).status_code == 400, bad
        assert sizes() == before

        # A null map clears every width.
        assert client.post("/api/ui/preferences", json={"widget_size": None}).json()["widget_size"] == {}
        # Bounded at 200 keys; the most recently changed cards are the ones kept.
        many = {f"skill:{i}": {"w": 4, "h": 0} for i in range(250)}
        bounded = client.post("/api/ui/preferences", json={"widget_size": many})
        assert list(bounded.json()["widget_size"]) == list(many)[:200]
        newest = client.post("/api/ui/preferences", json={"widget_size": {"late:card": {"w": 6}}}).json()["widget_size"]
        assert len(newest) == 200
        assert list(newest)[-1] == "late:card" and "skill:0" not in newest


def test_corrupt_stored_preferences_read_as_defaults(tmp_path, monkeypatch):
    """The preferences file is shared (project read cursors, panel widths, the
    empty-Main welcome); a corrupt one reads as defaults instead of failing the
    whole surface, and the next write replaces it. Only an absent file is new
    (no file, its folder not created yet: exactly the defaults): a saved one the
    read cannot use, or one a failed lookup cannot rule out, says so
    (``unreadable``), so no client takes those defaults for the owner's choices
    (Costs then starts no widget by itself), and the read leaves its bytes as
    they are."""
    import errno
    import os
    import pathlib

    from starlette.testclient import TestClient

    from ouroboros.gateway.ui_preferences import DEFAULT_UI_PREFERENCES

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    path = tmp_path / "state" / "ui_preferences.json"
    defaults = json.loads(json.dumps(DEFAULT_UI_PREFERENCES))

    def windows_not_found(real):
        def call(target, *args, **kwargs):
            try:
                return real(target, *args, **kwargs)
            except NotADirectoryError as exc:
                if os.path.isdir(os.path.dirname(os.fspath(target))):
                    raise  # the target itself is a file: Windows raises ENOTDIR too
                raise FileNotFoundError(errno.ENOENT, "[WinError 3] path not found", os.fspath(target)) from exc
        return call

    def permission_denied_for(target_path, real):
        def call(target, *args, **kwargs):
            if isinstance(target, (str, os.PathLike)) and pathlib.Path(target) == target_path:
                raise PermissionError(errno.EACCES, "Permission denied", str(target))
            return real(target, *args, **kwargs)
        return call

    with TestClient(app) as client:
        assert client.get("/api/ui/preferences").json() == defaults, "a new installation: its folder not created yet"
        # A file where the folder belongs is no proof of absence: POSIX raises ENOTDIR on lstat,
        # while Windows reports ERROR_PATH_NOT_FOUND (FileNotFoundError), the same as a missing parent.
        path.parent.write_text("not a folder", encoding="utf-8")
        assert client.get("/api/ui/preferences").json() == {**defaults, "unreadable": True}
        with monkeypatch.context() as patch:
            patch.setattr(os, "lstat", windows_not_found(os.lstat))
            patch.setattr(pathlib.Path, "lstat", windows_not_found(pathlib.Path.lstat))
            assert client.get("/api/ui/preferences").json() == {**defaults, "unreadable": True}
        assert path.parent.read_bytes() == b"not a folder"
        path.parent.unlink()
        path.parent.mkdir()
        assert client.get("/api/ui/preferences").json() == defaults, "the folder, no file yet: still new"
        # Nor is a lookup that fails on the path or on an ancestor (Python 3.14's is_file() says False for it).
        with monkeypatch.context() as patch:
            patch.setattr(os, "lstat", permission_denied_for(path, os.lstat))
            patch.setattr(pathlib.Path, "lstat", permission_denied_for(path, pathlib.Path.lstat))
            assert client.get("/api/ui/preferences").json() == {**defaults, "unreadable": True}
        with monkeypatch.context() as patch:
            patch.setattr(os, "stat", permission_denied_for(path.parent, os.stat))
            assert client.get("/api/ui/preferences").json() == {**defaults, "unreadable": True}
        # A non-regular entry at the saved path is neither opened nor treated as absent.
        path.mkdir()
        open_file = pathlib.Path.open

        def only_regular(target, *args, **kwargs):
            assert target != path, "a non-regular preferences entry was opened"
            return open_file(target, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(pathlib.Path, "open", only_regular)
            read = client.get("/api/ui/preferences")
            assert read.json() == {**defaults, "unreadable": True} and "etag" not in read.headers
        path.rmdir()
        # Another shape, a value this release refuses (a hand edit, a newer release's), cut off mid-write by hand.
        for saved in (b'[]', b'{"widget_start_mode": {"game:main": "always"}}', b'{"widget_size":'):
            path.write_bytes(saved)
            read = client.get("/api/ui/preferences")
            assert read.status_code == 200
            assert read.json() == {**defaults, "unreadable": True}, saved
            assert path.read_bytes() == saved
        written = client.post("/api/ui/preferences", json={"widget_size": {"game:main": {"w": 6, "h": 0}}})
        assert written.status_code == 200
        assert "unreadable" not in written.json()
        assert json.loads(path.read_text(encoding="utf-8"))["widget_size"] == {"game:main": {"w": 6, "h": 0}}
        assert "unreadable" not in client.get("/api/ui/preferences").json()


def test_get_of_a_saved_document_answers_its_etag_and_an_empty_304_when_it_is_held(tmp_path, monkeypatch):
    """A conditional GET repeats no saved document the client holds; any other read is the full answer."""
    from starlette.testclient import TestClient

    from ouroboros.gateway import ui_preferences

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    path = tmp_path / "state" / "ui_preferences.json"
    with TestClient(app) as client:
        fresh = client.get("/api/ui/preferences")
        assert fresh.status_code == 200 and "etag" not in fresh.headers, "no saved document: nothing to validate"
        assert fresh.headers["cache-control"] == "private, no-store"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b'{"widget_order":["a"]}')
        first = client.get("/api/ui/preferences")
        tag = first.headers["etag"]
        assert tag.startswith('W/"') and first.headers["cache-control"] == "private, no-store"
        for fields in ([tag], [tag.removeprefix("W/")], [f'"other", {tag}'], ['"other"', tag]):
            held = client.get("/api/ui/preferences", headers=[("If-None-Match", value) for value in fields])
            assert (held.status_code, held.content, held.headers["etag"]) == (304, b"", tag), fields
            assert held.headers["cache-control"] == "private, no-store"
        for value in ('"other"', "*"):
            full = client.get("/api/ui/preferences", headers={"If-None-Match": value})
            assert (full.status_code, full.content, full.headers["etag"]) == (200, first.content, tag)

        # Unchanged bytes skip the parse and normalization: neither may run for a held document.
        def never(*_args, **_kwargs):
            raise AssertionError("a held document was parsed or normalized again")

        open_file = type(path).open
        attempts = 0

        def across_replace(target, *args, **kwargs):
            nonlocal attempts
            if target == path:
                attempts += 1
                if attempts == 1:
                    raise PermissionError("Windows sharing violation")
            return open_file(target, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(ui_preferences, "json", SimpleNamespace(loads=never))
            patch.setattr(ui_preferences, "_normalize_preferences", never)
            assert client.get("/api/ui/preferences", headers={"If-None-Match": tag}).status_code == 304
            patch.setattr(ui_preferences, "IS_WINDOWS", True)
            patch.setattr(type(path), "open", across_replace)
            held = client.get("/api/ui/preferences", headers={"If-None-Match": tag})
            assert (attempts, held.status_code, held.content, held.headers["etag"]) == (2, 304, b"", tag)

        # A same-length replacement is a new document whatever its mtime and size say.
        path.write_bytes(b'{"widget_order":["b"]}')
        changed = client.get("/api/ui/preferences", headers={"If-None-Match": tag})
        assert changed.status_code == 200 and changed.json()["widget_order"] == ["b"]
        assert changed.headers["etag"] != tag and changed.headers["etag"].startswith('W/"')
        # A document this release cannot use is the defaults saying so, with nothing to hold on to.
        for saved in (b'{"widget_size":', b"[]", b'{"widget_order":["\xff"]}'):
            path.write_bytes(saved)
            broken = client.get("/api/ui/preferences", headers={"If-None-Match": changed.headers["etag"]})
            assert broken.status_code == 200 and broken.json().get("unreadable") is True and "etag" not in broken.headers
            assert broken.headers["cache-control"] == "private, no-store"
        path.unlink()
        missing = client.get("/api/ui/preferences", headers={"If-None-Match": changed.headers["etag"]})
        assert missing.status_code == 200 and "unreadable" not in missing.json() and "etag" not in missing.headers


def test_unreadable_preferences_get_logs_one_warning_until_a_read_recovers(tmp_path, caplog):
    from starlette.testclient import TestClient

    url = "/api/ui/preferences"
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    path = tmp_path / "state" / "ui_preferences.json"
    path.parent.mkdir(exist_ok=True)
    good = b'{"sidebar_width":310}'
    broken = b'{"sidebar_width":'

    def assert_broken_episode(expected_warnings):
        path.write_bytes(broken)
        for _ in range(3):
            response = client.get(url, headers=conditional)
            assert response.status_code == 200 and response.json()["unreadable"] is True
            assert "etag" not in response.headers
        assert path.read_bytes() == broken
        warnings = [
            row for row in caplog.records
            if row.name == "ouroboros.gateway.ui_preferences" and row.levelno == logging.WARNING
        ]
        assert len(warnings) == expected_warnings
        assert all(row.exc_info for row in warnings)

    with TestClient(app) as client:
        path.write_bytes(good)
        conditional = {"If-None-Match": client.get(url).headers["etag"]}
        assert_broken_episode(1)
        path.write_bytes(good)
        assert client.get(url, headers=conditional).status_code == 304
        assert_broken_episode(2)
        path.unlink()
        assert "unreadable" not in client.get(url, headers=conditional).json()
        assert_broken_episode(3)
        path.write_bytes(good)
        recovered = client.get(url)
        assert recovered.status_code == 200 and recovered.json()["sidebar_width"] == 310
        assert "unreadable" not in recovered.json()
        assert_broken_episode(4)


def test_preferences_validator_uses_normalized_read_ahead_and_survives_a_cold_app(tmp_path):
    from starlette.testclient import TestClient

    url = "/api/ui/preferences"
    path = tmp_path / "state" / "ui_preferences.json"

    def app_for_test():
        app = Starlette(routes=collect_routes(data_dir=tmp_path))
        app.state.drive_root = tmp_path
        return app

    app = app_for_test()
    path.parent.mkdir(exist_ok=True)
    saved = {"main_seen_revision": 3, "project_seen_revision": {"racer": 5}, "read_ahead_revisions": {"1": [[8, 8]]}}
    path.write_text(json.dumps(saved), encoding="utf-8")
    with TestClient(app) as client:
        first = client.get(url)
        tag = first.headers["etag"]
        saved["read_ahead_revisions"]["1"].append([9, 9])
        path.write_text(json.dumps(saved), encoding="utf-8")
        changed = client.get(url, headers={"If-None-Match": tag})
        assert changed.status_code == 200
        assert changed.json() == {**first.json(), "read_ahead_revisions": {"1": [[8, 9]]}}
        tag = changed.headers["etag"]
        assert tag != first.headers["etag"]

    # Different raw bytes and no process memo, but the same normalized projection.
    saved["read_ahead_revisions"]["1"] = [[8, 9]]
    path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
    with TestClient(app_for_test()) as client:
        held = client.get(url, headers={"If-None-Match": tag})
        assert (held.status_code, held.content, held.headers["etag"]) == (304, b"", tag)
        assert held.headers["cache-control"] == "private, no-store"
        # A GET validator does not change POST behavior, even when it names the current response.
        written = client.post(url, json={"widget_order": ["new"]}, headers={"If-None-Match": tag})
        assert written.status_code == 200 and "etag" not in written.headers
        assert written.json() == {**changed.json(), "widget_order": ["new"], "ok": True}
        current = client.get(url, headers={"If-None-Match": tag})
        assert current.status_code == 200 and current.json()["widget_order"] == ["new"]


def test_preferences_conditional_get_is_published_without_changing_post(tmp_path):
    from starlette.testclient import TestClient

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        entries = {row["method"]: row for row in client.get("/api/contract").json()["http"]
                   if row["path"] == "/api/ui/preferences"}
    assert entries["GET"]["headers"] == ["If-None-Match"]
    assert entries["GET"]["responses"] == {
        "200": {"content_type": "application/json", "schemas": ["UiPreferencesResponse"]},
        "304": {"content_type": "", "schemas": []},
    }
    assert "headers" not in entries["POST"] and set(entries["POST"]["responses"]) == {"200", "400", "503"}


def test_the_preferences_etag_is_one_answer_gzipped_or_not(tmp_path):
    from starlette.middleware import Middleware
    from starlette.testclient import TestClient

    from ouroboros.server_web import GzipText

    app = Starlette(routes=collect_routes(data_dir=tmp_path), middleware=[Middleware(GzipText)])
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        saved = client.post("/api/ui/preferences", json={"widget_order": [f"widget-{number:03}" for number in range(80)]})
        assert saved.status_code == 200
        plain = client.get("/api/ui/preferences", headers={"Accept-Encoding": "identity"})
        assert plain.status_code == 200 and "content-encoding" not in plain.headers
        packed = client.get("/api/ui/preferences", headers={"Accept-Encoding": "gzip"})
        assert packed.status_code == 200 and packed.json() == plain.json()
        assert packed.headers["content-encoding"] == "gzip" and packed.headers["etag"] == plain.headers["etag"]
        held = client.get("/api/ui/preferences", headers={"Accept-Encoding": "gzip", "If-None-Match": plain.headers["etag"]})
        assert (held.status_code, held.content) == (304, b"")


def test_widget_board_bounds_have_one_value_in_python_and_the_browser():
    """The server clamps with the bounds the browser normalizes with; its bound of `w` is Full width."""
    import re
    from pathlib import Path

    from ouroboros.gateway import ui_preferences as prefs

    source = (Path(__file__).resolve().parent.parent / "web" / "modules" / "widget_size.js").read_text(encoding="utf-8")

    def js(name: str) -> int:
        match = re.search(rf"export const {name} = (\d+);", source)
        assert match, name
        return int(match.group(1))

    assert js("WIDGET_FULL_SPAN") == prefs.WIDGET_GRID_COLUMNS
    assert js("WIDGET_SIZE_MAX_ITEMS") == prefs._MAX_WIDGET_SIZE_ITEMS
    assert js("WIDGET_HEIGHT_MIN") == prefs.WIDGET_HEIGHT_MIN
    assert js("WIDGET_HEIGHT_MAX") == prefs.WIDGET_HEIGHT_MAX


def test_a_write_over_preferences_that_were_not_read_changes_none_of_them(tmp_path, monkeypatch):
    """One failed read of a whole file: the write would keep its own group and lose the pins, sizes and read marks."""
    from pathlib import Path

    from starlette.testclient import TestClient

    from ouroboros.gateway import ws
    from ouroboros.gateway.ui_preferences import record_model_recent

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    path, real = tmp_path / "state" / "ui_preferences.json", Path.read_text
    with TestClient(app) as client:
        welcome = {"mode": "custom", "text": "Welcome back"}
        assert client.post("/api/ui/preferences", json={"sidebar_width": 250, "welcome": welcome}).status_code == 200
        before = path.read_bytes()
        frames = []
        with monkeypatch.context() as patch:
            patch.setattr(ws, "broadcast_ws_sync", frames.append)
            patch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                          if self == path else real(self, *a, **k))
            refused = client.post("/api/ui/preferences", json={
                "nested_subagents_expanded": True, "main_seen_revision": 10, "contributions": {"hide": ["menu"]}})
            with pytest.raises(OSError, match="injected"):
                record_model_recent(tmp_path, "vendor/model")
        assert refused.status_code == 503 and "injected" in refused.json()["error"] and path.read_bytes() == before
        assert not frames
        saved = client.post("/api/ui/preferences", json={"nested_subagents_expanded": True, "main_seen_revision": 0}).json()
        assert saved["sidebar_width"] == 250 and saved["welcome"] == welcome


def test_model_recents_are_bounded_deduplicated_and_server_written(tmp_path):
    from starlette.testclient import TestClient
    from ouroboros.gateway.ui_preferences import record_model_recent

    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    client = TestClient(app)
    assert client.post("/api/ui/preferences", json={"sidebar_width": 250}).status_code == 200
    for index in range(6):
        record_model_recent(tmp_path, f"vendor/model-{index}")
    expected = [{"model": f"vendor/model-{index}", "use_local": False} for index in (5, 4, 3, 2)]
    assert client.get("/api/ui/preferences").json()["model_recents"] == expected
    record_model_recent(tmp_path, "vendor/model-3")
    expected = [expected[2], expected[0], expected[1], expected[3]]
    assert client.get("/api/ui/preferences").json()["model_recents"] == expected
    # Locality is part of route identity; both choices stay visible.
    record_model_recent(tmp_path, "vendor/model-3", True)
    expected = [{"model": "vendor/model-3", "use_local": True}, *expected[:3]]
    before = (tmp_path / "state/ui_preferences.json").read_bytes()
    for value in ([], expected, "invalid"):
        assert client.post("/api/ui/preferences", json={"model_recents": value}).status_code == 400
        assert (tmp_path / "state/ui_preferences.json").read_bytes() == before
    assert client.post("/api/ui/preferences", json={"nested_subagents_expanded": True}).status_code == 200
    result = client.get("/api/ui/preferences").json()
    assert result["model_recents"] == expected and result["sidebar_width"] == 250
