"""App Cast over the actual gateway route and local authority readers, with synthetic IPC."""

import asyncio
import base64
import json
import os
import threading
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

import ouroboros
from ouroboros import projects_registry, server_control, server_process
from ouroboros.cancel_intents import request_cancel
from ouroboros.gateway.router import collect_routes
from ouroboros.owner_pause import install_fence
from ouroboros.server_auth import recall_serving_app
from ouroboros.task_results import write_task_result
from ouroboros.task_status import execution_owner_record
from supervisor import queue, workers

TASK = "synthetic-cast"
PATH = f"/api/tasks/{TASK}/window-preview"
ORIGIN = "http://127.0.0.1:8765"
TICKET, SESSION, PROFILE = "a" * 64, "b" * 32, "c" * 16
HEADERS = {"Sec-Fetch-Site": "same-origin", "X-Window-Preview": TICKET, "X-Profile-Scope": PROFILE}
PARAMS = {"attempt": "1", "room": "1", "session": SESSION, "after": "0"}
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+aWMsAAAAASUVORK5CYII=")
PUBLIC = {"session_id": SESSION, "seq": 3, "image_width": 1, "image_height": 1, "frame_age_ms": 7.5,
          "app": 'Éditeur\r\n"Lab"', "window_id": 9, "point": None}
PRIVATE = {"ok": True, "image": True, "pid": 500, "title": "Private caption",
           "diagnostic": "/private/synthetic/trace", "ticket": TICKET}


@pytest.fixture
def cast(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    task = {"id": TASK, "type": "task", "root_task_id": TASK, "chat_id": 1, "_attempt": 1}
    task["_execution_owner"] = execution_owner_record(root, task, "pooled")
    running = {"task": task, "attempt": 1, "worker_id": 7, "phase_generation": "fixture-dispatch"}
    proc = SimpleNamespace(pid=500, is_alive=lambda: True)
    slot = workers.Worker(7, proc, None, busy_task_id=TASK)
    for name, value in {"RUNNING": {TASK: running}, "BUDGET_ROOT_FENCES": {}, "RETURNS_NAMED": {},
                        "DRIVE_ROOT": root, "OWNER_PID": os.getpid(), "INITIALIZED": True}.items():
        monkeypatch.setattr(queue, name, value)
    monkeypatch.setattr(workers, "WORKERS", {7: slot})
    write_task_result(root, TASK, "running", type="task", root_task_id=TASK)
    # The fixture supplies only the private launch/capture seam. The gateway owns admission and both live reads.
    ipc = SimpleNamespace(calls=[], authorizations=[], session=SESSION, reply=({**PUBLIC, **PRIVATE}, PNG))

    def authorized(*args):
        ipc.authorizations.append(args)
        return args == (TICKET, TASK, task["_execution_owner"]["task_attempt"], 1, SESSION)

    def offered(_root, _task, _attempt, _room, pid):
        assert not queue._queue_lock._is_owned()
        return ipc.session if pid == 500 else ""

    def pull(*args):
        assert not queue._queue_lock._is_owned()
        ipc.calls.append(args)
        return ipc.reply

    ipc.authorized, ipc.offered, ipc.pull = authorized, offered, pull
    monkeypatch.setattr(ouroboros, "window_preview", ipc, raising=False)
    app = Starlette(routes=collect_routes(data_dir=root))
    app.state.drive_root = root
    app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda: PROFILE)
    return SimpleNamespace(app=app, served=recall_serving_app(app)["app"], root=root, ipc=ipc,
                           task=task, running=running, slot=slot, proc=proc)


def _get(cast, *, headers=None, params=None, peer="127.0.0.1", method="GET", raw_admission=True):
    header = HEADERS if headers is None else headers
    query = PARAMS if params is None else params
    with TestClient(cast.served if raw_admission else cast.app,
                    base_url=ORIGIN, client=(peer, 45000)) as client:
        return client.request(method, PATH, params=query, headers=header)


def _empty(response, status):
    assert response.status_code == status
    assert response.headers["cache-control"] == "no-store"
    assert "X-Window-Frame" not in response.headers
    assert response.content == b""


def test_owner_get_returns_binary_and_only_ascii_escaped_public_frame_facts(cast):
    public = {**PUBLIC, "point": {"x": 0, "y": 0.5, "label": '✓ "here"\n'}}
    cast.ipc.reply = ({**public, **PRIVATE, "point": {**public["point"], "raw": "private transform"}}, PNG)
    response = _get(cast)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-content-type-options"] == "nosniff"
    header = response.headers["x-window-frame"]
    assert header.isascii() and "\n" not in header and "\r" not in header
    assert json.loads(header) == public
    assert response.content == PNG
    assert cast.ipc.calls == [(cast.root, TASK, 1, 1, 500, SESSION, 0)]
    assert len(cast.ipc.authorizations) == 2


def test_direct_queue_owner_uses_physical_attempt_zero_and_same_origin_header(cast):
    cast.task.pop("_attempt")
    cast.task["_execution_owner"] = execution_owner_record(cast.root, cast.task, "direct")
    headers = {key: value for key, value in HEADERS.items() if key != "Sec-Fetch-Site"}
    headers["Origin"] = ORIGIN
    assert _get(cast, params={**PARAMS, "attempt": "0"}, headers=headers).status_code == 200
    assert cast.ipc.calls == [(cast.root, TASK, 0, 1, 500, SESSION, 0)]


def test_a_project_binding_supersedes_the_queued_main_address(cast):
    binding = projects_registry.bind_task_to_project(
        cast.root, TASK, "synthetic-room", origin={"absent": "system"})
    room = binding["project_chat_id"]
    cast.ipc.authorized = lambda *args: args == (TICKET, TASK, 1, room, SESSION)
    assert _get(cast, params={**PARAMS, "room": str(room)}).status_code == 200
    assert cast.ipc.calls == [(cast.root, TASK, 1, room, 500, SESSION, 0)]


def test_numeric_ipv6_loopback_is_accepted_on_that_same_socket(cast):
    async def check():
        transport = httpx.ASGITransport(app=cast.served, client=("::1", 45000))
        async with httpx.AsyncClient(transport=transport, base_url="http://[::1]:8765") as client:
            response = await client.get(PATH, params=PARAMS, headers=HEADERS)
        assert response.status_code == 200 and response.content == PNG

    asyncio.run(check())


@pytest.mark.parametrize("headers", [
    {"Host": "localhost:8765"}, {"Host": "127.0.0.1"}, {"Host": "127.0.0.1:8000"},
    {"Host": "example.test:8765"}, {"Host": "127.1:8765"}, {"Host": "[::1]:8765"}, {"Host": "[127.0.0.1]:8765"},
    {"Sec-Fetch-Site": ""}, {"Sec-Fetch-Site": "none"}, {"Sec-Fetch-Site": "cross-site"},
    {"Sec-Fetch-Site": "same-site"}, {"Origin": "null"}, {"Origin": "http://127.0.0.1:8000"},
    {"Origin": "https://127.0.0.1:8765"}, {"Origin": f"{ORIGIN}/page"},
    {"X-Profile-Scope": ""}, {"X-Profile-Scope": "d" * 16}, {"X-Window-Preview": ""},
    {"X-Ouroboros-Telegram-MiniApp": "0"}, {"X-Ouroboros-Telegram-Gateway": "1"}, {"X-Telegram-Init-Data": "1"},
    {"Forwarded": "for=127.0.0.1"}, {"X-Forwarded-For": "127.0.0.1"}, {"X-Real-IP": "127.0.0.1"},
    {"Via": "proxy"}, {"X-Ouroboros-Link": ""}, {"X-Ouroboros-Invite": ""},
])
def test_refuses_non_owner_or_ambiguous_browser_context_before_ipc(cast, headers):
    _empty(_get(cast, headers={**HEADERS, **headers}), 403)
    assert not cast.ipc.authorizations and not cast.ipc.calls


def test_requires_raw_admission_positive_browser_evidence_and_single_headers(cast):
    _empty(_get(cast, peer="192.0.2.22"), 403)
    _empty(_get(cast, raw_admission=False), 403)
    _empty(_get(cast, method="HEAD"), 403)
    _empty(_get(cast, headers={k: v for k, v in HEADERS.items() if k != "Sec-Fetch-Site"}), 403)
    _empty(_get(cast, headers=[*HEADERS.items(), ("X-Profile-Scope", PROFILE)]), 403)
    assert not cast.ipc.authorizations and not cast.ipc.calls


@pytest.mark.parametrize("changes", [
    {"attempt": "-1"}, {"room": "9223372036854775808"}, {"after": "1.5"}, {"session": "b" * 31},
    {"session": "a" * 32}, {"room": "123"}, {"room": "0"}, {"attempt": "0"},
])
def test_rejects_malformed_or_unbound_request(cast, changes):
    _empty(_get(cast, params={**PARAMS, **changes}), 403)
    assert not cast.ipc.calls


def test_ticket_must_be_in_header_and_query_cannot_duplicate_a_binding(cast):
    _empty(_get(cast, headers={**HEADERS, "X-Window-Preview": "d" * 64}), 403)
    _empty(_get(cast, headers={**HEADERS, "X-Window-Preview": ""}, params={**PARAMS, "ticket": TICKET}), 403)
    _empty(_get(cast, params=[*PARAMS.items(), ("attempt", "2")]), 403)
    assert not cast.ipc.calls


def test_no_newer_frame_is_an_empty_204_and_can_name_only_the_same_sequence(cast):
    cast.ipc.reply = ({**PUBLIC, **PRIVATE, "image": False, "reason": "no_newer_frame"}, None)
    response = _get(cast, params={**PARAMS, "after": "3"})
    assert response.status_code == 204 and response.content == b""
    assert "content-length" not in response.headers
    assert response.headers["cache-control"] == "no-store"
    assert json.loads(response.headers["x-window-frame"]) == PUBLIC
    _empty(_get(cast, params={**PARAMS, "after": "4"}), 503)


def test_pointer_can_return_its_older_reference_frame_but_never_the_same_sequence(cast):
    point = {"x": 0.5, "y": 0, "label": "Exact older frame"}
    cast.ipc.reply = ({**PUBLIC, **PRIVATE, "point": point}, PNG)
    response = _get(cast, params={**PARAMS, "after": "4"})
    assert response.status_code == 200 and response.content == PNG
    assert json.loads(response.headers["x-window-frame"]) == {**PUBLIC, "point": point}
    _empty(_get(cast, params={**PARAMS, "after": "3"}), 503)
    cast.ipc.reply = ({**PUBLIC, **PRIVATE}, PNG)
    _empty(_get(cast, params={**PARAMS, "after": "4"}), 503)


@pytest.mark.parametrize(("changes", "png"), [
    ({"ok": False, "reason": "window is private"}, PNG),
    ({"image": False, "reason": "no_frame_yet"}, None),
    ({"image_width": 2}, PNG), ({"image_height": True}, PNG),
    ({"session_id": "a" * 32}, PNG), ({"seq": 0}, PNG),
    ({"frame_age_ms": float("nan")}, PNG),
    ({"point": {"x": 1, "y": 0, "label": "Outside"}}, PNG),
    ({}, b"unexpected bytes"), ({}, PNG[:24]), ({}, None),
])
def test_withheld_or_invalid_producer_replies_expose_no_diagnostics(cast, changes, png):
    cast.ipc.reply = ({**PUBLIC, **PRIVATE, **changes}, png)
    _empty(_get(cast), 503)


@pytest.mark.parametrize("stage", ["before", "during"])
@pytest.mark.parametrize("change", [
    "lost_queue", "slot", "pid", "dead", "unassigned", "attempt", "session", "room",
    "stop", "cancel", "pause", "finalize", "terminal", "panic", "restart",
])
def test_live_authority_is_required_on_both_sides_of_pull(cast, monkeypatch, stage, change):
    def withdraw():
        if change == "lost_queue":
            monkeypatch.setattr(queue, "OWNER_PID", -1)
        elif change == "slot":
            # A replacement before the request lacks this offer. During it, even a reused PID fails the slot proof.
            proc = SimpleNamespace(pid=501, is_alive=lambda: True) if stage == "before" else cast.proc
            workers.WORKERS[7] = workers.Worker(7, proc, None, busy_task_id=TASK)
        elif change == "pid":
            cast.proc.pid = 501
        elif change == "dead":
            cast.proc.is_alive = lambda: False
        elif change == "unassigned":
            cast.slot.busy_task_id = "different-work"
        elif change == "attempt":
            cast.running["attempt"] = 2
        elif change == "session":
            cast.ipc.session = ""
        elif change == "room":
            projects_registry.bind_task_to_project(cast.root, TASK, "synthetic-room", origin={"absent": "system"})
        elif change == "stop":
            cast.running["finalization_requested_at"] = 1
        elif change == "cancel":
            request_cancel(cast.root, TASK, reason="synthetic stop", source="web")
        elif change == "pause":
            install_fence(cast.root, TASK, request_id="synthetic-pause")
        elif change == "finalize":
            write_task_result(cast.root, TASK, "running", root_phase_checkpoint={"post_task_synthesis": "running"})
        elif change == "terminal":
            write_task_result(cast.root, TASK, "completed")
        elif change == "panic":
            monkeypatch.setattr(server_control, "_restart_stop_requested", True)
        elif change == "restart":
            event = threading.Event()
            event.set()
            monkeypatch.setattr(server_process, "_restart_requested", event)

    if stage == "before":
        withdraw()
    else:
        pull = cast.ipc.pull

        def lose_authority(*args):
            reply = pull(*args)
            withdraw()
            return reply

        cast.ipc.pull = lose_authority
    _empty(_get(cast), 409)
    assert len(cast.ipc.calls) == int(stage == "during")


@pytest.mark.parametrize("changes", [
    {"parent_task_id": "other"}, {"delegation_role": "subagent"}, {"root_task_id": "other"},
    {"_presence_turn": True}, {"metadata": {"presence_event_identity": {"source": "synthetic"}}},
    {"type": "review"}, {"type": "deep_self_review"}, {"chat_id": True}, {"chat_id": 0},
])
def test_a_child_presence_or_review_cannot_borrow_the_live_owner_route(cast, changes):
    cast.task.update(changes)
    _empty(_get(cast), 409)
    assert not cast.ipc.calls


def test_retry_root_is_governed_by_the_logical_roots_cancel(cast):
    logical = "earlier-root"
    cast.task.update(root_task_id=logical, delegation_role="root", original_task_id=logical, timeout_retry_from=logical)
    write_task_result(cast.root, logical, "running", type="task", root_task_id=logical)
    assert _get(cast).status_code == 200
    request_cancel(cast.root, logical, reason="synthetic root stop", source="web", scope="cascade")
    _empty(_get(cast), 409)
    assert len(cast.ipc.calls) == 1


def test_durable_pausing_of_physical_attempt_zero_withholds_the_frame(cast):
    cast.task.pop("_attempt")
    cast.task["_execution_owner"] = execution_owner_record(cast.root, cast.task, "direct")
    write_task_result(cast.root, TASK, "running", budget_pause={
        "state": "pausing", "task_attempt": 0, "task_id": TASK, "root_task_id": TASK,
    })
    _empty(_get(cast, params={**PARAMS, "attempt": "0"}), 409)
    assert not cast.ipc.calls


def test_unreadable_room_binding_withholds_the_frame(cast):
    from tests._bindings import break_bindings

    break_bindings(cast.root)
    _empty(_get(cast), 503)
    assert not cast.ipc.calls


def test_pull_failure_is_temporary_and_a_revoked_ticket_cannot_return_prepared_bytes(cast):
    def unavailable(*_args):
        raise OSError("/private/synthetic/trace")

    cast.ipc.pull = unavailable
    _empty(_get(cast), 503)

    def revoke(*_args):
        cast.ipc.authorized = lambda *_: False
        return cast.ipc.reply

    cast.ipc.pull = revoke
    _empty(_get(cast), 403)


def test_slow_cancelled_viewer_keeps_single_flight_until_sync_pull_finishes(cast):
    entered, release = threading.Event(), threading.Event()
    original = cast.ipc.pull

    def blocked(*args):
        entered.set()
        assert release.wait(5), "test did not release the synthetic pull"
        return original(*args)

    async def check():
        cast.ipc.pull = blocked
        transport = httpx.ASGITransport(app=cast.served, client=("127.0.0.1", 45000))
        async with httpx.AsyncClient(transport=transport, base_url=ORIGIN) as client:
            async def frame():
                return await client.get(PATH, params=PARAMS, headers=HEADERS)

            viewer = asyncio.create_task(frame())
            try:
                assert await asyncio.to_thread(entered.wait, 3)
                assert (await asyncio.wait_for(client.get("/api/health"), 2)).status_code == 200
                viewer.cancel()
                for _ in range(2):
                    _empty(await asyncio.wait_for(frame(), 2), 503)
                assert not viewer.done() and not cast.ipc.calls
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(viewer, 3)
            assert (await asyncio.wait_for(frame(), 3)).status_code == 200
            assert len(cast.ipc.calls) == 2

    asyncio.run(check())


def test_a_busy_queue_refuses_immediately_without_entering_ipc(cast):
    # TestClient uses a different thread, so this supervisor lock is held for both of its readers.
    with queue._queue_lock:
        _empty(_get(cast), 503)
    assert not cast.ipc.calls


def test_slow_response_delivery_does_not_hold_a_finished_pull(cast):
    async def check():
        body_waiting, release = asyncio.Event(), asyncio.Event()

        async def slow_client(scope, receive, send):
            async def slow_send(message):
                if message["type"] == "http.response.body":
                    body_waiting.set()
                    await release.wait()
                await send(message)

            await cast.served(scope, receive, slow_send)

        def transport(app):
            return httpx.ASGITransport(app=app, client=("127.0.0.1", 45000))

        async with (httpx.AsyncClient(transport=transport(slow_client), base_url=ORIGIN) as slow,
                    httpx.AsyncClient(transport=transport(cast.served), base_url=ORIGIN) as fast):
            viewer = asyncio.create_task(slow.get(PATH, params=PARAMS, headers=HEADERS))
            try:
                await asyncio.wait_for(body_waiting.wait(), 3)
                response = await asyncio.wait_for(fast.get(PATH, params=PARAMS, headers=HEADERS), 3)
                assert response.status_code == 200 and len(cast.ipc.calls) == 2
            finally:
                release.set()
                assert (await asyncio.wait_for(viewer, 3)).status_code == 200

    asyncio.run(check())
