"""Terminal transport at its own socket and the gateway's selected HTTP handlers; no server lifespan or workers."""
from __future__ import annotations

import asyncio
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from ouroboros import cli_interactive_wire as wire
from ouroboros import cli_local_http
from ouroboros import cli_work_controls
from ouroboros.cli import ConnectionCLIError
from tests._terminal_gateway import Gateway as Stub


class ProducerGateway(Stub):
    """Mount individual real handlers on the task's stand-in, not the app or its startup."""

    async def _http(self, request):
        from ouroboros.gateway import files, state, tasks

        path = request.url.path
        if path == "/api/health":
            done = threading.Event()
            done.set()
            request.app.state.supervisor_init_done_event = done
            return await state.api_health(request)
        if path == "/api/chat/upload":
            return await files.api_chat_upload(request)
        if path.endswith("/resume"):
            return await tasks.api_task_resume(request)
        return await super()._http(request)


def _bind(stub, monkeypatch):
    from ouroboros import platform_layer, server_process

    record = {"pid": os.getpid(), "host": "127.0.0.1", "port": urlsplit(stub.url).port}
    if platform_layer.IS_WINDOWS:
        record["fingerprint"] = {"creation_time": server_process._windows_service_creation_time(os.getpid())}
    monkeypatch.setattr(cli_local_http, "main_binding", lambda: record)
    return record


def test_local_and_explicit_resume_keep_the_gateway_status_body_and_refusal(monkeypatch):
    from ouroboros.gateway.work_status import controls_for
    from supervisor import queue

    current = {"task_id": "paused-work", "activity": "paused", "resumable": True}
    work = {"work_id": "work:paused-work", "episode": current,
            "controls": controls_for(current, {"phase": "budget_paused"})}
    (resume,) = (control for control in cli_work_controls.controls(work) if control.action == "resume")
    (target,) = resume.targets
    path, body = resume.request(target, "press")
    assert (path, body) == ("/api/tasks/paused-work/resume", {})
    cases = ((409, {"error": "checkpoint_lost", "message": "Saved point is unavailable."}),
             (503, {"error": "monetary_authority_unavailable", "message": "Billing read is unavailable."}),
             (503, {}), (200, {"ok": True, "held": True}))
    requests = []

    def resume_attempt(task_id):
        requests.append(task_id)
        return cases[(len(requests) - 1) % len(cases)][1]

    monkeypatch.setattr(queue, "resume_budget_paused_task", resume_attempt)

    async def check(url, local):
        async with wire.Gateway(url, local=local) as gateway:
            for status, result in cases:
                if status == 200:
                    assert await gateway.call("POST", path, body) == result
                    continue
                with pytest.raises(wire.WireError) as refusal:
                    await gateway.call("POST", path, body)
                assert refusal.value.status == status
                expected = {**result, "task_id": "paused-work"}
                if not result:
                    expected.update(error="resume_outcome_unknown", reason_code="resume_outcome_unknown")
                if result.get("error") == "monetary_authority_unavailable":
                    expected["resume_refused"] = True
                assert refusal.value.payload == expected
                assert str(refusal.value) == expected.get("message", expected["error"])

    with ProducerGateway() as stub:
        _bind(stub, monkeypatch)
        for local in (False, True):
            asyncio.run(check(stub.url, local))
    assert requests == ["paused-work"] * (2 * len(cases))


def test_local_multipart_uses_the_checked_connection_and_publishes_only_the_attachment_ref(tmp_path, monkeypatch):
    from ouroboros import chat_uploads
    from ouroboros.gateway import ws

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(ws, "DATA_DIR", tmp_path)
    source = tmp_path / "résumé.txt"
    content = b"numbered receipt\n" * 9600  # several encoder chunks, even without HTTP chunked framing
    source.write_bytes(content)
    seen = []
    verify = cli_local_http.check_accepted

    def check_peer(sock, record):
        verify(sock, record)
        seen.append(sock.getpeername())
        if len(seen) == 2:
            raise ConnectionCLIError("checked peer changed")

    monkeypatch.setattr(cli_local_http, "check_accepted", check_peer)

    async def check(stub):
        async with wire.Gateway(stub.url, local=True) as gateway:
            receipt = await gateway.upload(source, lambda: True)
            item = receipt.attachment
            assert item == {"filename": item["filename"], "display_name": source.name, "mime": "text/plain"}
            (spec,) = ws._chat_attachment_uploads([item])
            (view,) = chat_uploads.attachment_views(chat_uploads.refs_for_frame([item], tmp_path), tmp_path)
            assert spec == {"path": str(tmp_path / "uploads" / item["filename"]),
                            "label": source.name, "mime": "text/plain"}
            assert view["available"] is True and view["size"] == len(content)
            download = urlsplit(view["url"])
            assert download.path == "/api/files/download"
            assert parse_qs(download.query) == {"upload": [item["filename"]]}
            assert (tmp_path / "uploads" / item["filename"]).read_bytes() == content
            with pytest.raises(wire.WireError, match="checked peer changed"):
                await gateway.upload(source, lambda: True)

    with ProducerGateway() as stub:
        record = _bind(stub, monkeypatch)
        asyncio.run(check(stub))
    assert seen == [("127.0.0.1", record["port"])] * 2
    assert len(list((tmp_path / "uploads").iterdir())) == 1


def test_local_reads_recheck_binding_and_health_liveness_is_not_dialogue_ready(monkeypatch):
    from ouroboros import server_liveness

    boot = server_liveness.BootDocument()
    boot.serving()
    boot.steps_done()
    monkeypatch.setattr(server_liveness, "BOOT", boot)

    async def check(stub, record):
        async with wire.Gateway(stub.url, local=True) as gateway:
            unopened = await gateway.call("GET", "/api/health")
            wire.assert_health(unopened)
            assert unopened["boot"]["phase"] == "ready" and unopened["boot"]["dialogue_ready"] is False
            boot.dialogue_ready()
            assert (await gateway.call("GET", "/api/health"))["boot"]["dialogue_ready"] is True
            boot.fail("synthetic boot error")
            failed = await gateway.call("GET", "/api/health")
            with pytest.raises(wire.WireError, match="synthetic boot error"):
                wire.assert_health(failed)
            record["port"] = 1  # the selected address is no longer the recorded server
            with pytest.raises(wire.WireError, match="no longer owns"):
                await gateway.call("GET", "/api/state")

    with ProducerGateway() as stub:
        asyncio.run(check(stub, _bind(stub, monkeypatch)))
    assert stub.requests == []  # the stale GET didn't reach the old listener


def test_history_keeps_opaque_cursors_and_reads_the_real_409_shape(tmp_path, monkeypatch):
    from ouroboros.gateway import history_reader
    from ouroboros.gateway.history_paging import HistoryCursorError
    from ouroboros.gateway.history_response import make_history_endpoint

    cursor = "opaque+/="
    observed = []

    def build(_root, thread, n_human, n_progress, supplied, _around, _profile):
        observed.append((thread, n_human, n_progress, supplied))
        raise HistoryCursorError("history_delta_reset", detail="task_settled")

    async def read_inline(_root, _selectors, inline, **_kwargs):
        return inline()

    monkeypatch.setattr(history_reader.reader, "read", read_inline)
    handler = make_history_endpoint(tmp_path, build, (150, 1500), (60, 600))

    class HistoryGateway(Stub):
        async def _http(self, request):
            return await handler(request)

    async def check(stub):
        async with wire.Gateway(stub.url, local=True) as gateway:
            path = wire.history_path(42, cursor=cursor, reason="reconnect")
            with pytest.raises(wire.WireError) as refusal:
                await gateway.call("GET", path)
            assert refusal.value.status == 409
            assert refusal.value.payload == {"messages": [], "error": "history_delta_reset",
                                             "reason_code": "history_delta_reset", "detail": "task_settled",
                                             "next_cursor": cursor, "has_more": True,
                                             "window": {"complete": False, "truncated_by": ["history_delta_reset"]}}

    with HistoryGateway() as stub:
        _bind(stub, monkeypatch)
        asyncio.run(check(stub))
    assert observed == [(42, 15, 12, cursor)]
    older = parse_qs(urlsplit(wire.history_path(42, cursor=cursor, older=True)).query)
    assert older["cursor"] == [cursor] and older["mode"] == ["older"]


def test_attached_panic_does_not_recheck_binding_or_wait_for_history(monkeypatch):
    async def check(stub, record):
        async with wire.Gateway(stub.url, local=True) as gateway, gateway.socket() as ws:
            assert json.loads(await ws.recv())["profile_scope"] == stub.profile
            blocked = asyncio.create_task(gateway.call("GET", wire.history_path(1)))
            try:
                await asyncio.to_thread(stub.wait_for, lambda: len(stub.requests) == 1)
                record["port"] = 1  # the attached socket, not a successor HTTP connection, owns the send
                assert await asyncio.wait_for(gateway.panic(ws), 2) is None
                assert json.loads(await asyncio.wait_for(ws.recv(), 2)) == stub.panic_receipt
                assert not blocked.done()
            finally:
                stub.history_release.set()
                await blocked

    with Stub() as stub:
        stub.history_release.clear()
        asyncio.run(check(stub, _bind(stub, monkeypatch)))
    assert stub.frames == [{"type": "command", "cmd": "/panic", "client_surface": wire.SURFACE}]
    assert [method for method, _, _ in stub.requests] == ["GET"]


def test_panic_without_socket_uses_only_local_http_outside_ordinary_worker_queue(monkeypatch):
    async def check(stub):
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=1))
        free = threading.Event()
        occupied = loop.run_in_executor(None, free.wait)
        try:
            assert await asyncio.wait_for(wire.Gateway(stub.url, local=True).panic(None), 2) is True
            with pytest.raises(wire.WireError, match="No connection"):
                await wire.Gateway(stub.url).panic(None)
        finally:
            free.set()
            await occupied

    with Stub() as stub:
        _bind(stub, monkeypatch)
        stub.replies["POST", "/api/command"] = (200, {"status": "ok", "persisted": True})
        asyncio.run(check(stub))
    assert stub.requests == [("POST", "/api/command", {"cmd": "/panic", "client_surface": wire.SURFACE})]
    assert stub.frames == []


def test_panic_never_queues_behind_buffered_socket_bytes():
    from websockets.protocol import State

    ws = SimpleNamespace(state=State.OPEN, transport=SimpleNamespace(get_write_buffer_size=lambda: 128))
    with pytest.raises(wire.WireError, match="cannot send Panic"):
        asyncio.run(wire.Gateway("http://127.0.0.1:1", local=True).panic(ws))
    # ws has no send, and there is no checked local binding: neither transport may be tried.


def test_explicit_websocket_does_not_follow_redirects_or_look_up_a_proxy(monkeypatch):
    from websockets.asyncio import client
    from websockets.asyncio.server import serve
    from websockets.exceptions import InvalidStatus

    requests = []

    def redirect(connection, request):
        requests.append(request.path)
        response = connection.respond(HTTPStatus.TEMPORARY_REDIRECT, "redirect")
        response.headers["Location"] = "/other"
        return response

    def proxy(*_args):
        pytest.fail("explicit WebSocket must not consult the environment's proxies")

    monkeypatch.setattr(client, "get_proxy", proxy)

    async def unexpected_ws(_ws):
        pytest.fail("redirect must not establish a socket")

    async def check():
        async with serve(unexpected_ws, "127.0.0.1", 0, process_request=redirect) as server:
            port = server.sockets[0].getsockname()[1]
            with pytest.raises(InvalidStatus) as refusal:
                async with wire.Gateway(f"http://127.0.0.1:{port}").socket():
                    pytest.fail("unexpected socket")
            assert refusal.value.response.status_code == 307

    asyncio.run(check())
    assert requests == ["/ws"]
