"""Live authenticated emergency ingress, exclusively in disposable subprocesses."""
from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest



@pytest.mark.parametrize("surface", ["http", "http_unconfirmed", "ws", "ws_chat", "ws_unconfirmed", "external",
                                     "external_correlated", "external_unconfirmed"])
def test_panic_reaches_emergency_owner_with_stalled_normal_consumer(tmp_path, surface):
    from ouroboros.test_environment import isolated_environment
    from tests._shared import suite_python

    repo = pathlib.Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [suite_python(), "-m", "tests.test_panic_live_ingress", surface], cwd=repo,
        env=isolated_environment(tmp_path, repo), capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PANIC_INGRESS_OK" in result.stdout


@pytest.mark.parametrize("surface", ["http_unbound", "ws_unbound", "ws_chat_unbound", "external_unbound"])
def test_panic_unavailable_never_enters_ordinary_admission(tmp_path, surface):
    from ouroboros.test_environment import isolated_environment
    from tests._shared import suite_python
    repo = pathlib.Path(__file__).resolve().parents[1]
    result = subprocess.run([suite_python(), "-m", "tests.test_panic_live_ingress", surface], cwd=repo,
                            env=isolated_environment(tmp_path, repo), capture_output=True, text=True, timeout=40)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PANIC_INGRESS_OK" in result.stdout


def test_a_press_loads_nothing_before_its_stop(tmp_path):
    """A self-edit can leave a module that no longer imports, the chat's own included, and a slow disk holds a load for
    minutes. All that a server which only started has not loaded is broken here, and every door still reaches the stop."""
    from ouroboros.test_environment import isolated_environment
    from tests._shared import suite_python

    repo = pathlib.Path(__file__).resolve().parents[1]
    result = subprocess.run([suite_python(), "-m", "tests.test_panic_live_ingress", "only_started"], cwd=repo,
                            env=isolated_environment(tmp_path, repo), capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "PANIC_INGRESS_OK" in result.stdout


def _only_started():
    import importlib.abc
    import threading

    from starlette.testclient import TestClient

    import server
    assert "supervisor.state" in sys.modules, "it comes with the server: the phone's door reads its owner by it"
    from ouroboros import config
    from ouroboros.gateway import host_service
    from supervisor import state
    from tests._host_service_shared import _seed_token

    class Broken(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.partition(".")[0] in ("ouroboros", "supervisor"):
                raise SyntaxError(f"fixture: {name} no longer imports")

    root, stops = pathlib.Path(config.DATA_DIR), threading.Semaphore(0)
    server._execute_panic_stop = lambda *_a: stops.release()  # an inert stop
    state.init(root)
    state.init_state()
    state.update_state(lambda st: st.update(owner_external_id=17, owner_external_chat_id=23))
    _seed_token(root, skill="telegram", permissions=["inject_chat"], bundled=True)
    phone = host_service.create_host_service_app(root)
    phone.state.startup_owner_command = server._startup_owner_command

    def inject(client, text):
        return client.post("/chat/inject", headers=token, json={"text": text, "user_id": 17, "chat_id": 23})

    token = {"X-Skill-Token": "token"}
    browser = TestClient(server.app)  # its own gate and routes, and none of its start
    with TestClient(phone) as bridge:
        assert bridge.get("/chat/operations/23:none", headers=token).status_code == 404  # a loaded skill has asked before
        assert "supervisor.message_bus" not in sys.modules, "the chat has not opened yet"
        sys.meta_path.insert(0, Broken())
        assert browser.post("/api/command", json={"cmd": "/panic"}).json() == {"status": "ok", "persisted": True}
        assert stops.acquire(timeout=10)
        with browser.websocket_connect("/ws") as socket:
            for frame in ({"type": "command", "cmd": "/panic"}, {"type": "chat", "content": "/panic now"}):
                socket.send_json(frame)
                assert socket.receive_json() == {"type": "panic_accepted", "persisted": True}
                assert stops.acquire(timeout=10)
        assert inject(bridge, "/panic").status_code == 202 and stops.acquire(timeout=10)
        assert inject(bridge, "words").json()["code"] == "not_accepted", "words wait for a chat that has not opened"
    print("PANIC_INGRESS_OK")


def _exercise(surface):
    import threading
    from types import SimpleNamespace

    from starlette.applications import Starlette
    from starlette.routing import Route, WebSocketRoute
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    import server
    from ouroboros import config, server_auth, server_control
    from ouroboros.gateway import control, host_service, ws
    from supervisor import message_bus, state
    from tests.test_host_service_api import _seed_token

    root = pathlib.Path(config.DATA_DIR)
    state.init(root)
    state.init_state()
    known = state.update_state(lambda st: st.update(owner_external_id=17, owner_external_chat_id=23))
    bridge = message_bus.LocalChatBridge()
    bridge.panic = server_control.PanicIngress(server._startup_owner_command("/panic"))
    if surface.endswith("unbound"):
        bridge.panic = server_control.PanicIngress()
    bridge.panic.observe_owner(known)
    message_bus.init(drive_root=root, chat_bridge=bridge)
    # No thread drains the inbox. Ordinary consumer and state/chat writes cannot
    # help the emergency path; mark the supervisor live to cover startup routing.
    server._supervisor_thread = SimpleNamespace(is_alive=lambda: True)
    request_made, completed, written = threading.Event(), threading.Event(), threading.Event()
    mp = pytest.MonkeyPatch()
    prior_threads = set(threading.enumerate())

    def acknowledged(socket):
        for _ in range(10):
            frame = socket.receive_json()
            if frame.get("type") == "panic_accepted":
                assert frame.get("persisted") is True, frame  # a page trusts only a frame that says it saved
                assert written.is_set(), "acknowledged before its stop was saved for the next start (#5015)"
                return
        raise AssertionError("missing immediate Panic acceptance")

    def save_input(*_a):
        request_made.wait(1)
        if surface.endswith("_unconfirmed"):
            raise OSError("fixture: the saved input cannot be written")
        written.set()

    def unconfirmed(response, **shape):
        # The stop runs and nothing says it was refused; it says the saved stop is unconfirmed (#5015).
        from ouroboros.server_control import PANIC_UNCONFIRMED
        assert response.status_code == 503, response.text
        assert response.json() == {**shape, "error": PANIC_UNCONFIRMED, "code": "panic_unconfirmed"}
        assert not written.is_set()

    def forbidden(*_a, **_k):
        raise AssertionError("emergency request reached ordinary state/chat I/O")

    def request_only(**kwargs):
        if kwargs.get("request_only"):
            request_made.set()
        return []

    from ouroboros.startup_historical_audit import audit
    mp.setattr(audit, "stop", lambda: None)
    mp.setattr("ouroboros.local_model.get_manager", lambda **_kw: None)
    mp.setattr("ouroboros.claudexor_daemon.get_owned_daemon", lambda **_kw: None)
    mp.setattr("ouroboros.tools.shell_process.kill_all_tracked_subprocesses", request_only)
    mp.setattr("ouroboros.workspace_executor.kill_all_foreground", lambda *_a, **_k: [])
    mp.setattr("ouroboros.tools.services.kill_all_services", lambda *_a, **_k: [])
    mp.setattr("ouroboros.extension_companion.panic_kill_all", lambda **_kw: [])
    mp.setattr("multiprocessing.active_children", lambda: [])
    mp.setattr(server_control, "_persist_panic_controls", lambda *_a: None)
    mp.setattr(server_control, "_record_unconfirmed_daemon_stop", lambda *_a: None)
    mp.setattr(server_control, "_write_panic_flag", save_input)
    mp.setattr(server_control.os, "_exit", lambda *_a: completed.set())
    mp.setattr(state, "load_state", forbidden)
    mp.setattr(state, "init", forbidden)
    mp.setattr(message_bus, "log_chat", forbidden)
    mp.setattr(host_service, "_accepted_inbound", forbidden)
    try:
        if surface.startswith("external"):
            _seed_token(root, permissions=["inject_chat"])
            app = host_service.create_host_service_app(root, bridge_getter=lambda: bridge)
            with TestClient(app) as client:
                payload = {"text": "/panic", "user_id": 17, "chat_id": 23}
                if surface.endswith("correlated"):
                    payload["client_message_id"] = "panic-correlated"
                assert client.post("/chat/inject", json=payload).status_code == 403
                assert not server_control._restart_stop_requested
                for user, chat in [(0, 0), (99, 23), (17, 99)]:
                    response = client.post("/chat/inject", headers={"X-Skill-Token": "token"},
                                           json={"text": "/panic", "user_id": user, "chat_id": chat})
                    assert response.status_code == 503, response.text
                    assert not request_made.is_set()
                    assert not server_control._restart_stop_requested
                response = client.post("/chat/inject", headers={"X-Skill-Token": "token"}, json=payload)
                if surface.endswith("unbound"):
                    assert response.status_code == 503
                    assert not request_made.is_set() and not bridge.get_updates(0, timeout=0)
                    assert not server_control._restart_stop_requested
                    print("PANIC_INGRESS_OK", surface)
                    return
                if surface.endswith("_unconfirmed"):
                    unconfirmed(response, ok=False)  # never not_accepted: a skill resends only those
                else:
                    assert response.status_code == 202 and written.is_set()
        else:
            mp.setattr(server_auth, "get_configured_network_password", lambda: "test-only-password")
            app = server_auth.NetworkAuthGate(Starlette(routes=[
                Route("/api/command", control.api_command, methods=["POST"]), WebSocketRoute("/ws", ws.ws_endpoint)]))
            with TestClient(app) as client:
                assert client.post("/api/command", json={"cmd": "/panic"}).status_code == 401
                with pytest.raises(WebSocketDisconnect):
                    with client.websocket_connect("/ws"):
                        pass
                assert not request_made.is_set()
                assert not server_control._restart_stop_requested
                headers = {"Authorization": "Bearer test-only-password"}
                if surface.endswith("unbound"):
                    if surface.startswith("http"):
                        import time
                        control._RECENT_VISIBLE_COMMANDS["old-correlation"] = time.monotonic()
                        response = client.post("/api/command", headers=headers,
                                               json={"cmd": "/panic", "visible_task_id": "old-correlation"})
                        assert response.status_code == 503, response.text
                        from ouroboros.gateway.endpoint_index import HTTP_SHAPES
                        assert "503:ErrorResponse" in HTTP_SHAPES["POST /api/command"].responses
                        assert response.json()["error"] == "Panic emergency owner is unavailable."
                    else:
                        with client.websocket_connect("/ws", headers=headers) as socket:
                            frame = ({"type": "chat", "content": "/panic"} if surface.startswith("ws_chat")
                                     else {"type": "command", "cmd": "/panic"})
                            socket.send_json(frame)
                            for _ in range(10):
                                notice = socket.receive_json()
                                if (notice.get("type") == "log"
                                        and notice["data"].get("message") == "Panic emergency owner is unavailable."):
                                    from ouroboros.gateway.endpoint_index import WS_SHAPES
                                    assert WS_SHAPES[notice["type"]][1] == "LogOutbound"
                                    assert notice["data"]["level"] == "warning"
                                    break
                            else:
                                raise AssertionError("missing immediate Panic refusal")
                    assert not request_made.is_set() and not bridge.get_updates(0, timeout=0)
                    assert not server_control._restart_stop_requested
                    print("PANIC_INGRESS_OK", surface)
                    return
                if surface.startswith("http"):
                    response = client.post("/api/command", headers=headers, json={"cmd": "/panic"})
                    if surface == "http_unconfirmed":
                        unconfirmed(response)
                    else:  # its stop saved: the one success an Android host accepts (#5015 X6)
                        assert response.status_code == 200 and written.is_set()
                        assert response.json() == {"status": "ok", "persisted": True}
                elif surface == "ws_chat":
                    # The composer sends slash text as type=chat, not type=command.
                    # Keep an earlier acceptance on this authenticated socket held:
                    # typed Panic must reach the SAME emergency owner before it.
                    entered, release = threading.Event(), threading.Event()
                    original_send = bridge.ui_send

                    def held_send(text, **kwargs):
                        if text == "ordinary held chat":
                            entered.set()
                            assert release.wait(5), "held acceptance was never released"
                        return original_send(text, **kwargs)

                    bridge.ui_send = held_send
                    with client.websocket_connect("/ws", headers=headers) as socket:
                        try:
                            socket.send_json({"type": "chat", "content": "ordinary held chat"})
                            assert entered.wait(3)
                            socket.send_json({"type": "chat", "content": " /PaNiC ",
                                              "client_message_id": "typed-panic"})
                            assert request_made.wait(3), "typed Panic waited behind ordinary chat acceptance"
                            assert not release.is_set()
                            acknowledged(socket)
                        finally:
                            release.set()
                else:
                    with client.websocket_connect("/ws", headers=headers) as socket:
                        socket.send_json({"type": "command", "cmd": "/panic"})
                        assert request_made.wait(3), "live WS Panic remained in the ordinary inbox"
                        if surface == "ws_unconfirmed":
                            # Frames are answered in order: the next one's answer comes after the Panic's.
                            socket.send_json({"type": "command", "cmd": 7})
                            for _ in range(10):
                                frame = socket.receive_json()
                                assert frame.get("type") != "panic_accepted", "an unsaved stop was acknowledged"
                                if frame.get("type") == "log" and "schema rejected" in frame["data"]["message"]:
                                    break
                            else:
                                raise AssertionError("missing the later frame's answer")
                        else:
                            acknowledged(socket)
        assert request_made.wait(3), "live Panic remained in the ordinary inbox"
        assert completed.wait(5)
        # Other commands retain their ordinary routing.
        bridge.ui_send("/restart", broadcast=False)
        bridge.ui_send("/status", broadcast=False)
        queued = [item["message"]["text"] for item in bridge.get_updates(0, timeout=0)]
        assert queued[-2:] == ["/restart", "/status"]
        assert queued.count("/panic") == 0
        print("PANIC_INGRESS_OK", surface)
    finally:
        for thread in set(threading.enumerate()) - prior_threads:
            if thread.name.startswith("panic-"):
                thread.join(5)
                assert not thread.is_alive()
        mp.undo()


def test_pinned_owner_needs_positive_identity_and_reset_cannot_rebind():
    from ouroboros.server_control import PanicIngress
    from supervisor.state import STATE_READ_KEY

    door = PanicIngress()
    known = {"initialization_id": "i", "owner_external_id": 17, "owner_external_chat_id": 23}
    for invalid in ({}, {**known, "initialization_id": ""}, {**known, "owner_external_id": 0},
                    {**known, STATE_READ_KEY: {"quality": "unavailable"}}):
        door.observe_owner(invalid)
        assert door._owner[1] is None
    door.observe_owner(known)
    cell = door._owner
    door.observe_owner({STATE_READ_KEY: {"quality": "unavailable"}})
    assert door._owner[1] == (17, 23)
    door.invalidate_owner()
    cell[1] = (17, 23)  # even a late old reader can only publish into the retired cell
    door.observe_owner(known)
    assert door._owner == [False, None]


@pytest.mark.parametrize("source", ["web", "telegram"])
def test_accepted_panic_claims_termination_before_starting_callback(monkeypatch, source):
    import threading
    from types import SimpleNamespace

    from ouroboros import server_control

    started = []
    stop = lambda: pytest.fail("callback must remain unscheduled in this test")
    door = server_control.PanicIngress(stop)
    door.observe_owner({"initialization_id": "i", "owner_external_id": 17, "owner_external_chat_id": 23})

    def thread(*, target, name, daemon):
        assert name == "panic-ingress" and daemon is True

        def start():
            assert server_control._restart_stop_requested is True
            started.append(True)

        return SimpleNamespace(start=start)

    monkeypatch.setattr(threading, "Thread", thread)
    assert door.request(" /PaNiC ", source=source, user_id=17, chat_id=23)
    assert started == [True] and server_control._restart_stop_requested is True


@pytest.mark.parametrize("text,source,user_id,chat_id,owner,has_stop", [
    ("/restart", "web", 0, 0, "known", True),
    ("/status", "web", 0, 0, "known", True),
    ("/panic", "web", 0, 0, "known", False),
    ("/panic", "telegram", 99, 23, "known", True),
    ("/panic", "telegram", 17, 99, "known", True),
    ("/panic", "telegram", 17, 23, "unknown", True),
    ("/panic", "telegram", 17, 23, "reset", True),
])
def test_rejected_panic_does_not_claim_termination(monkeypatch, text, source, user_id, chat_id, owner, has_stop):
    import threading

    from ouroboros import server_control

    stop = lambda: pytest.fail("rejected request must not call the stop owner")
    door = server_control.PanicIngress(stop if has_stop else None)
    if owner != "unknown":
        door.observe_owner({"initialization_id": "i", "owner_external_id": 17, "owner_external_chat_id": 23})
    if owner == "reset":
        door.invalidate_owner()
    monkeypatch.setattr(threading, "Thread", lambda **_: pytest.fail("rejected request started a thread"))
    assert not door.request(text, source=source, user_id=user_id, chat_id=chat_id)
    assert server_control._restart_stop_requested is False


_FREE = {"initialization_id": "i", "owner_external_id": None, "owner_external_chat_id": None}
_BOUND = {"initialization_id": "i", "owner_external_id": 17, "owner_external_chat_id": 23}


@pytest.fixture
def free_door(monkeypatch, tmp_path):
    import threading
    from types import SimpleNamespace

    from ouroboros import server_control

    calls = []
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    monkeypatch.setattr("ouroboros.config.resolve_data_dir", lambda: tmp_path)
    monkeypatch.setattr("ouroboros.panic_source.record_source", lambda root, **evidence: None)
    monkeypatch.setattr(threading, "Thread", lambda *, target, **_: SimpleNamespace(start=target))
    return server_control.PanicIngress(lambda: calls.append("stop")), calls


def _unconfirmed(keys):
    from supervisor.state import STATE_READ_KEY
    return {**_FREE, STATE_READ_KEY: {"quality": "current", "unconfirmed": list(keys)}}


@pytest.mark.parametrize("observed,user_id,chat_id,accepted", [
    (_FREE, 17, 23, True),  # a slot observed free: the first private Panic stops, before anyone is bound
    (_FREE, 0, 0, False),  # no sender identity
    (_FREE, 17, -100123, False),  # a group chat is never an owner's private chat
    (None, 17, 23, None),  # never observed: unknown is not free, and no refusal of this sender either
    (None, 0, 0, False),
    ({**_FREE, "initialization_id": ""}, 17, 23, None),
    ({"initialization_id": "i", "owner_external_id": None}, 17, 23, None),  # one key missing is unknown
    (_unconfirmed(["owner_external_chat_id"]), 17, 23, None),  # a key a backup could not confirm is unknown
    ({**_FREE, "_recovery": {"unconfirmed": ["owner_external_id"]}}, 17, 23, None),
    (_BOUND, 17, 23, True),
    (_BOUND, 99, 23, False),  # a recorded pair still decides
])
def test_external_panic_by_observed_owner_slot(free_door, observed, user_id, chat_id, accepted):
    door, calls = free_door
    if observed is not None:
        door.observe_owner(observed)
    assert door.request("/panic", source="skill:telegram", user_id=user_id, chat_id=chat_id) is accepted
    assert calls == (["stop"] if accepted else [])


def test_a_free_slot_follows_the_ordinary_writer_and_reset_closes_it(free_door):
    door, calls = free_door
    door.observe_owner(_FREE)
    door.observe_owner(_BOUND)  # the ordinary writer publishes the pair it saved
    assert door._owner[1] == (17, 23)
    door.observe_owner(_FREE)  # a later stale read of the empty slot cannot unbind it
    assert door._owner[1] == (17, 23)
    assert not door.request("/panic", source="skill:telegram", user_id=5, chat_id=5)
    door.invalidate_owner()
    door.observe_owner(_FREE)
    assert not door.request("/panic", source="skill:telegram", user_id=17, chat_id=23)
    assert calls == []


@pytest.mark.parametrize("early", ["slow", "stuck", "failed", "failed_flush_held"])
def test_the_hard_exit_looks_at_the_name_within_the_old_bound(tmp_path, monkeypatch, early):
    """The exit waits for the name to hold Panic's input, never for its flush, within the old final write's
    bound from its own start. While the name does not hold it, the exit writes it again at once: beside an early
    write still running (slow, stuck) or in place of one that failed, so no early write holds it (#5015 R7)."""
    import os
    import threading
    import time

    from ouroboros import installation_stop, server_control

    release, second, calls = threading.Event(), threading.Event(), []
    real = installation_stop.write_panic_input

    class _Os:  # the flush held until the release below
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def fsync(fd):
            assert release.wait(5)
            os.fsync(fd)

    def early_write(root, placed=None):
        calls.append(root)
        if len(calls) == 1:
            if early.startswith("failed"):
                raise OSError("fixture: the early write fails")
            # Still running when the exit looks: it ends beside the exit's write (slow) or after the release (stuck).
            (second if early == "slow" else release).wait(5)
        else:
            second.set()
        real(root, placed)

    monkeypatch.setattr(server_control, "PANIC_INPUT_BOUND_SEC", 1.0)
    monkeypatch.setattr(installation_stop, "write_panic_input", early_write)
    if early == "failed_flush_held":
        monkeypatch.setattr(installation_stop, "os", _Os())
    try:
        server_control.publish_panic_input(tmp_path)
        started = time.monotonic()
        saved = server_control._panic_input_saved(tmp_path)
        elapsed = time.monotonic() - started
        held = server_control.panic_input_written(0.1, tmp_path)  # read while the release below is still owed
    finally:
        release.set()
    assert saved and elapsed < 0.9  # the exit's own write placed it: never the bound, never an early write's end
    assert not held or early != "failed_flush_held"  # a held flush is never reported written
    assert len(calls) == 2
    assert server_control.panic_input_written(5, tmp_path)  # what a later acknowledgement reads, flushed
    assert installation_stop.installation_panic(tmp_path)
    for thread in [thread for thread in threading.enumerate() if thread.name == "panic-input"]:
        thread.join(5)  # the early write the exit wrote beside ends here too


def test_an_acknowledgement_waits_for_the_flush_the_exit_does_not(tmp_path, monkeypatch):
    import os
    import threading
    import time

    from ouroboros import installation_stop, server_control

    entered, release = threading.Event(), threading.Event()

    class _Os:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def fsync(fd):
            entered.set()
            assert release.wait(5)
            os.fsync(fd)

    monkeypatch.setattr(installation_stop, "os", _Os())
    try:
        server_control.publish_panic_input(tmp_path)
        assert entered.wait(5)
        started = time.monotonic()
        assert server_control._panic_input_saved(tmp_path) and time.monotonic() - started < 1.0
        assert installation_stop.installation_panic(tmp_path)  # the next start reads it already
        assert not server_control.panic_input_written(0.1, tmp_path)
    finally:
        release.set()
    assert server_control.panic_input_written(5, tmp_path)


_BARRIERS = {"before_write": "BEFORE_WRITE", "after_write": "AFTER_WRITE", "after_confirm": "AFTER_CONFIRM",
             "after_ack": "AFTER_ACK", "flush_held": None}
_ANSWERS = {"before_write": ["ANSWER 503"], "after_write": ["ANSWER 503"], "after_confirm": [],
            "after_ack": ["ANSWER 200"], "flush_held": []}  # flush_held: its own check below


@pytest.mark.parametrize("barrier", list(_BARRIERS))
def test_a_panic_killed_at_its_barrier_leaves_what_it_acknowledged(tmp_path, monkeypatch, barrier):
    """A real authenticated POST /api/command in this test's own child, killed by its handle at a barrier; then
    the next start's restore and resume in this process. An acknowledged Panic survives; one killed after its write
    but before its flush does too, and so does one killed once its save was confirmed but before any answer left
    (``after_confirm``: the client saw no success); one killed before its write was never acknowledged (#5015).
    ``flush_held``: nothing
    kills it; its flush held for good, its own hard exit ends it with 99, never acknowledged, the input in place.
    Deterministic (W7): the writer stays at its barrier through the door's decision, and the parent kills only after
    the client printed the door's answer: unconfirmed (503) at a write or flush held for good. At ``after_ack`` and
    ``flush_held`` no byte is written before the door waits for it, so a door that answers before its save answers
    with nothing saved. A killed child's stop is held at its start, so nothing its exit writes races the barrier."""
    import threading

    from ouroboros.control_actor import mind_control
    from ouroboros.installation_stop import PANIC_RECEIPT, installation_panic, panic_input
    from ouroboros.presence_admission import assignment_hold
    from ouroboros.test_environment import isolated_environment
    from ouroboros.work_stop import current_stop
    from supervisor import worker_chat_lane
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._shared import suite_python
    from tests.test_model_sleep import _cold_park
    from tests.test_state_authority import _prior

    repo = pathlib.Path(__file__).resolve().parents[1]
    env = isolated_environment(tmp_path, repo)
    root = pathlib.Path(env["OUROBOROS_DATA_DIR"])
    q, state, workers = _install_queue(root, monkeypatch)
    state.save_state(_prior())
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 5.0)
    _cold_park(root, monkeypatch, workers, wake_after_sec=3600)
    assert q.persist_queue_snapshot(reason="before_panic")
    lines, reached = [], threading.Event()
    child = subprocess.Popen([suite_python(), "-m", "tests.test_panic_live_ingress", f"durable_{barrier}"], cwd=repo,
                             env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def read():
        for line in child.stdout:
            lines.append(line.strip())
            answered = any(seen.startswith("ANSWER") for seen in lines)
            if (answered or not _ANSWERS[barrier]) and _BARRIERS[barrier] in lines \
                    or "ANSWER 200" in lines and barrier != "after_ack":
                reached.set()  # its barrier and the door's answer, or an acknowledgement that must not come
        reached.set()  # the child ended

    reader = threading.Thread(target=read, name="fixture-child-output", daemon=True)
    reader.start()
    try:
        if _BARRIERS[barrier]:
            assert reached.wait(60), "\n".join(lines)
        else:
            assert child.wait(60) == 99, "\n".join(lines)  # its own Panic exit, the flush still held
    finally:
        child.kill()  # this test's own child, by its own handle (nothing once it was reaped)
        child.wait(10)
        reader.join(5)
    answers = [line for line in lines if line.startswith("ANSWER")]  # all read before the kill was decided
    if barrier == "flush_held":  # its own exit ends the door's wait; a 503 that came first acknowledges nothing either
        assert answers in ([], ["ANSWER 503"]), lines
    else:
        assert answers == _ANSWERS[barrier] and _BARRIERS[barrier] in lines, lines
    workers.PENDING.clear()
    assert q.restore_pending_from_snapshot() == 1
    identity = panic_input(root)
    worker_chat_lane.auto_resume_after_restart()
    after, sleeper = state.load_state(), current_stop(workers.PENDING[0])
    if barrier == "before_write":  # nothing was saved, and nothing said it was
        assert not identity and PANIC_RECEIPT not in after and after["bg_consciousness_enabled"] is True
        assert sleeper.get("release") != "owner" and assignment_hold(root) == ""
        return
    assert identity and after[PANIC_RECEIPT] == identity and not installation_panic(root)
    assert (root / "state/panic_stop.flag").read_bytes() == b""
    assert after["bg_consciousness_enabled"] is False and after["evolution_mode_enabled"] is False
    assert sleeper["release"] == "owner" and assignment_hold(root) == "panic"
    with mind_control("mind", "continue saved work"):
        assert q.resume_budget_paused_task("sleeper")["error"] == "panic_requires_owner_resume"


def _durable(barrier):
    """The child: one authenticated Panic over the real HTTP door, held at ``barrier`` until its parent kills it.
    The parent's saved state and queue stay as they are; no worker, engine or service is touched."""
    import os
    import threading
    from types import SimpleNamespace

    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    import server
    from ouroboros import config, installation_stop, server_auth, server_control, utils
    from ouroboros.gateway import control
    from supervisor import message_bus, state

    root = pathlib.Path(config.DATA_DIR)
    state.init(root)
    bridge = message_bus.LocalChatBridge()
    bridge.panic = server_control.PanicIngress(server._startup_owner_command("/panic"))
    message_bus.init(drive_root=root, chat_bridge=bridge)
    server._supervisor_thread = SimpleNamespace(is_alive=lambda: True)
    forever, deciding = threading.Event(), threading.Event()  # deciding: the door waits for the saved stop
    mp = pytest.MonkeyPatch()
    real_confirmed = server_control.panic_input_confirmed

    async def confirmed(*args, **kwargs):
        deciding.set()
        saved = await real_confirmed(*args, **kwargs)
        if saved and barrier == "after_confirm":
            held("AFTER_CONFIRM")  # the save confirmed, its answer not yet sent
        return saved

    def held(marker):
        print(marker, flush=True)
        forever.wait()

    real_write = utils.write_bytes_atomic

    def write(path, content, **kwargs):
        if barrier == "before_write" and pathlib.Path(path).name == "panic_stop.flag":
            held("BEFORE_WRITE")
        return real_write(path, content, **kwargs)

    class _Os:
        def __getattr__(self, name):
            return getattr(os, name)

        @staticmethod
        def open(path, flags, mode=0o777, **kwargs):  # the input's own new file, before any byte of it
            if pathlib.Path(path).name.startswith(".panic_stop.flag.tmp"):
                if barrier == "before_write":
                    held("BEFORE_WRITE")
                if barrier in ("after_confirm", "after_ack", "flush_held"):
                    deciding.wait()  # nothing saved before the door waits: one answering first answers unsaved
            return os.open(path, flags, mode, **kwargs)

        @staticmethod
        def fsync(fd):
            if barrier == "after_write":
                held("AFTER_WRITE")
            if barrier == "flush_held":
                forever.wait()
            os.fsync(fd)

    from ouroboros.startup_historical_audit import audit
    # A child its parent kills keeps its stop at the start, so the exit's own writes never race the barrier.
    mp.setattr(audit, "stop", (lambda: None) if barrier == "flush_held" else forever.wait)
    mp.setattr("ouroboros.local_model.get_manager", lambda **_kw: None)
    mp.setattr("ouroboros.claudexor_daemon.get_owned_daemon", lambda **_kw: None)
    mp.setattr("ouroboros.tools.shell_process.kill_all_tracked_subprocesses", lambda **_kw: [])
    mp.setattr("ouroboros.workspace_executor.kill_all_foreground", lambda *_a, **_k: [])
    mp.setattr("ouroboros.tools.services.kill_all_services", lambda *_a, **_k: [])
    mp.setattr("ouroboros.extension_companion.panic_kill_all", lambda **_kw: [])
    mp.setattr("multiprocessing.active_children", lambda: [])
    mp.setattr("ouroboros.process_scope.panic_scope_census", lambda *_a, **_k: None)
    mp.setattr("ouroboros.process_custody.stop_ledgered_processes", lambda *_a, **_k: [])
    mp.setattr(server_control, "_persist_panic_controls", lambda *_a: None)  # the dying generation saves no controls
    mp.setattr(server_control, "_record_unconfirmed_daemon_stop", lambda *_a: None)
    if barrier != "flush_held":  # there the real hard exit ends this child
        mp.setattr(server_control.os, "_exit", lambda *_a: forever.wait())
    mp.setattr(utils, "write_bytes_atomic", write)
    mp.setattr(installation_stop, "os", _Os())
    mp.setattr(server_control, "panic_input_confirmed", confirmed)
    mp.setattr(server_auth, "get_configured_network_password", lambda: "test-only-password")
    app = server_auth.NetworkAuthGate(Starlette(routes=[Route("/api/command", control.api_command, methods=["POST"])]))
    with TestClient(app) as client:
        response = client.post("/api/command", headers={"Authorization": "Bearer test-only-password"},
                               json={"cmd": "/panic"})
        print("ANSWER", response.status_code, flush=True)
        if barrier == "after_ack":
            held("AFTER_ACK")
        forever.wait()


if __name__ == "__main__":
    if sys.argv[1].startswith("durable_"):
        _durable(sys.argv[1].removeprefix("durable_"))
    elif sys.argv[1] == "only_started":
        _only_started()
    else:
        _exercise(sys.argv[1])
