"""Shared emergency acceptance, with synchronous stand-ins and no native stop."""
import threading
from types import SimpleNamespace

import pytest

from ouroboros import server_control


@pytest.fixture
def emergency(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr("ouroboros.config.resolve_data_dir", lambda: tmp_path)
    monkeypatch.setattr("ouroboros.panic_source.record_source",
                        lambda root, **evidence: calls.append(("source", evidence)))
    monkeypatch.setattr(threading, "Thread",
                        lambda *, target, **kw: SimpleNamespace(start=target))
    panic = server_control.PanicIngress(lambda: calls.append("bridge stop"))
    panic._owner = [True, (17, 23)]  # a previously positively observed binding
    return SimpleNamespace(panic=panic), calls


def test_bridge_acceptance_keeps_transport_evidence_and_never_uses_startup(emergency):
    bridge, calls = emergency
    evidence = {"ingress": "telegram", "owner_surface": "unknown", "skill_name": "telegram"}
    assert server_control.request_panic(bridge, "/panic now", source="skill:telegram", user_id=17, chat_id=23,
                                       evidence=evidence, startup_owner_command=lambda *a, **kw: pytest.fail("fallback"))
    assert calls == ["bridge stop", ("source", evidence)]  # the stop starts before its evidence (#5015)


@pytest.mark.parametrize("pair", [(0, 0), (99, 23), (17, 99)])
def test_non_owner_never_acquires_startup_stop_authority(emergency, pair):
    bridge, calls = emergency
    assert not server_control.request_panic(bridge, "/panic", source="skill:telegram",
        user_id=pair[0], chat_id=pair[1], startup_owner_command=lambda *a, **kw: pytest.fail("non-owner fallback"))
    assert calls == [] and not server_control._restart_stop_requested


@pytest.mark.parametrize("text,accepted", [("/panic", True), ("/panic now", True), ("/panic-report.txt", False)])
def test_web_startup_reads_panic_as_every_door_does(emergency, monkeypatch, text, accepted):
    """Before a bridge exists the server's own startup callback stops, by the same whole word."""
    import server

    _, calls = emergency
    evidence = {"ingress": "web_ui_ws", "owner_surface": "unknown"}
    monkeypatch.setattr(server, "_execute_panic_stop", lambda *_args: calls.append("startup stop"))

    def startup(command, **kwargs):
        assert kwargs == {"send_kwargs": {"broadcast": False}, "data_dir": None}  # the door's folder (#5015)
        return server._startup_owner_command(command, **kwargs)

    assert server_control.request_panic(None, text, startup_owner_command=startup, evidence=evidence) is accepted
    assert calls == (["startup stop", ("source", evidence)] if accepted else [])
    assert server_control._restart_stop_requested is accepted


_BOUND = {"initialization_id": "i", "owner_external_id": 17, "owner_external_chat_id": 23}


@pytest.mark.parametrize("saved,sender,stops", [
    (_BOUND, (17, 23), True), (_BOUND, (99, 23), False), (_BOUND, (0, 0), False),
    ({**_BOUND, "owner_external_id": None, "owner_external_chat_id": None}, (17, 23), True),  # a slot seen free
    (OSError("state unreadable"), (17, 23), None)])
@pytest.mark.parametrize("chat_open", [False, True])
def test_a_phones_panic_is_decided_by_the_owner_known_now(tmp_path, monkeypatch, saved, sender, stops, chat_open):
    """The Host Service serves before the chat bridge exists, and the owner's Panic stops at once there too. A sender
    who is not the owner is refused. While who the owner is cannot be read, the answer is ``not_accepted`` at both
    doors, so the phone asks again; before the chat opens other words wait the same way."""
    from starlette.testclient import TestClient

    from ouroboros.gateway.host_service import create_host_service_app
    from tests._host_service_shared import _seed_token

    def read_state(_root):
        if isinstance(saved, Exception):
            raise saved
        return SimpleNamespace(projection=lambda: dict(saved))

    def no_chat_yet():
        raise RuntimeError("message bridge is not initialized")

    stopped = threading.Event()
    door = server_control.PanicIngress(stopped.set, tmp_path)
    if not isinstance(saved, Exception):
        door.observe_owner(saved)
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    monkeypatch.setattr("ouroboros.panic_source.record_source", lambda *_a, **_k: None)
    monkeypatch.setattr("supervisor.state.read_state", read_state)
    _seed_token(tmp_path, skill="telegram", permissions=["inject_chat"], bundled=True)
    app = create_host_service_app(tmp_path, bridge_getter=(lambda: SimpleNamespace(panic=door)) if chat_open else no_chat_yet)
    app.state.startup_owner_command = lambda text, **_kwargs: stopped.set  # the server's own door, an inert stop
    with TestClient(app) as client:
        def say(text):
            answer = client.post("/chat/inject", headers={"X-Skill-Token": "token"},
                                 json={"text": text, "user_id": sender[0], "chat_id": sender[1], "client_message_id": text})
            return answer.status_code, answer.json().get("code")

        assert chat_open or say("words") == (503, "not_accepted")
        assert say("/panic") == {True: (202, None), False: (503, None), None: (503, "not_accepted")}[stops]
    assert stopped.wait(5) if stops else not stopped.is_set()
    assert server_control._restart_stop_requested is bool(stops)
