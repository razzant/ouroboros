"""Ordinary peer Pause holds letters and new work, not a confirmed link's channel holder."""

import os
import pathlib
import socket
import tempfile
import time
from types import SimpleNamespace

import httpx
import pytest
from starlette.testclient import TestClient

from ouroboros import (
    delegate_custody, peer_channel, peer_channel_queue, peer_door, peer_link_store, peer_links, peer_ssh,
    peer_ssh_manager, peer_win_endpoint, place_projection, places,
)
from ouroboros.gateway import tasks
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.gateways.peer import PeerGateway
from ouroboros.install_identity import acting_as
from ouroboros.peer_ssh_exec import (
    STATE_UP,
    PeerSshSession,
)
from ouroboros.task_results import write_task_result
from tests._peer_letters_shared import introduce, letter, ready_queue


@pytest.mark.parametrize("end", ["disconnect", "revoke", "panic", "quit"])
def test_pause_keeps_the_same_holder_for_stop_only(tmp_path, monkeypatch, end):
    pair = introduce(tmp_path, monkeypatch)
    socket_witness = tmp_path / "channel-observation"
    socket_witness.touch()  # Never a listening socket: all HTTP below runs in ASGI TestClient.
    door_status = {"listening": True, "registered": True}
    monkeypatch.setattr(peer_channel, "door_status", lambda _: door_status)
    monkeypatch.setattr(peer_ssh_manager, "_door_ready_for_holder", lambda root, _row=None: root == pair.root_a)
    monkeypatch.setattr(peer_ssh_manager, "_wake_server_for_reconcile", lambda *_: None)
    monkeypatch.setattr(peer_channel_queue, "note_verified_exchange", lambda *_: None)
    monkeypatch.setattr(peer_channel, "channel_socket_for_link", lambda _: socket_witness)
    # On Windows the opener's end is its ssh.exe descriptor, present exactly while the same witness is.
    monkeypatch.setattr(peer_win_endpoint, "live_endpoint",
                        lambda _root, _id: socket_witness if socket_witness.exists() else None)
    monkeypatch.setattr(peer_channel, "verify_channel_socket", lambda *_a, **_k: None)  # no socket lstat in this double
    for root, role in [(pair.root_a, peer_channel.ROLE_OPENER), (pair.root_b, peer_channel.ROLE_RECEIVER)]:
        peer_link_store.update_registry(root, lambda doc: doc["links"][pair.link_id].update(
            transport="channel", peer_url="", channel_role=role, channel_session="000000000001",
            ssh_alias="example-box" if role == peer_channel.ROLE_OPENER else "", remote_door_dir="/unused-test-door",
        ))

    clock = SimpleNamespace(switch="off", missing_readback=False)
    monkeypatch.setattr(place_projection, "switch_state", lambda *_a, **_k: clock.switch)
    mgr = peer_ssh_manager._PeerSshManager(pair.root_a)
    monkeypatch.setattr(peer_ssh_manager, "_MANAGERS", {peer_ssh_manager._canonical_root(pair.root_a): mgr})
    events = []
    holder = SimpleNamespace(stopping=False)
    holder.set_on_up = lambda _: None
    holder.start = lambda: events.append("start")
    holder.status = lambda: SimpleNamespace(
        state="stopped" if holder.stopping else "up", since="", reason="", subreason="return_check_verified",
        remote_code_check="confirmed", detail="", next_retry_at=None,
    )
    holder.request_stop = lambda: setattr(holder, "stopping", True)
    holder.stop = lambda **_kw: (holder.request_stop(), events.append("stop"), socket_witness.unlink(missing_ok=True))
    holder.is_stopped = lambda: holder.stopping
    holder.wait_for_stop = lambda **_kw: holder.stopping
    monkeypatch.setattr(mgr, "_new_holder", lambda *_: holder)
    mgr.sync_all()
    assert events == ["start"] and mgr._holders[pair.link_id].holder is holder

    ready_queue(monkeypatch, pair.root_b)
    receiver = peer_door.create_peer_door_app(pair.root_b, repo_dir=pair.repo)

    async def as_receiver(scope, receive, send):
        with acting_as(pair.root_b):
            await receiver(scope, receive, send)

    # Patch only receiver task execution/control effects, not lookup/authorization or the letter APIs.
    requests, stops = [], []

    def record_stop(task_id, **kw):
        stops.append((task_id, kw["request_origin"]["link_id"]))
        return object()

    monkeypatch.setattr(tasks, "_record_stop", record_stop)
    monkeypatch.setattr(tasks, "_drive_stop", lambda task_id, _intent, **_kw: write_task_result(pair.root_b, task_id, "cancelled"))
    # The sender's custody decision is real; no downstream cleanup of a synthetic run is needed.
    monkeypatch.setattr(delegate_custody, "settle_run", lambda *_: None)

    with TestClient(as_receiver, base_url="http://peer.localhost", client=None) as client:
        def through_channel(req):
            requests.append((req.method, req.url.path))
            if clock.missing_readback and req.url.path.endswith("/state"):
                raise httpx.ReadTimeout("fixture reply lost", request=req)
            return client.request(req.method, req.url.path, headers=dict(req.headers), content=req.content)

        monkeypatch.setattr(peer_channel, "peer_http_client", lambda **_kw: httpx.Client(
            base_url="http://peer.localhost", transport=httpx.MockTransport(through_channel), trust_env=False,
        ))
        with acting_as(pair.root_a), PeerGateway(peer_links.outgoing_link(pair.place_a, drive_root=pair.root_a)) as gw:
            run = "stop-me"
            other = "answer-lost"
            no_holder = "no-holder"
            for letter_id in (run, other, no_holder):
                assert gw.start_run(letter(letter_id=letter_id))["runId"] == letter_id
            with acting_as(pair.root_b):
                places.edit_place(pair.root_b, pair.place_b, "set_state", author=places.AUTHOR_OWNER, state="paused")
            # The sender is still Active. Its normal new-work and message envelopes both meet the receiver's Pause.
            with pytest.raises(ClaudexorUnavailable, match="(?i)paused"):
                gw.start_run(letter(letter_id="new-at-paused-receiver"))
            seen = client.post("/api/letters", json=letter(letter_id="text-at-paused-receiver", kind="message"),
                               headers=pair.headers())
            assert seen.status_code == 403 and seen.json()["refusal_code"] == "link_paused", seen.text

            places.edit_place(pair.root_a, pair.place_a, "set_state", author=places.AUTHOR_OWNER, state="paused")
            assert mgr._holders[pair.link_id].holder is holder and events == ["start"]
            assert mgr.channel_status_for_link(pair.link_id)["state"] == "up"
            requests.clear()
            for ordinary in (lambda: gw.start_run(letter(letter_id="new-at-paused-sender")),
                             lambda: gw.get_run(run), lambda: gw.get_run_result(run)):
                with pytest.raises(ClaudexorUnavailable, match="(?i)paused"):
                    ordinary()
            assert requests == []

            def stop(letter_id):
                custody = delegate_custody.RunCustody(run_id=letter_id, task_id="fixture-sender", engine_ref=gw.engine_ref)
                return delegate_custody.cancel_and_verify(pair.root_a, gw, custody, "stop test work")

            confirmed = stop(run)
            assert (confirmed["outcome"], confirmed["state"]) == (delegate_custody.CANCEL_CONFIRMED, "cancelled")
            assert confirmed["terminal_detail"]["summary"]["contentWithheld"] == "paused"
            assert requests == [("POST", f"/api/letters/{run}/cancel"), ("GET", f"/api/letters/{run}/state")]
            assert stops == [(pair.task_id(run), pair.link_id)]
            clock.missing_readback = True
            unavailable = stop(other)
            assert (unavailable["outcome"], unavailable["state"]) == (delegate_custody.CANCEL_CONTAINMENT_FAULT, "")
            assert unavailable["accepted"] and unavailable["fault_reason"] == "cancel_unverified"

        if end == "disconnect":
            places.edit_place(pair.root_a, pair.place_a, "disconnect", author=places.AUTHOR_OWNER)
        elif end == "revoke":
            peer_links.revoke(pair.root_a, pair.link_id)
        elif end == "panic":
            clock.switch = "panic"
            mgr.sync_all()  # a synthetic stop fact, not a real Panic or a signal
        else:
            mgr.stop_all(shutdown=True)  # this test manager's only holder is a double
        assert events == ["start", "stop"] and pair.link_id not in mgr._holders
        assert not socket_witness.exists()
        assert mgr.channel_status_for_link(pair.link_id)["reason"] == {
            "disconnect": "disconnected", "revoke": "revoked", "panic": "panic", "quit": "not_started",
        }[end]
        if end == "panic":
            mgr.sync_all()  # the saved Panic still holds: another pass opens no channel, Paused place or not
            assert events == ["start", "stop"] and mgr.channel_status_for_link(pair.link_id)["reason"] == "panic"
            before = len(requests)
            with acting_as(pair.root_a), PeerGateway(peer_links.stopping_link(pair.place_a, drive_root=pair.root_a)) as local:
                custody = delegate_custody.RunCustody(run_id=no_holder, task_id="fixture-sender", engine_ref=local.engine_ref)
                not_confirmed = delegate_custody.cancel_and_verify(pair.root_a, local, custody, "stop under Panic")
            assert len(requests) == before and not not_confirmed["accepted"]
            assert (not_confirmed["outcome"], not_confirmed["state"]) == (delegate_custody.CANCEL_CONTAINMENT_FAULT, "")


# --- the SSH holder a Pause keeps, and the manager's part ----------------------

# The holder refuses to start on Windows; tests/test_peer_ssh.py keeps that refusal's own check.
_POSIX_ONLY = pytest.mark.skipif(peer_ssh.IS_WINDOWS, reason="the SSH session holder is POSIX-only")


class _FakeMaster:
    """A stand-in for the SSH master: no process is spawned and none is signalled."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.returncode = None

    def poll(self):
        return self.returncode


class _FakeDrain:
    """The stderr reader stand-in: joining it never blocks."""

    def join(self, timeout=None):
        return None


def _wait_until(predicate, timeout: float = 4.0, step: float = 0.01) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def _short_socket_dir(prefix: str):
    """A short-lived directory whose socket paths stay inside the Unix limit."""
    return tempfile.TemporaryDirectory(prefix=prefix, dir=("/tmp" if os.name != "nt" else None))


def _holder_with_a_fake_rise(pair, monkeypatch):
    """Use real supervision with a fresh process, session and inert path witness per rise."""
    short = _short_socket_dir("psshp-")
    root = pathlib.Path(short.name)
    local = root / "l"
    local.mkdir(mode=0o700)
    remote = root / "r"
    remote.mkdir(mode=0o700)
    socket_witness = local / "l.sock"
    rises: list[tuple[PeerSshSession, _FakeMaster]] = []

    def next_session() -> str:
        return f"{len(rises) + 1:012x}"

    holder = peer_ssh.PeerSshHolder(
        link_id=pair.link_id, alias="example-box", local_dir=local, remote_door_dir=str(remote),
        next_session=next_session, drive_root=pair.root_a,
        ssh_executable=str(local / "no-ssh"), probe=lambda _path: True,
        check_interval_sec=0.05, initial_backoff_sec=0.05, max_backoff_sec=0.05,
    )

    def rise():
        proc = _FakeMaster(424242 + len(rises))
        session = PeerSshSession(
            link_id=pair.link_id, link16=peer_ssh.derive_link16(pair.link_id), session=next_session(),
            alias="example-box", local_end=str(socket_witness), remote_end=str(remote / "r.sock"),
            local_door=str(local / "door.sock"), remote_door=str(remote / "door.sock"),
            control_socket=str(local / "c.sock"), master_pid=proc.pid, up_since=peer_ssh.utc_now_iso(),
        )
        # Keep the socket node for the real ownership check; the probe and HTTP are doubled.
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as witness:
            witness.bind(str(socket_witness))
        with holder._lock:
            assert holder._current_proc is None
            holder._current_proc = proc  # status() reads the live handle, not session.master_pid.
        rises.append((session, proc))
        return session, proc, (lambda: ""), _FakeDrain(), None

    def teardown(proc, *, graceful):
        with holder._lock:
            assert holder._current_proc is proc
            if proc.poll() is None:
                proc.returncode = 0
            socket_witness.unlink(missing_ok=True)
            holder._current_proc = None
        return True

    monkeypatch.setattr(holder, "_establish_rise", rise)
    monkeypatch.setattr(holder, "_teardown_master", teardown)
    monkeypatch.setattr(holder, "_owned_helpers", lambda: ())
    monkeypatch.setattr(peer_ssh._exec, "request_owned_ssh_stop", lambda _proc, **_kw: None)
    return holder, rises, socket_witness, short


@_POSIX_ONLY
def test_a_kept_holder_replaces_a_session_lost_to_the_network(tmp_path, monkeypatch):
    """An ordinary drop during Pause replaces the session on the kept holder; Stop can use the new session."""
    pair = introduce(tmp_path, monkeypatch)
    holder, rises, socket_witness, short = _holder_with_a_fake_rise(pair, monkeypatch)
    try:
        for root, role in [(pair.root_a, peer_channel.ROLE_OPENER), (pair.root_b, peer_channel.ROLE_RECEIVER)]:
            peer_link_store.update_registry(root, lambda doc: doc["links"][pair.link_id].update(
                transport="channel", peer_url="", channel_role=role, channel_session="000000000001",
                ssh_alias="example-box" if role == peer_channel.ROLE_OPENER else "",
                remote_door_dir=str(socket_witness.parent.parent / "r"),
            ))
        monkeypatch.setattr(peer_channel, "door_status", lambda _: {"listening": True, "registered": True})
        monkeypatch.setattr(peer_ssh_manager, "_door_ready_for_holder", lambda root, _row=None: root == pair.root_a)
        monkeypatch.setattr(peer_ssh_manager, "_wake_server_for_reconcile", lambda *_: None)
        monkeypatch.setattr(peer_channel_queue, "note_verified_exchange", lambda *_: None)
        monkeypatch.setattr(peer_channel, "channel_socket_for_link", lambda _: socket_witness)
        monkeypatch.setattr(peer_channel, "verify_channel_socket", lambda *_a, **_k: None)
        monkeypatch.setattr(place_projection, "switch_state", lambda *_a, **_k: "off")
        mgr = peer_ssh_manager._PeerSshManager(pair.root_a)
        monkeypatch.setattr(peer_ssh_manager, "_MANAGERS", {peer_ssh_manager._canonical_root(pair.root_a): mgr})
        monkeypatch.setattr(mgr, "_make_on_up", lambda _holder: None)  # Session establishment is a double here.
        made = []

        def make_holder(link_id, _alias, _remote_door_dir):
            assert link_id == pair.link_id and not made
            made.append(holder)
            return holder

        monkeypatch.setattr(mgr, "_new_holder", make_holder)
        mgr.sync_all()
        assert _wait_until(lambda: holder.status().state == STATE_UP)
        first_session, first_proc = rises[0]
        first = holder.status()
        assert (first.session, first.master_pid) == (first_session.session, first_proc.pid)

        ready_queue(monkeypatch, pair.root_b)
        receiver = peer_door.create_peer_door_app(pair.root_b, repo_dir=pair.repo)

        async def as_receiver(scope, receive, send):
            with acting_as(pair.root_b):
                await receiver(scope, receive, send)

        requests, stops = [], []

        def record_stop(task_id, **kw):
            stops.append((task_id, kw["request_origin"]["link_id"]))
            return object()

        monkeypatch.setattr(tasks, "_record_stop", record_stop)
        monkeypatch.setattr(tasks, "_drive_stop", lambda task_id, _intent, **_kw: write_task_result(pair.root_b, task_id, "cancelled"))
        monkeypatch.setattr(delegate_custody, "settle_run", lambda *_: None)

        with TestClient(as_receiver, base_url="http://peer.localhost", client=None) as client:
            def through_channel(req):
                status = holder.status()
                assert status.state == STATE_UP and status.master_pid is not None
                requests.append((req.method, req.url.path, status.session, status.master_pid))
                return client.request(req.method, req.url.path, headers=dict(req.headers), content=req.content)

            monkeypatch.setattr(peer_channel, "peer_http_client", lambda **_kw: httpx.Client(
                base_url="http://peer.localhost", transport=httpx.MockTransport(through_channel), trust_env=False,
            ))
            with acting_as(pair.root_a), PeerGateway(peer_links.outgoing_link(pair.place_a, drive_root=pair.root_a)) as gw:
                run = "stop-after-drop"
                assert gw.start_run(letter(letter_id=run, text="Count three fixture tiles."))["runId"] == run
                assert requests == [("POST", "/api/letters", first.session, first.master_pid)]
                with acting_as(pair.root_b):
                    places.edit_place(pair.root_b, pair.place_b, "set_state", author=places.AUTHOR_OWNER, state="paused")
                places.edit_place(pair.root_a, pair.place_a, "set_state", author=places.AUTHOR_OWNER, state="paused")
                assert mgr._holders[pair.link_id].holder is holder and not holder.stopping
                first_proc.returncode = 255  # ordinary network loss; no owner Reconnect or kick

                def recovered() -> bool:
                    status = holder.status()
                    return (status.state == STATE_UP and bool(status.session) and status.session != first.session
                            and status.master_pid is not None and status.master_pid != first.master_pid)

                assert _wait_until(recovered), "the kept holder must become usable with a different live master and session"
                second = holder.status()
                second_session, second_proc = rises[1]
                assert (second.session, second.master_pid) == (second_session.session, second_proc.pid)
                assert second_proc is not first_proc and second_proc.poll() is None
                assert mgr._holders[pair.link_id].holder is holder
                assert places.place_records(pair.root_a).places[pair.place_a].state == "paused"
                assert places.place_records(pair.root_b).places[pair.place_b].state == "paused"
                requests.clear()
                custody = delegate_custody.RunCustody(run_id=run, task_id="fixture-sender", engine_ref=gw.engine_ref)
                confirmed = delegate_custody.cancel_and_verify(pair.root_a, gw, custody, "stop test work")
                assert (confirmed["outcome"], confirmed["state"]) == (delegate_custody.CANCEL_CONFIRMED, "cancelled")
                assert confirmed["terminal_detail"]["summary"]["contentWithheld"] == "paused"
                assert stops == [(pair.task_id(run), pair.link_id)]
                assert requests == [
                    ("POST", f"/api/letters/{run}/cancel", second.session, second.master_pid),
                    ("GET", f"/api/letters/{run}/state", second.session, second.master_pid),
                ]
    finally:
        holder.stop()
        short.cleanup()


class _HolderDouble:
    """The manager's holder: records what the manager asks of it; it has no Pause or gate to set."""

    def __init__(self, calls: list) -> None:
        self.calls, self.stopping = calls, False

    def __getattr__(self, name):  # anything else the manager asks is recorded, not silently absent
        return lambda *_a, **_k: self.calls.append(name)

    def set_on_up(self, _callback) -> None:
        self.calls.append("set_on_up")

    def start(self) -> None:
        self.calls.append("start")

    def status(self):
        return SimpleNamespace(state="stopped" if self.stopping else "up", since="", reason="",
                               subreason="return_check_verified", remote_code_check="confirmed", detail="",
                               next_retry_at=None)

    def request_stop(self) -> None:
        self.calls.append("stop")
        self.stopping = True

    def stop(self, **_kw) -> None:
        self.request_stop()

    def is_stopped(self) -> bool:
        return self.stopping

    def wait_for_stop(self, **_kw) -> bool:
        return self.stopping


def test_pause_keeps_the_channel_and_an_ordinary_start_opens_it_but_a_held_panic_does_not(tmp_path, monkeypatch):
    """Pause asks nothing of the holder this program runs (it keeps reconnecting). The owner's Reconnect of the paused
    link retries that same holder and keeps the Pause; while a saved Panic or an unreadable switch holds it is refused
    before any holder is asked. A new ordinary start opens the paused link's channel; a start while a saved Panic or an
    unreadable switch holds opens none, and none opens for a link not confirmed here or no longer known there."""
    pair = introduce(tmp_path, monkeypatch)
    monkeypatch.setattr(peer_channel, "door_status", lambda _: {"listening": True, "registered": True})
    monkeypatch.setattr(peer_channel, "require_door_running", lambda _root: ("", ""))  # no door socket in this double
    monkeypatch.setattr(peer_channel, "require_local_door_running", lambda _root: ("", ""))  # nor a Windows door port
    monkeypatch.setattr(peer_ssh_manager, "_door_ready_for_holder", lambda root, _row=None: root == pair.root_a)
    monkeypatch.setattr(peer_ssh_manager, "_wake_server_for_reconcile", lambda *_: None)
    for root, role in [(pair.root_a, peer_channel.ROLE_OPENER), (pair.root_b, peer_channel.ROLE_RECEIVER)]:
        peer_link_store.update_registry(root, lambda doc: doc["links"][pair.link_id].update(
            transport="channel", peer_url="", channel_role=role, channel_session="000000000001",
            ssh_alias="example-box" if role == peer_channel.ROLE_OPENER else "", remote_door_dir="/unused-test-door",
        ))
    clock = SimpleNamespace(switch="off")  # the strict start reading: a saved Panic keeps "panic" past an ordinary Off
    monkeypatch.setattr(place_projection, "switch_state", lambda *_a, **_k: clock.switch)

    def manager(calls: list):
        mgr = peer_ssh_manager._PeerSshManager(pair.root_a)
        monkeypatch.setattr(peer_ssh_manager, "_MANAGERS", {peer_ssh_manager._canonical_root(pair.root_a): mgr})
        made: list = []
        monkeypatch.setattr(mgr, "_new_holder", lambda *_: made.append(_HolderDouble(calls)) or made[-1])
        return mgr, made

    calls: list = []
    mgr, made = manager(calls)
    mgr.sync_all()
    assert calls == ["set_on_up", "start"] and len(made) == 1

    places.edit_place(pair.root_a, pair.place_a, "set_state", author=places.AUTHOR_OWNER, state="paused")
    assert calls == ["set_on_up", "start"], "Pause asks nothing of the running holder"
    assert mgr._holders[pair.link_id].holder is made[0]
    # After the owner unlocks the SSH key, Reconnect retries this same holder: only the channel, and the Pause stays.
    made[0].kick_and_wait = lambda **_kw: calls.append("check") or (made[0].status(), True)
    answer = mgr.reconnect_link(pair.link_id, wait_sec=0.1)
    assert answer["check"] == "completed" and calls == ["set_on_up", "start", "check"]
    assert mgr._holders[pair.link_id].holder is made[0] and pair.link_id not in mgr._owner_reconnected
    assert places.place_records(pair.root_a).places[pair.place_a].state == "paused", "Reconnect keeps the owner's Pause"

    def retry(switch: str) -> tuple:
        """The owner's Reconnect of the paused link while the switch names a Panic or cannot be read."""
        clock.switch = switch
        fresh_calls: list = []
        with pytest.raises(peer_link_store.PeerLinkError) as refused:
            manager(fresh_calls)[0].reconnect_link(pair.link_id, wait_sec=0.1)
        return refused.value.code, fresh_calls

    assert retry("panic") == ("panic_active", []), "refused before any holder is asked or made"
    assert retry("unknown") == ("switch_unreadable", [])

    def new_start(switch: str) -> list:
        """A new program start over the same Paused place: a fresh manager, no holder in memory."""
        clock.switch = switch
        fresh_calls: list = []
        manager(fresh_calls)[0].sync_all()
        return fresh_calls

    assert new_start("off") == ["set_on_up", "start"], "an ordinary start opens the paused link's channel"
    assert new_start("on") == ["set_on_up", "start"]
    assert new_start("panic") == [], "a saved Panic still holds: starting the program opens nothing"
    assert new_start("unknown") == []
    assert places.place_records(pair.root_a).places[pair.place_a].state == "paused"
    for why, field, value in (("no longer known there", "remote_unknown_at", "2026-11-30T00:00:00+00:00"),
                              ("not confirmed here", "code_confirmed_at", None)):  # each alone, then put back
        saved = peer_link_store.read_registry(pair.root_a)["links"][pair.link_id].get(field)
        peer_link_store.update_registry(pair.root_a, lambda doc: doc["links"][pair.link_id].update({field: value}))
        assert new_start("off") == [], why
        peer_link_store.update_registry(pair.root_a, lambda doc: doc["links"][pair.link_id].update({field: saved}))
    assert new_start("off") == ["set_on_up", "start"], "the restored link opens again"
