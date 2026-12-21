"""Defensive checks of the peer SSH owner process, its retirement, and its read-only views."""

from __future__ import annotations

import multiprocessing
import os
import pathlib
import signal
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import (
    peer_channel,
    peer_channel_queue,
    peer_link_store,
    peer_links,
    peer_ssh,
    peer_ssh_exec,
    peer_ssh_manager,
    place_projection,
    places,
    platform_layer,
)
from ouroboros.gateway import ws
from ouroboros.install_identity import acting_as
from supervisor.events import _handle_peer_link_wake
from tests._peer_letters_shared import init_control_state
from tests.test_peer_door import _serve_door_in_thread
from tests.test_peer_ssh import _wait_until
from tests.test_peer_ssh import ssh_stand as ssh_stand

pytestmark = pytest.mark.skipif(not peer_channel.is_door_supported(), reason="POSIX letters door only")


def _link(root, lid, *, ssh_alias="box", state="active", **fields):
    place = places.connect_place(root, connector="ouroboros", provider="ouroboros", conversation_id=lid,
                                 account_id="test-peer", state=state)
    row = {"transport": "channel", "channel_role": "opener", "code_confirmed_at": "confirmed",
           "place_id": place.place_id, "ssh_alias": ssh_alias, **fields}
    peer_link_store.update_registry(root, lambda doc: doc["links"].__setitem__(lid, row))
    return place.place_id, row


@pytest.fixture
def managed_link(tmp_path, monkeypatch, ssh_stand):
    root = tmp_path / "owner-data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    visible = threading.Event()
    with acting_as(root):
        init_control_state(root)
        lid = "channel-test-link"

        def holder(**kwargs):
            kwargs["ssh_executable"] = ssh_stand["fake_ssh"]
            return peer_ssh.PeerSshHolder(
                **kwargs,
                probe=lambda path: not visible.is_set() and ssh_stand["door_probe"](path),
                check_interval_sec=0.12,
                initial_backoff_sec=5.0,
            )

        # Do not send real announcements or need a persistent key. The controlled SSH
        # fixture really starts a local master and proxies a Unix socket to its own test door.
        monkeypatch.setattr(peer_channel, "announce_channel", lambda *_args: {"code_check": "confirmed"})

        def check_channel(_root, link_id, session):
            if visible.is_set():
                raise peer_link_store.PeerLinkError("channel_unreachable", "the test door stopped answering", 502)
            return {"ok": True, "link_id": link_id, "session": session,
                    "code_check": "confirmed", "return_check": "verified"}

        monkeypatch.setattr(peer_channel, "check_channel", check_channel)
        monkeypatch.setattr(peer_ssh_manager, "PeerSshHolder", holder)
        # Only now can a fixture step create a holder: the place record and the door start after the
        # stand-ins, so a holder born during setup is the controlled fake, never the real class.
        place_id, _ = _link(root, lid, remote_door_dir=ssh_stand["remote_dir"])
        _, stop_door = _serve_door_in_thread(root)
        assert peer_channel.door_status(root)["listening"]
        try:
            yield SimpleNamespace(root=root, lid=lid, place_id=place_id, door_stopped=visible, stand=ssh_stand)
        finally:
            stop_door()


def _worker_edit_place(root, place_id, lid, wake_q, result, commands, number=2):
    os.environ["OUROBOROS_IN_WORKER"] = "1"
    peer_channel_queue.bind_worker_event_queue(wake_q)
    started = []

    class NoSshInEditor:
        """Record any attempted construction on the old tree without a competing subprocess."""

        def __init__(self, **_kwargs):
            started.append(os.getpid())

        def start(self):
            return False

        def set_on_up(self, _callback):
            pass

    peer_ssh_manager.PeerSshHolder = NoSshInEditor
    with acting_as(root):
        for _ in range(number):
            action, author, values = commands.get(timeout=15)
            changed = places.edit_place(root, place_id, action, author=author, **values)
            result.put({
                "pid": os.getpid(), "state": changed.state if changed else None, "constructed": list(started),
                "pids": peer_ssh.active_peer_ssh_pids(),
                "status": peer_ssh_manager.channel_status_for_link(root, lid),
                "manager": peer_ssh_manager.get_manager(root, create=False) is not None,
            })


def _serve_worker_wakes(wake_q, root, predicate):
    import queue

    until = time.monotonic() + 6
    observed = False
    while time.monotonic() < until and (not observed or not predicate()):
        try:
            wake = wake_q.get(timeout=0.1)
        except queue.Empty:
            continue
        assert wake["type"] == "peer_link_wake"
        _handle_peer_link_wake(wake, SimpleNamespace(DRIVE_ROOT=root))
        observed = True
    assert observed and predicate(), "server must reconcile the worker's durable place edit via the wake queue"


def test_separate_editor_pauses_letters_without_replacing_the_server_holder(managed_link):
    root, lid, place_id = managed_link.root, managed_link.lid, managed_link.place_id
    peer_ssh_manager.sync_all(root)
    mgr = peer_ssh_manager.get_manager(root, create=False)
    first = mgr._holders[lid].holder
    assert _wait_until(lambda: first.status().state == "up")
    original_pid = first.status().master_pid
    assert original_pid in peer_ssh.active_peer_ssh_pids()

    mp = multiprocessing.get_context("spawn")
    wake_q, result, commands = mp.Queue(), mp.Queue(), mp.Queue()
    worker = mp.Process(target=_worker_edit_place, args=(root, place_id, lid, wake_q, result, commands))
    worker.start()
    try:
        for state in ("paused", "active"):
            commands.put(("set_state", places.AUTHOR_OWNER, {"state": state}))
            value = result.get(timeout=10)
            assert value["pid"] != os.getpid() and value["state"] == state
            assert not value["manager"] and not value["constructed"] and not value["pids"], value
            assert (value["status"]["state"], value["status"]["reason"]) == ("unknown", "not_owner_process")
            _serve_worker_wakes(wake_q, root, lambda: mgr.channel_status_for_link(lid)["state"] == "up")
            assert mgr._holders[lid].holder is first and first.status().master_pid == original_pid
        assert peer_ssh_manager.reconnect_link(root, lid)["link"]["channel"]["state"] == "up"
        assert peer_ssh.active_peer_ssh_pids() == [original_pid]
        assert sum(c["kind"] == "master" for c in managed_link.stand["read_calls"]()) == 1
        worker.join(timeout=5)
        assert worker.exitcode == 0
    finally:
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
        for channel in (wake_q, result, commands):
            channel.close()
            channel.join_thread()


@pytest.mark.parametrize("action", ["set_state", "disconnect"])
@pytest.mark.parametrize("in_worker", [False, True])
def test_ouroboros_disconnect_retires_the_server_holder_but_pause_keeps_it(managed_link, action, in_worker):
    root, lid, place_id = managed_link.root, managed_link.lid, managed_link.place_id
    peer_ssh_manager.sync_all(root)
    mgr = peer_ssh_manager.get_manager(root, create=False)
    holder = mgr._holders[lid].holder
    assert _wait_until(lambda: holder.status().state == "up")
    pid = holder.status().master_pid
    assert pid in peer_ssh.active_peer_ssh_pids()
    values = {"state": "paused"} if action == "set_state" else {}

    def reconciled():
        if action == "set_state":
            return lid in mgr._holders and mgr._holders[lid].holder is holder and holder.status().state == "up"
        return lid not in mgr._holders and holder.is_stopped()

    if in_worker:
        mp = multiprocessing.get_context("spawn")
        wake_q, result, commands = mp.Queue(), mp.Queue(), mp.Queue()
        worker = mp.Process(target=_worker_edit_place, args=(root, place_id, lid, wake_q, result, commands, 1))
        worker.start()
        try:
            commands.put((action, places.AUTHOR_OUROBOROS, values))
            value = result.get(timeout=10)
            assert value["pid"] != os.getpid() and value["state"] == values.get("state")
            assert not value["manager"] and not value["constructed"] and not value["pids"], value
            _serve_worker_wakes(wake_q, root, reconciled)
            worker.join(timeout=5)
            assert worker.exitcode == 0
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5)
            for channel in (wake_q, result, commands):
                channel.close()
                channel.join_thread()
    else:
        changed = places.edit_place(root, place_id, action, author=places.AUTHOR_OUROBOROS, **values)
        assert (changed.state if changed else None) == values.get("state")
        assert _wait_until(reconciled, timeout=2), "the authorized edit did not reconcile its channel"
    assert (pid in peer_ssh.active_peer_ssh_pids()) == (action == "set_state")
    with pytest.raises(places.PlaceError):
        places.edit_place(root, place_id, "set_state", author=places.AUTHOR_OUROBOROS, state="active")


@pytest.mark.parametrize(("place_state", "switch", "settled_reason"), [
    ("paused", "off", "not_started"), ("paused", "panic", "panic"), ("active", "panic", "panic"),
])
def test_channel_projection_keeps_the_retiring_holders_observed_state(
    tmp_path, monkeypatch, place_state, switch, settled_reason,
):
    lid = "channel-test-link"
    place = places.Place(place_id="p", connector="ouroboros", provider="ouroboros",
                         conversation_id=lid, state=place_state)
    row = {"transport": "channel", "channel_role": "opener", "code_confirmed_at": "confirmed",
           "place_id": place.place_id, "ssh_alias": "box"}
    records = places.PlaceRecords(revision=1, places={place.place_id: place}, circles=(), choices={})
    monkeypatch.setattr(peer_channel, "door_status", lambda _: {"listening": True})
    mgr = peer_ssh_manager._PeerSshManager(tmp_path)
    observation = SimpleNamespace(state="up", since="time", reason="", subreason="", detail="", next_retry_at=None)
    holder = SimpleNamespace(status=lambda: observation, is_stopped=lambda: observation.state == "stopped")
    mgr._holders[lid] = peer_ssh_manager._ManagedHolder(lid, "box", "/fixture", holder, retiring=True)
    assert mgr.channel_status_for_link(lid, row=row, records=records, switch=switch)["state"] == "up"
    observation.state = "stopped"
    settled = mgr.channel_status_for_link(lid, row=row, records=records, switch=switch)
    assert (settled["state"], settled["reason"]) == ("stopped", settled_reason)


@pytest.mark.parametrize("role", ["opener", "receiver"])
def test_local_door_bind_failure_is_not_a_missing_process_registration(tmp_path, monkeypatch, role):
    root = tmp_path / "no-listener"
    row = {"transport": "channel", "channel_role": role}
    # S2's producer lives in the sibling patch. Exercise both responses at their wire seam.
    door = {"listening": False, "registered": False, "error_code": "peer_door_not_running", "error": ""}
    monkeypatch.setattr(peer_channel, "door_status", lambda _: door)
    assert place_projection.peer_channel_view(root, "link", row)["reason"] == "not_owner_process"
    door.update(registered=True, error_code="peer_door_bind_failed", error="fixture error")
    seen = place_projection.peer_channel_view(root, "link", row)
    assert (seen["state"], seen["reason"]) == ("stopped", "door_not_running")
    assert seen["error_code"] == "peer_door_bind_failed" and seen["detail"] == "fixture error"


def _assert_paused_retry(mgr, managed_link, original, panic):
    """What the owner's Reconnect leaves after the place became Paused while it read: the same holder retried, or,
    under a Panic the switch names, a refusal and the holder an ordinary pass retires. Never a second master, never an
    owner exemption past the switch, and the Pause stays."""
    lid = managed_link.lid
    if panic:
        with pytest.raises(peer_link_store.PeerLinkError) as error:
            mgr.reconnect_link(lid)
        assert error.value.code == "panic_active"
        assert _wait_until(original.is_stopped, timeout=3), "a paused channel does not stay open under a held Panic"
    else:
        assert mgr.reconnect_link(lid)["check"] in {"completed", "pending"}
        assert mgr._holders[lid].holder is original and original.status().state == "up"
    assert lid not in mgr._owner_reconnected
    assert places.place_records(managed_link.root).places[managed_link.place_id].state == "paused"
    assert sum(row["kind"] == "master" for row in managed_link.stand["read_calls"]()) == 1


@pytest.mark.parametrize("panic", [False, True], ids=["paused", "paused-under-panic"])
def test_reconnect_uses_latest_place_after_door_is_checked(managed_link, monkeypatch, panic):
    root, lid, place = managed_link.root, managed_link.lid, managed_link.place_id
    peer_ssh_manager.sync_all(root)
    mgr = peer_ssh_manager.get_manager(root, create=False)
    original = mgr._holders[lid].holder
    assert _wait_until(lambda: original.status().state == "up")
    check = peer_channel.require_door_running

    def check_then_hold(path):
        door = check(path)
        monkeypatch.setattr(peer_channel, "require_door_running", check)
        places.edit_place(root, place, "set_state", author=places.AUTHOR_OWNER, state="paused")
        if panic:
            _write_stop_source(root, monkeypatch, "panic")  # the switch now names a Panic: it holds a paused channel
        return door

    monkeypatch.setattr(peer_channel, "require_door_running", check_then_hold)
    _assert_paused_retry(mgr, managed_link, original, panic)


@pytest.mark.parametrize("panic", [False, True], ids=["paused", "paused-under-panic"])
def test_reconnect_discards_a_place_snapshot_dirtied_by_committed_pause(managed_link, monkeypatch, panic):
    root, lid, place = managed_link.root, managed_link.lid, managed_link.place_id
    peer_ssh_manager.sync_all(root)
    mgr = peer_ssh_manager.get_manager(root, create=False)
    original = mgr._holders[lid].holder
    assert _wait_until(lambda: original.status().state == "up")
    records = places.place_records

    def snapshot_then_hold(path, **kwargs):
        snapshot = records(path, **kwargs)
        monkeypatch.setattr(places, "place_records", records)
        places.edit_place(root, place, "set_state", author=places.AUTHOR_OWNER, state="paused")
        if panic:
            _write_stop_source(root, monkeypatch, "panic")
        # The retry already read Active (which may pass a Panic), but the writer has since been dirtied: only the
        # place read again decides, so the stale Active can neither pass the Panic nor keep an owner exemption.
        return snapshot

    monkeypatch.setattr(places, "place_records", snapshot_then_hold)
    _assert_paused_retry(mgr, managed_link, original, panic)


@pytest.mark.parametrize(("place_state", "switch", "refusal"), [
    ("paused", "off", ""), ("paused", "on", ""), ("paused", "panic", "panic_active"),
    ("paused", "unknown", "switch_unreadable"), ("active", "unknown", ""), (None, "off", "place_gone"),
])
def test_owner_reconnect_retries_a_paused_channel_only_and_never_past_a_panic(
    tmp_path, monkeypatch, place_state, switch, refusal,
):
    """In-memory records only (no SSH, door, Panic or remote call): what the owner's Reconnect of a confirmed opener
    asks. On Pause it retries only the channel, is refused while the switch names a Panic or cannot be read, and keeps
    no owner exemption past a later switch; Active keeps its earlier one. A place no longer here refuses."""
    lid = "channel-test-link"
    row = {"transport": "channel", "channel_role": "opener", "code_confirmed_at": "confirmed",
           "place_id": "p", "ssh_alias": "box", "remote_door_dir": "/fixture"}
    found = {} if place_state is None else {"p": places.Place(
        place_id="p", connector="ouroboros", provider="ouroboros", conversation_id=lid, state=place_state)}
    records = places.PlaceRecords(revision=1, places=found, circles=(), choices={})
    monkeypatch.setattr(peer_channel, "require_door_running", lambda _root: ("", ""))
    monkeypatch.setattr(peer_links, "read_registry", lambda _root: {"links": {lid: dict(row)}, "accepting": {}})
    monkeypatch.setattr(places, "place_records", lambda *_a, **_k: records)
    monkeypatch.setattr(place_projection, "switch_state", lambda *_a, **_k: switch)
    monkeypatch.setattr("ouroboros.consciousness.panic_blocks_wake", lambda _root, **_kw: False)
    monkeypatch.setattr(peer_ssh, "_MODULE_PANIC_REQUESTED", False)
    mgr = peer_ssh_manager._PeerSshManager(tmp_path)
    mgr._owner_reconnected.add(lid)  # left by an earlier Reconnect while Active: this retry never reads it
    asked, holder = [], SimpleNamespace()
    monkeypatch.setattr(mgr, "_ensure_permanent_holder", lambda link_id, _row, **kw: asked.append((link_id, kw)) or holder)
    if refusal:
        with pytest.raises(peer_link_store.PeerLinkError) as error:
            mgr._reconcile_link(lid, reconnect=True)
        assert error.value.code == refusal and asked == []
    else:
        assert mgr._reconcile_link(lid, reconnect=True) == (row, holder, False)
        assert asked == [(lid, {"reconnect": True, "past_switch": place_state != "paused"})]
    if place_state is not None:
        assert records.places["p"].state == place_state, "Reconnect never edits the owner's Pause"


@pytest.mark.parametrize(("place_state", "switch", "panicking", "admitted"), [
    ("paused", "panic", False, False), ("paused", "unknown", False, False), ("paused", "off", False, True),
    ("active", "panic", False, True), ("silent", "unknown", False, True), ("active", "panic", True, False),
])
def test_an_earlier_active_reconnect_admits_nothing_on_pause_or_during_a_panic(
    tmp_path, monkeypatch, place_state, switch, panicking, admitted,
):
    """The pure rule and the reason it shows, over invented facts (no process, door, request or Panic): the mark an
    Active link's Reconnect left is still in the table and counts only on Active or Silent after the owner's return."""
    lid = "channel-test-link"
    place = places.Place(place_id="p", connector="ouroboros", provider="ouroboros", conversation_id=lid, state=place_state)
    row = {"transport": "channel", "channel_role": "opener", "code_confirmed_at": "confirmed", "place_id": "p",
           "ssh_alias": "box", "remote_door_dir": "/fixture"}
    records = places.PlaceRecords(revision=1, places={"p": place}, circles=(), choices={})
    monkeypatch.setattr(peer_channel, "door_status", lambda _: {"listening": True})
    monkeypatch.setattr("ouroboros.consciousness.panic_blocks_wake", lambda _root, **_kw: panicking)
    monkeypatch.setattr(peer_ssh, "_MODULE_PANIC_REQUESTED", False)
    mgr = peer_ssh_manager._PeerSshManager(tmp_path)
    mgr._owner_reconnected.add(lid)
    stopped = SimpleNamespace(status=lambda: SimpleNamespace(state="stopped"))
    mgr._holders[lid] = peer_ssh_manager._ManagedHolder(lid, "box", "/fixture", stopped)
    assert mgr._is_eligible_permanent(row, place, switch, link_id=lid) is admitted
    shown = mgr.channel_status_for_link(lid, row=row, records=records, switch=switch)
    held = {"panic": "panic", "unknown": "switch_unreadable"}.get(switch, "not_started")
    assert (shown["state"], shown["reason"]) == ("stopped", "not_started" if admitted else held)
    assert lid in mgr._owner_reconnected, "the rule ignores a stale mark; it does not need it removed"


def _write_stop_source(root, monkeypatch, source, *, unconfirmed=False):
    from supervisor import state as st

    key = "bg_consciousness_stop_source"

    def edit(document):
        document[key] = source
        if unconfirmed:
            st.mark_unconfirmed(document, key)

    with monkeypatch.context() as m:
        m.setattr(st, "DRIVE_ROOT", root)
        m.setattr(st, "STATE_PATH", root / "state" / "state.json")
        m.setattr(st, "STATE_LAST_GOOD_PATH", root / "state" / "state.last_good.json")
        m.setattr(st, "STATE_LOCK_PATH", root / "locks" / "state.lock")
        st.update_state(edit)


@pytest.mark.parametrize("stop_source", ["unknown", "owner"])
def test_stored_stop_source_only_holds_automatic_start_when_unresolved(managed_link, monkeypatch, stop_source):
    root, lid = managed_link.root, managed_link.lid
    _write_stop_source(root, monkeypatch, stop_source)
    peer_ssh_manager.sync_all(root)
    mgr = peer_ssh_manager.get_manager(root, create=False)
    if stop_source == "unknown":
        assert lid not in mgr._holders
        seen = mgr.channel_status_for_link(lid)
        assert (seen["state"], seen["reason"]) == ("stopped", "switch_unreadable")
        assert mgr.reconnect_link(lid)["link"]["channel"]["state"] == "up"
    else:
        assert _wait_until(lambda: mgr.channel_status_for_link(lid)["state"] == "up")


def test_plain_off_words_survive_when_the_channel_stop_source_is_unresolved(managed_link, monkeypatch):
    root = managed_link.root
    _write_stop_source(root, monkeypatch, "owner", unconfirmed=True)
    peer = places.place_records(root).places[managed_link.place_id]
    places.edit_place(root, peer.place_id, "set_peer", author=places.AUTHOR_OWNER, mine=True, may_start=False)
    generic = places.connect_place(root, connector="telegram-bot", provider="telegram", conversation_id="4567",
                                   account_id="test-bot", state="active")
    seen = place_projection.places_view(root, owner_reading=True)
    by_key = {p["place_id"]: p for p in seen["places"]}
    assert by_key[generic.place_id]["quiet"]["cause"] == "off"
    assert by_key[peer.place_id]["quiet"]["cause"] == "off"
    assert "consciousness is off" in seen["connect_note"]
    assert by_key[peer.place_id]["link"]["channel"]["reason"] == "switch_unreadable"
    assert place_projection.place_view(root, peer)["quiet"]["cause"] == "off"


def test_activation_committed_during_retirement_leaves_one_holder(tmp_path, monkeypatch):
    lid = "retirement-link"
    start_retirement, finish_retirement = threading.Event(), threading.Event()
    switch = ["unknown"]
    row = {"transport": "channel", "channel_role": "opener", "code_confirmed_at": "yes", "place_id": "p",
           "ssh_alias": "box", "remote_door_dir": "/tmp/fixture"}

    class Holder:
        stopped = stopping = False

        def request_stop(self):
            self.stopping = True

        def stop(self, *, timeout_sec):
            start_retirement.set()
            assert finish_retirement.wait(timeout=3)
            self.stopped = True

        def is_stopped(self):
            return self.stopped

        def set_on_up(self, _callback):
            pass

        def start(self):
            return True

    monkeypatch.setattr(peer_ssh_manager, "_door_ready_for_holder", lambda _root, _row=None: True)
    monkeypatch.setattr(peer_links, "read_registry", lambda _: {"links": {lid: row}})
    monkeypatch.setattr(places, "place_records", lambda _: SimpleNamespace(
        places={"p": SimpleNamespace(connector="ouroboros", state="active")},
    ))
    monkeypatch.setattr(place_projection, "switch_state", lambda *_, **_kw: switch[0])
    mgr = peer_ssh_manager._PeerSshManager(tmp_path)
    first, second = Holder(), Holder()
    monkeypatch.setattr(mgr, "_new_holder", lambda *_args: second)
    mgr._holders[lid] = peer_ssh_manager._ManagedHolder(lid, "box", "/tmp/fixture", first)
    retiring = threading.Thread(target=mgr.sync_link, args=(lid,))
    retiring.start()
    try:
        assert start_retirement.wait(timeout=2)
        switch[0] = "off"
        mgr.sync_link(lid)
    finally:
        finish_retirement.set()
        retiring.join(timeout=5)
    assert not retiring.is_alive()
    assert _wait_until(lambda: lid in mgr._holders and mgr._holders[lid].holder is second)
    assert first.stopped and not second.stopped


def test_open_circles_gets_a_change_frame_when_the_peer_door_goes_down(managed_link, monkeypatch):
    root, lid, place_id = managed_link.root, managed_link.lid, managed_link.place_id
    events = []

    def record(frame):
        events.append((frame, peer_ssh_manager.channel_status_for_link(root, lid)))
        return True

    monkeypatch.setattr(ws, "broadcast_ws_sync", record)
    peer_ssh_manager.sync_all(root)
    assert _wait_until(lambda: peer_ssh_manager.channel_status_for_link(root, lid)["state"] == "up")
    managed_link.door_stopped.set()  # No Reconnect or sshd failure. Only the door health probe changes.

    def sent_down_frame():
        return any(frame.get("type") == "extension_lifecycle" and frame.get("action") == "place_changed"
                   and frame.get("data") == {"place_id": place_id} and snap["state"] != "up"
                   and snap["reason"] == "remote_door_unreachable" for frame, snap in events)

    assert _wait_until(sent_down_frame), events


def test_confirmed_unmanaged_opener_reachability_is_unknown(tmp_path, managed_link):
    root = managed_link.root
    place, _ = _link(root, "external-link", ssh_alias="")
    linked = peer_links.link_card(root, place)
    assert (linked["channel"]["state"], linked["channel"]["reason"]) == ("unknown", "not_checked")


def test_ssh_auto_projection_is_not_inferred_from_alias(managed_link):
    root = managed_link.root
    auto, _ = _link(root, "auto-ssh-link", ssh_auto=True)
    manual, _ = _link(root, "manual-ssh-link")
    for view in (peer_links.link_card(root, auto), peer_links.link_view(root, "auto-ssh-link")):
        assert view.get("ssh_auto") is True
    for view in (peer_links.link_card(root, manual), peer_links.link_view(root, "manual-ssh-link")):
        assert view.get("ssh_auto") is False
        assert view["ssh_alias"] == "box"


@pytest.mark.parametrize("enabled", [False, True])
def test_place_list_shares_one_places_and_switch_projection_read(managed_link, monkeypatch, enabled):
    from ouroboros import presence_admission
    from supervisor import panic_choice

    root = managed_link.root
    init_control_state(root, enabled=enabled)
    monkeypatch.delenv("OUROBOROS_IN_WORKER", raising=False)
    monkeypatch.setattr(panic_choice, "bound_clock", lambda: None)  # before supervisor ready
    for i in range(3):
        _link(root, f"paused-link-{i}", state="paused")
    reads, strict = [], []
    original = places.place_records
    switch = presence_admission.switch_causes

    def place_records(*args, **kwargs):
        reads.append(kwargs)
        return original(*args, **kwargs)

    def switch_causes(path, *, include_channel=False):
        result = switch(path, include_channel=include_channel)
        strict.append((include_channel, result))
        return result

    monkeypatch.setattr(places, "place_records", place_records)
    monkeypatch.setattr(place_projection, "place_records", place_records)
    monkeypatch.setattr(presence_admission, "switch_causes", switch_causes)
    projection = place_projection.places_view(root, owner_reading=True)
    paused = [p for p in projection["places"] if p["state"] == "paused"]
    assert len(paused) == 3 and all(p["link"]["channel"]["reason"] == "not_started" for p in paused)
    assert reads == [{"persist_import": False}]
    # Saved On is sufficient for the boot-time holder, not a live On for Places.
    assert strict == [(True, ("unknown", "on") if enabled else ("off", "off"))]
    assert peer_ssh_manager.get_manager(root, create=False) is None, "GET must not create a manager"


def test_reconcile_wake_does_not_hold_up_the_supervisor(tmp_path, monkeypatch):
    entered, release, handler_done, settled = (threading.Event() for _ in range(4))

    def slow_reconcile(root, link_id):
        assert root == str(tmp_path) and link_id == "test-link"
        entered.set()
        release.wait(timeout=3)
        settled.set()

    monkeypatch.setattr(peer_ssh_manager, "sync_link", slow_reconcile)

    def dispatch():
        _handle_peer_link_wake({"link_id": "test-link", "reconcile_ssh": True}, SimpleNamespace(DRIVE_ROOT=tmp_path))
        handler_done.set()

    dispatcher = threading.Thread(target=dispatch)
    dispatcher.start()
    try:
        assert entered.wait(timeout=3), "the supervisor did not hand the edit to the holder owner"
        assert handler_done.wait(timeout=1), "retirement blocked the supervisor's event dispatcher"
        assert not settled.is_set()
    finally:
        release.set()
        dispatcher.join(timeout=3)
    assert settled.wait(timeout=3)


def test_control_master_uses_the_full_link_tag_within_the_door_budget():
    socket_name = f"r-{'0' * 16}-{'0' * 12}.sock"
    directory = pathlib.Path("/" + "x" * (peer_channel.MAX_SOCKET_PATH_BYTES - 2 - len(socket_name)))
    assert len(os.fsencode(directory / socket_name)) == peer_channel.MAX_SOCKET_PATH_BYTES
    tags = ("1234567800000001", "1234567800000002")
    paths = [peer_ssh_exec.select_control_socket_path(directory, tag) for tag in tags]
    assert [path.name for path in paths] == [f"c-{tag}" for tag in tags]
    for path in paths:
        maximum = len(os.fsencode(str(path))) + peer_ssh_exec.CONTROL_SOCKET_TEMP_SUFFIX_BYTES
        assert maximum <= peer_channel.MAX_SOCKET_PATH_BYTES <= peer_ssh_exec.MAX_UNIX_SOCKET_PATH_BYTES


class _MeasuredChild:
    def __init__(self, pid, returncode=None):
        self.pid, self.returncode, self._waitpid_lock = pid, returncode, threading.Lock()

    def poll(self):
        return self.returncode


def test_panic_snapshots_both_registries_before_signalling_and_sweeps_ledger(tmp_path, monkeypatch):
    from ouroboros import process_custody

    started, changed = threading.Event(), threading.Event()
    signalled, swept = [], []
    helper = _MeasuredChild(1234)

    class Holder:
        def panic_stop(self, *, request_only):
            started.set()
            assert changed.wait(timeout=2)
            return {"requested": True, "pid": 1235}

    helpers = getattr(peer_ssh, "_exec", peer_ssh)
    helper_lock = getattr(helpers, "_SUBPROCS_LOCK", peer_ssh._HOLDERS_LOCK)
    hold_kind, helper_kind = type(peer_ssh._ACTIVE_HOLDERS), type(helpers._ACTIVE_SUBPROCS)
    monkeypatch.setattr(peer_ssh, "_ACTIVE_HOLDERS", hold_kind([Holder()]))
    monkeypatch.setattr(helpers, "_ACTIVE_SUBPROCS", helper_kind([helper]))
    monkeypatch.setattr(helpers, "kill_process_tree", lambda p: signalled.append(p.pid), raising=False)
    monkeypatch.setattr(helpers, "kill_process_group_id", signalled.append, raising=False)
    monkeypatch.setattr(helpers, "_quiet_wait", lambda *_: None)
    monkeypatch.setattr(process_custody, "_read_ledger_records", lambda *_a, **_k: (
        True, [{"purpose": "peer_ssh:helper"}, {"purpose": "unrelated"}], [],
    ))
    monkeypatch.setattr(process_custody, "stop_ledgered_processes", lambda r, p, **_kw: swept.append((r, p)) or [99])

    def discard_completed():
        assert started.wait(timeout=2)
        with helper_lock:
            helper.returncode = 0
            if isinstance(helpers._ACTIVE_SUBPROCS, set):
                helpers._ACTIVE_SUBPROCS.discard(helper)
            else:
                helpers._ACTIVE_SUBPROCS = helpers._ACTIVE_SUBPROCS - {helper}
        changed.set()

    compositor = threading.Thread(target=discard_completed)
    compositor.start()
    try:
        outcome = peer_ssh.panic_stop_peer_ssh(tmp_path)
    finally:
        compositor.join(timeout=3)
    assert outcome["holders"][0]["pid"] == 1235
    assert not signalled and outcome["subprocs"][0]["pid"] == 1234
    assert outcome["subprocs"][0]["exited"] is True and outcome["subprocs"][0]["requested"] is False
    assert swept == [(tmp_path, {"peer_ssh:helper"})] and outcome["ledger_stopped"] == [99]


def test_panic_settles_an_exited_master_without_a_second_signal(tmp_path, monkeypatch):
    holder = peer_ssh.PeerSshHolder(link_id="test", alias="box", local_dir=tmp_path,
                                    remote_door_dir="/tmp/test", next_session=lambda: "", drive_root=tmp_path)
    master = _MeasuredChild(12345, returncode=0)
    holder._current_proc = master
    signals = []
    monkeypatch.setattr(peer_ssh, "kill_process_tree", lambda proc: signals.append(proc.pid), raising=False)
    monkeypatch.setattr(peer_ssh._exec, "kill_process_group_id", signals.append, raising=False)
    monkeypatch.setattr(peer_ssh, "_quiet_wait", lambda *_: None, raising=False)
    assert holder.panic_stop() == {"pid": master.pid, "requested": False, "exited": True}
    assert not signals


def test_panic_signals_with_active_registry_and_holder_event_lock_held(tmp_path, monkeypatch):
    holder = peer_ssh.PeerSshHolder(link_id="test", alias="box", local_dir=tmp_path,
                                    remote_door_dir="/tmp/test", next_session=lambda: "", drive_root=tmp_path)
    holder._current_proc = _MeasuredChild(12345)
    monkeypatch.setattr(peer_ssh, "_ACTIVE_HOLDERS", type(peer_ssh._ACTIVE_HOLDERS)([holder]))
    signalled, done = [], threading.Event()
    monkeypatch.setattr(peer_ssh, "request_process_tree_kill", lambda p: signalled.append(p.pid), raising=False)
    monkeypatch.setattr(peer_ssh_exec, "observe_child_exit", lambda *_: (0, 0), raising=False)
    monkeypatch.setattr(platform_layer.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(platform_layer.os, "killpg", lambda pgid, sig: signalled.append(pgid))

    def panic():
        peer_ssh.panic_stop_peer_ssh(request_only=True)
        done.set()

    with peer_ssh._HOLDERS_LOCK, holder._stop_event._cond:
        thread = threading.Thread(target=panic)
        thread.start()
        completed_with_held_locks = done.wait(timeout=1)
    thread.join(timeout=3)
    assert completed_with_held_locks and signalled == [12345]


@pytest.mark.parametrize("graceful", (False, True), ids=("panic-kill", "graceful-term"))
@pytest.mark.parametrize("denied", (False, True), ids=("accepted", "denied"))
def test_live_helper_signals_while_its_waitable_identity_is_pinned(monkeypatch, graceful, denied):
    proc = _MeasuredChild(12345)
    observed, groups, signals = [], [], []

    def observe(pid, wait_flags):
        assert wait_flags == os.WNOHANG
        assert proc._waitpid_lock.locked()
        observed.append(pid)
        return 0, 0

    def group_id(pid):
        groups.append(pid)
        return pid

    def signal_group(pid, signum):
        assert proc._waitpid_lock.locked()
        signals.append((pid, signum))
        if denied:
            raise PermissionError("signal denied")

    monkeypatch.setattr(peer_ssh_exec, "observe_child_exit", observe)
    monkeypatch.setattr(platform_layer.os, "getpgid", group_id)
    monkeypatch.setattr(platform_layer.os, "killpg", signal_group)
    # A pending reap never grants signal authority. Panic returns without waiting;
    # the owner retries under the same child's lock, or retains durable debt.
    with proc._waitpid_lock:
        contended = peer_ssh_exec.panic_helpers(frozenset({proc}), request_only=True)[0]
    assert contended["requested"] is False and "unconfirmed" in contended["error"]
    assert not observed and not groups and not signals

    if graceful:
        outcome = peer_ssh_exec.request_owned_ssh_stop(proc, graceful=True)
    else:
        outcome = peer_ssh_exec.panic_helpers(frozenset({proc}), request_only=True)[0]
    assert outcome["requested"] is (not denied) and not outcome.get("exited")
    assert observed == groups == [proc.pid]
    assert signals == [(proc.pid, signal.SIGTERM if graceful else signal.SIGKILL)]
    assert not proc._waitpid_lock.locked()
    if denied:
        assert "unconfirmed" in outcome["error"]


@pytest.mark.parametrize("state", ("exited", "lost-child", "different-group", "unreadable-group"))
def test_owned_ssh_stop_does_not_signal_without_a_live_child_in_its_own_group(monkeypatch, state):
    proc = _MeasuredChild(12345)

    def observe(pid, _flags):
        assert pid == proc.pid
        if state == "lost-child":
            raise ChildProcessError("child custody lost")
        return (pid, 0) if state == "exited" else (0, 0)

    def group_id(pid):
        assert pid == proc.pid
        assert state in {"different-group", "unreadable-group"}, "invalid child must not trigger a group lookup"
        if state == "unreadable-group":
            raise PermissionError("group id unavailable")
        return pid + 1

    monkeypatch.setattr(peer_ssh_exec, "observe_child_exit", observe)
    monkeypatch.setattr(platform_layer.os, "getpgid", group_id)
    monkeypatch.setattr(platform_layer.os, "killpg", lambda *_: pytest.fail("unauthorized group signal"))
    outcome = peer_ssh_exec.request_owned_ssh_stop(proc)
    assert outcome["requested"] is False
    assert outcome.get("exited", False) is (state == "exited")
    assert not proc._waitpid_lock.locked()


@pytest.mark.skipif(os.name == "nt", reason="SSH peer holders require POSIX")
def test_teardown_never_unlinks_or_releases_unconfirmed_master_or_helpers(tmp_path, monkeypatch):
    holder = peer_ssh.PeerSshHolder(link_id="test", alias="box", local_dir=tmp_path,
                                    remote_door_dir="/tmp/p", next_session=lambda: "", drive_root=tmp_path)
    master, helper, foreign = (_MeasuredChild(n) for n in (21, 22, 23))
    helper._peer_ssh_holder, foreign._peer_ssh_holder = holder, object()
    holder._current_proc = master
    monkeys = []
    monkeypatch.setattr(peer_ssh_exec, "_ACTIVE_SUBPROCS", frozenset({helper, foreign}))
    monkeypatch.setattr(peer_ssh_exec, "request_owned_ssh_stop", lambda p, **kw: monkeys.append(p.pid))
    monkeypatch.setattr(peer_ssh_exec, "retire_custody_row", lambda *a: None)
    monkeypatch.setattr(peer_ssh_exec, "teardown_master", lambda p, **kw: p.returncode is not None)
    monkeypatch.setattr(holder, "_cleanup_local_sockets", lambda: monkeys.append("unlink"))
    holder.request_stop()
    assert monkeys == [21, 22]
    assert not holder._teardown_master(master, graceful=False) and holder._current_proc is master
    master.returncode = 0
    assert not holder._teardown_master(master, graceful=False) and holder._current_proc is master
    helper.returncode = 0
    assert holder._teardown_master(master, graceful=False) and holder._current_proc is None
    assert monkeys == [21, 22, 22, 22, 22, "unlink"] and peer_ssh_exec.active_helpers() == {foreign}
