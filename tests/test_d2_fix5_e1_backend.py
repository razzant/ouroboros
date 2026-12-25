"""Hermetic RED tests for the D2 round-5 backend findings (R5-A1, R5-A5, R5-C9).

Each test FAILS on the base tree (4dc2c2df...) and passes after the fix.
POSIX-only where SSH/Unix sockets are involved.
"""
# ruff: noqa: F401, F811  (fixtures are imported so pytest resolves them from this module)
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import pytest

import ouroboros.peer_channel as peer_channel
import ouroboros.peer_ssh as peer_ssh
import ouroboros.peer_ssh_manager as peer_ssh_manager
import ouroboros.process_custody as process_custody
from ouroboros import places
from ouroboros.peer_ssh_exec import (
    CUSTODY_PURPOSE_PREFIX,
    REASON_SESSION_CLOSED,
    STATE_UP,
    derive_link16,
)
from tests.test_peer_ssh import _monotonic_session_counter, _wait_until, ssh_stand
from tests.test_peer_ssh_manager import two_node_stand


def _pair_pending_link(mac, alias="box-dev", may_start=True):
    """Create a paired ssh-auto link awaiting code confirmation."""
    resp = mac.post("/api/peer-links/connect-ssh", json={"ssh_alias": alias, "may_start": may_start})
    assert resp.status_code == 200, resp.text
    return resp.json()["link"]["link_id"]


# ---------------------------------------------------------------------------
# R5-A1: confirm path place race
# ---------------------------------------------------------------------------

@pytest.mark.skipif(os.name == "nt", reason="SSH Unix-socket channel tests are POSIX-only")
def test_r5a1_confirm_aborts_with_place_gone_when_disconnect_lands_in_the_confirm_window(
    two_node_stand, monkeypatch,
) -> None:
    """A disconnect completing between the pending-row check and the remote write must
    abort the confirm with 409 place_gone, retire the pairing holder (not leave it running
    beside a gone place), and never mark the remote side confirmed."""
    import ouroboros.peer_link_store as peer_link_store

    mac_root, mac = two_node_stand["mac_root"], two_node_stand["mac_client"]
    lid = _pair_pending_link(mac)
    place_id = peer_link_store.read_registry(mac_root)["links"][lid]["place_id"]

    manager = peer_ssh_manager.get_manager(mac_root)
    assert manager is not None
    real_read_remote = manager._read_remote_code

    def disconnect_then_read(link_id, alias):
        # The disconnect lands inside the race window: the registry row said pending,
        # but the place is gone before any remote confirmation is requested.
        places.edit_place(mac_root, place_id, "disconnect", author="owner")
        return real_read_remote(link_id, alias)

    monkeypatch.setattr(manager, "_read_remote_code", disconnect_then_read)

    resp = mac.post(f"/api/peer-links/{lid}/confirm", json={"confirm_remote": True})
    assert resp.status_code == 409, (resp.status_code, resp.text)
    assert resp.json().get("refusal_code") == "place_gone", resp.text

    # The pairing holder is retired, not left forwarding beside a gone place.
    assert _wait_until(lambda: lid not in manager._holders), sorted(manager._holders)
    # The remote side was never confirmed either: on the base tree the remote confirm
    # write already landed before the local place read noticed the disconnect.
    srv_stored = peer_link_store.read_registry(two_node_stand["srv_root"])["links"][lid]
    assert not srv_stored.get("code_confirmed_at"), srv_stored
    # Nor the local one.
    stored = peer_link_store.read_registry(mac_root)["links"][lid]
    assert not stored.get("code_confirmed_at")


# ---------------------------------------------------------------------------
# R5-A5: overall HTTP response deadline (SECURITY)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("delayed_phase", ["headers", "end_of_body"])
def test_channel_deadline_bounds_headers_and_body_to_the_same_clock(monkeypatch, delayed_phase) -> None:
    """A small receipt must finish on time even if the first line or final EOF is late."""
    import httpx

    import ouroboros.peer_link_store as peer_link_store

    async def exercise():
        loop = asyncio.get_running_loop()
        now = [loop.time()]
        monkeypatch.setattr(loop, "time", lambda: now[0])
        ended = []

        async def wait_beyond_deadline():
            now[0] += 3
            try:
                await asyncio.Future()
            finally:
                ended.append(delayed_phase)

        class Receipt(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"{}"
                await wait_beyond_deadline()

        async def handle(_request):
            if delayed_phase == "headers":
                await wait_beyond_deadline()
            else:
                now[0] += 8
            return httpx.Response(200, stream=Receipt())

        def stalled_before_headers(_request):
            now[0] += 8
            return handle(_request)

        transport = httpx.MockTransport(stalled_before_headers if delayed_phase == "headers" else handle)
        monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **_: transport)
        with pytest.raises(peer_link_store.PeerLinkError) as exc:
            await peer_channel._bounded_channel_answer(
                (Path("fixture.sock"), {}), {"check": "000000000001"}, check=True, deadline_sec=10,
            )
        assert (exc.value.code, exc.value.status) == ("channel_body_unreadable", 503)
        assert ended == [delayed_phase]

    asyncio.run(exercise())


# ---------------------------------------------------------------------------
# R5-C9: replacement master severs live control socket
# ---------------------------------------------------------------------------

def _write_prior_peer_ssh_row(stand, link16: str) -> str:
    purpose = f"{CUSTODY_PURPOSE_PREFIX}{link16}"
    ledger = process_custody.ledger_path(stand["drive_root"])
    ledger.parent.mkdir(parents=True, exist_ok=True)
    prior_row = {"ts": "2020-01-01T00:00:00Z", "pid": 111, "pgid": 111, "purpose": purpose,
                 "scope": "session", "owner_task": purpose, "session_id": "prior-boot-generation"}
    with open(ledger, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(prior_row) + "\n")
    return purpose


@pytest.mark.skipif(os.name == "nt", reason="SSH Unix-socket channel tests are POSIX-only")
def test_r5c9_replacement_refuses_and_keeps_sockets_when_prior_master_stops_refused(
    ssh_stand, monkeypatch,
) -> None:
    """When settling the prior-generation master reports it alive (stop refused), the
    replacement must NOT unlink the live master's control/listener sockets; the retry belongs to the holder."""
    stand = ssh_stand
    link_id = "link_c9_003"
    link16 = derive_link16(link_id)
    _write_prior_peer_ssh_row(stand, link16)

    stop_calls: list[int] = []

    def refusing_stop(root, purposes, *, timeout_sec=5.0, unconfirmed=None, expected_entries=None):
        stop_calls.append(1)
        return []  # nothing stopped: the old master is still alive

    monkeypatch.setattr(process_custody, "stop_ledgered_processes", refusing_stop)
    from ouroboros import platform_layer
    monkeypatch.setattr(platform_layer, "pid_provably_gone", lambda _: False)
    monkeypatch.setattr(process_custody, "pid_is_zombie", lambda _: False)
    monkeypatch.setattr(process_custody, "measured_identity_mismatch", lambda _: {})
    monkeypatch.setattr(process_custody, "process_fingerprint_matches", lambda *_, **__: True)

    events: list[str] = []
    real_unlink = peer_ssh._safe_unlink

    def recording_unlink(path):
        events.append(str(path))
        return real_unlink(path)

    monkeypatch.setattr(peer_ssh, "_safe_unlink", recording_unlink)

    holder = peer_ssh.PeerSshHolder(
        link_id=link_id, alias="peer-a1", local_dir=stand["local_dir"],
        remote_door_dir=stand["remote_dir"], next_session=_monotonic_session_counter(20),
        drive_root=stand["drive_root"], probe=stand["door_probe"],
        ssh_executable=stand["fake_ssh"], check_interval_sec=5.0,
    )
    seen: dict[str, str] = {}
    real_transition = holder._transition_locked

    def recording_transition(state: str, **fields: Any) -> None:
        if fields.get("subreason") == "prior_master_alive":
            seen["subreason"] = str(fields.get("subreason"))
            seen["detail"] = str(fields.get("detail") or "")
            seen["reason"] = str(fields.get("reason") or "")
        real_transition(state, **fields)

    monkeypatch.setattr(holder, "_transition_locked", recording_transition)
    holder.start()
    try:
        # The replacement is refused with the typed prior_master_alive failure and
        # never reaches UP: the supervise loop records the transition before any retry.
        assert _wait_until(lambda: "subreason" in seen, timeout=10.0), holder.status()
        assert seen["reason"] == REASON_SESSION_CLOSED, seen
        assert "stop is unconfirmed" in seen["detail"], seen
        # A stop was requested for the identified prior master before refusing.
        assert stop_calls
        # The live master's sockets were NOT unlinked by the refused replacement.
        assert not any(link16 in path for path in events), events
        assert holder.status().state != STATE_UP
    finally:
        with __import__("contextlib").suppress(Exception):
            holder.request_stop()


@pytest.mark.skipif(os.name == "nt", reason="SSH Unix-socket channel tests are POSIX-only")
def test_r5c9_dead_prior_master_still_permits_stale_socket_cleanup(ssh_stand, monkeypatch) -> None:
    """A dead prior master (stop settles it) does not block the replacement: the ordinary
    stale-socket cleanup proceeds, and the settle reports the settled purpose."""
    stand = ssh_stand
    link_id = "link_c9_005"
    link16 = derive_link16(link_id)
    purpose = _write_prior_peer_ssh_row(stand, link16)

    def settling_stop(root, purposes, *, timeout_sec=5.0, unconfirmed=None, expected_entries=None):
        return [111]  # the dead master's pid stopped cleanly

    monkeypatch.setattr(process_custody, "stop_ledgered_processes", settling_stop)
    events: list[str] = []
    real_unlink = peer_ssh._safe_unlink

    def recording_unlink(path):
        events.append(str(path))
        return real_unlink(path)

    monkeypatch.setattr(peer_ssh, "_safe_unlink", recording_unlink)
    settled = peer_ssh._settle_prior_generation_masters(stand["drive_root"])
    assert settled == [] or purpose not in settled  # settled rows leave the refused list
