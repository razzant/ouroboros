"""The opener of a v3 link (ouroboros/peer_opener_tls.py, peer_ssh_tls.py, peer_ssh_manager.py): any installation links
to a host that issues v3 invitations, today a Windows computer.

Over one SSH session the opener forwards ``-L`` to the host's TLS letters door on ``127.0.0.1`` and proves its pinned
certificate before anything else crosses it; then ``-R 127.0.0.1:0`` back to its own TLS door, whose port sshd chooses
and ssh prints. The introduction carries the opener's certificate and that port; the port is proposed to the host at
once, and the host uses it only after its own pinned check. The Windows host is emulated (tests/_peer_windows_host.py).
"""
from __future__ import annotations

import importlib
import os
import pathlib
import re
from types import SimpleNamespace

import pytest

from ouroboros import (
    peer_channel,
    peer_door,
    peer_link_store,
    peer_links,
    peer_ssh,
    peer_ssh_argv,
    peer_ssh_manager,
    peer_tls,
    platform_tcp_owner,
)
from ouroboros.install_identity import acting_as, recorded_id
from ouroboros.peer_links import PeerLinkError
from ouroboros.platform_layer import pid_is_alive
from tests._peer_windows_host import ALIAS, WindowsHost, wait_until, windows_host
from tests.test_peer_channel_tls import _CountingTlsServer, _loopback_listener

_POSIX = pytest.mark.skipif(os.name == "nt", reason="the emulated host needs a ControlMaster opener")
INTRODUCE, CHANNEL = "/api/peer-links/introduce", "/api/letters/channel"
LINK = "0123456789abcdef0123456789abcdef"


def _opener():
    return importlib.import_module("ouroboros.peer_opener_tls")


@pytest.fixture
def stand(tmp_path, monkeypatch):
    with windows_host(tmp_path, monkeypatch) as made:
        yield made


def _own_tls(stand: WindowsHost) -> dict:
    return peer_door.ensure_tls_door_running(stand.root)


# ── an introduction that starts on this side ──────────────────────────────────────────────────────────────────────


@_POSIX
@pytest.mark.parametrize("shell", ["cmd", "powershell"])
def test_connecting_to_a_windows_host_makes_a_v3_link_and_letters_cross_both_ways(stand: WindowsHost, shell: str) -> None:
    stand.set_state(remote_shell=shell)
    answer = stand.connect(own_label="Мак «Антон» & 50%")
    assert answer.status_code == 200, answer.text
    body = answer.json()
    link = body["link"]
    link_id = link["link_id"]
    assert (body["ssh_alias"], body["code_check"], link["transport"], link["channel_role"]) == (
        ALIAS, "pending", "channel", "opener")
    assert body["remote_code"] == link["code"] and "remote_read_refusal" not in body
    assert stand.commands() == ["probe", "invite", "show"]

    own = _own_tls(stand)
    row = stand.row(link_id)
    assert {key: row.get(key) for key in ("invite_version", "remote_door_port", "peer_door_cert_sha256",
                                          "own_door_cert_sha256", "remote_shell", "ssh_alias")} == {
        "invite_version": 3, "remote_door_port": stand.door_port, "peer_door_cert_sha256": stand.identity.cert_sha256,
        "own_door_cert_sha256": own["door_cert_sha256"], "remote_shell": shell, "ssh_alias": ALIAS}
    assert "remote_door_dir" not in row

    # Both ends of both forwards: the host's door and a port sshd chooses on 127.0.0.1, this side's Unix sockets.
    end = peer_channel.opener_socket_path(stand.root, link_id)
    assert stand.forwards() == [("-L", f"{end}:127.0.0.1:{stand.door_port}"),
                                ("-R", f"127.0.0.1:0:{own['socket_path']}")]

    # The sheet's later reads keep their contract (#4673): the code and the pending step.
    again = stand.client.post(f"/api/peer-links/{link_id}/remote-code", json={})
    assert again.status_code == 200 and again.json()["remote_code"] == link["code"]
    assert "ssh_pending_step" in again.json()

    done = stand.client.post(f"/api/peer-links/{link_id}/confirm", json={"confirm_remote": True})
    assert done.status_code == 200 and done.json()["code_check"] == "confirmed", done.text
    host_row = stand.host_row(link_id)
    assert host_row["code_confirmed_at"] and host_row["channel_role"] == "receiver"
    stand.wait_up(link_id)
    assert stand.letter(stand.root, link["place_id"], "to-windows") == "delivered"
    assert stand.letter(stand.host_root, host_row["place_id"], "from-windows") == "delivered"
    assert stand.commands().count("probe") == 1  # once per introduction


@_POSIX
def test_the_introduction_is_pinned_and_the_return_port_is_proposed_at_once(stand: WindowsHost) -> None:
    """Order: the pinned probe, the introduction with this door's certificate and the return port, then the proposal
    the host verifies; the opener's own session is in its row before the host asks for it."""
    sessions: list = []

    def at_the_host(entry: dict) -> None:
        if entry["path"] == CHANNEL:
            sessions.append([row.get("channel_session") for row in stand.links().values()])

    stand.open_door(hook=at_the_host)
    link = stand.connect().json()["link"]
    assert stand.door_calls()[:3] == [("HEAD", "/"), ("POST", INTRODUCE), ("POST", CHANNEL)]
    introduced, proposed = stand.bodies(INTRODUCE)[0], stand.bodies(CHANNEL)[0]
    row, host_row = stand.row(link["link_id"]), stand.host_row(link["link_id"])
    assert introduced["door_cert_sha256"] == _own_tls(stand)["door_cert_sha256"] == host_row["peer_door_cert_sha256"]
    assert proposed == {"session": introduced["session"], "return_port": introduced["return_port"]}
    assert sessions[0] == [proposed["session"]] == [row["channel_session"]]
    # Promoted while the owner still compares the codes: the check needs no confirmation.
    assert (host_row["channel_session"], host_row["channel_return_port"]) == (proposed["session"], proposed["return_port"])
    assert host_row["channel_return_verified_at"] and not host_row.get("code_confirmed_at")


@_POSIX
def test_the_six_digits_bind_both_certificates_the_inviters_first(stand: WindowsHost) -> None:
    body = stand.connect().json()
    link_id, introduced = body["link"]["link_id"], stand.bodies(INTRODUCE)[0]
    host_key = peer_links.link_view(stand.host_root, link_id)["code"]
    key_a = peer_links._sha256(_secret(stand.host_root, link_id))
    code = peer_links.link_code(link_id, recorded_id(stand.host_root), recorded_id(stand.root), key_a,
                                introduced["key_sha256"], cert_a=stand.identity.cert_sha256,
                                cert_b=_own_tls(stand)["door_cert_sha256"])
    assert code == body["link"]["code"] == body["remote_code"] == host_key


def _secret(root: pathlib.Path, link_id: str) -> str:
    with acting_as(root):
        return peer_link_store._read_secret(root, link_id)


@_POSIX
def test_a_host_door_with_another_certificate_gets_no_http_byte_no_return_forward_and_no_link(stand: WindowsHost) -> None:
    other = stand.other_identity()
    listener = _loopback_listener()
    stand.publish_door(listener.getsockname()[1], stand.identity.cert_sha256)
    with _CountingTlsServer(peer_tls.server_context(other), listener) as wrong:
        answer = stand.connect()
    assert (answer.status_code, answer.json()["refusal_code"]) == (502, "peer_cert_mismatch"), answer.text
    assert wrong.received == b"" and [flag for flag, _spec in stand.forwards()] == ["-L"]
    assert stand.links() == {} and stand.requests == []


@_POSIX
@pytest.mark.parametrize("printed", ["", "Allocated port 40123\n", "0\n", "70000\n", "40123\n40124\n", "-1\n", "٤٢\n"],
                         ids=["nothing", "words", "zero", "too-large", "two", "negative", "other-digits"])
def test_a_return_port_ssh_did_not_state_makes_no_link(stand: WindowsHost, printed: str) -> None:
    """``-R 127.0.0.1:0`` is useful only with the one port number ssh prints on stdout."""
    stand.set_state(printed_port=printed)
    answer = stand.connect()
    assert (answer.status_code, answer.json()["refusal_code"]) == (502, "forwarding_refused"), answer.text
    assert stand.links() == {} and ("POST", INTRODUCE) not in stand.door_calls()


@_POSIX
def test_a_pasted_v3_invitation_with_its_ssh_name_is_accepted_without_looking_at_the_shell(stand: WindowsHost) -> None:
    """Pasting needs no command there; the shell is looked at when the first command is needed."""
    with acting_as(stand.host_root):
        stand.monkeypatch.setattr(peer_links, "remote_invite_version", lambda: 3)
        stand.monkeypatch.setattr(peer_door, "ensure_tls_door_running", _host_door(stand))
        invite = peer_links.create_invite(stand.host_root, may_start=True, remote=True)["invite"]
    preview = stand.client.post("/api/peer-links/accept", json={"invite": invite, "preview": True}).json()
    assert preview["remote"] is True and preview["transport"] == "channel"
    accepted = stand.client.post("/api/peer-links/accept", json={"invite": invite, "ssh_alias": ALIAS, "may_start": False})
    assert accepted.status_code == 200, accepted.text
    link_id = accepted.json()["link_id"]
    assert stand.commands() == [] and stand.row(link_id)["invite_version"] == 3
    assert not stand.row(link_id).get("remote_shell")
    with acting_as(stand.host_root):
        peer_links.confirm(stand.host_root, link_id)
    assert stand.client.post(f"/api/peer-links/{link_id}/confirm", json={}).status_code == 200
    stand.wait_up(link_id)


def _host_door(stand: WindowsHost):
    """The host's own TLS door for the host root, this side's real one for the opener's."""
    real = peer_door.ensure_tls_door_running

    def door(root):
        if pathlib.Path(root) == stand.host_root:
            return {"listening": True, "door_port": stand.door_port, "door_cert_sha256": stand.identity.cert_sha256}
        return real(root)

    return door


@_POSIX
def test_a_v3_invitation_without_an_ssh_name_says_what_it_needs(stand: WindowsHost) -> None:
    with acting_as(stand.host_root):
        stand.monkeypatch.setattr(peer_links, "remote_invite_version", lambda: 3)
        stand.monkeypatch.setattr(peer_door, "ensure_tls_door_running", _host_door(stand))
        invite = peer_links.create_invite(stand.host_root, may_start=True, remote=True)["invite"]
    for extra in ({}, {"session": "00000000000a"}, {"session": "00000000000a", "ssh_alias": ALIAS}):
        refused = stand.client.post("/api/peer-links/accept", json={"invite": invite, "may_start": True, **extra})
        assert refused.status_code == 400 and "SSH name" in refused.json()["detail"], (extra, refused.text)
    assert stand.links() == {}


# ── the channel of a confirmed link ───────────────────────────────────────────────────────────────────────────────


@_POSIX
def test_a_confirmed_v3_link_returns_after_this_side_restarts(stand: WindowsHost) -> None:
    link_id = stand.linked()
    before = stand.host_row(link_id)
    stand.forget_ssh_rows()
    stand.requests.clear()
    stand.restart_manager()
    stand.wait_up(link_id)
    after = stand.host_row(link_id)
    assert int(after["channel_session"], 16) > int(before["channel_session"], 16)
    assert after["channel_session"] == stand.row(link_id)["channel_session"]
    assert stand.door_calls()[:2] == [("HEAD", "/"), ("POST", CHANNEL)]
    assert stand.bodies(CHANNEL)[0] == {"session": after["channel_session"], "return_port": after["channel_return_port"]}
    assert stand.commands() == []  # the known port answered: nothing to ask the host over SSH
    assert stand.letter(stand.host_root, after["place_id"], "after-the-restart") == "delivered"


@_POSIX
def test_a_host_door_on_a_new_port_is_found_again_over_ssh(stand: WindowsHost) -> None:
    """A Windows host's door takes a fresh port at every start; its certificate stays."""
    link_id = stand.linked()
    stand.stop_manager()
    old, new = stand.door_port, stand.open_door()
    assert old != new == stand.door_port and stand.row(link_id)["remote_door_port"] == old
    stand.forget_ssh_rows()
    stand.restart_manager()
    stand.wait_up(link_id)
    assert stand.row(link_id)["remote_door_port"] == new and stand.commands() == ["door"]
    end = peer_channel.opener_socket_path(stand.root, link_id)
    ends = [spec for flag, spec in stand.forwards() if flag == "-L"]
    assert ends[0] == f"{end}:127.0.0.1:{old}" and ends[-1] == f"{end}:127.0.0.1:{new}"
    assert [flag for flag, _spec in stand.forwards()].count("-R") == 1  # only after the pinned door answered
    assert stand.letter(stand.host_root, stand.host_row(link_id)["place_id"], "on-the-new-port") == "delivered"


@_POSIX
def test_a_live_link_follows_the_host_door_to_its_new_port(stand: WindowsHost) -> None:
    """The host restarts under a running opener: the channel comes back by itself, without a Reconnect."""
    link_id = stand.linked()
    manager = peer_ssh_manager.get_manager(stand.root)
    stand.open_door()
    manager._holders[link_id].holder.kick()
    wait_until(lambda: stand.row(link_id)["remote_door_port"] == stand.door_port, "the new port was not recorded")
    stand.wait_up(link_id)
    assert stand.letter(stand.host_root, stand.host_row(link_id)["place_id"], "followed") == "delivered"


@_POSIX
def test_a_host_that_reports_another_certificate_stops_the_link_and_writes_nothing(stand: WindowsHost) -> None:
    link_id = stand.linked()
    stand.stop_manager()
    before = stand.row(link_id)
    stand.open_door(stand.other_identity())
    stand.forget_ssh_rows()
    stand.requests.clear()
    stand.restart_manager()
    channel = wait_until(lambda: (c := stand.channel(link_id)).get("reason") == "peer_cert_mismatch" and c)
    assert channel["state"] == "failed" and channel["next_retry_at"] is None
    after = stand.row(link_id)
    assert {key: after[key] for key in ("remote_door_port", "peer_door_cert_sha256")} == {
        key: before[key] for key in ("remote_door_port", "peer_door_cert_sha256")}
    assert stand.requests == [] and "-R" not in [flag for flag, _spec in stand.forwards()]


@_POSIX
def test_a_host_whose_door_is_closed_is_tried_again(stand: WindowsHost) -> None:
    """No running door, then a door on another port: the first is an ordinary wait, the second is found."""
    link_id = stand.linked()
    stand.stop_manager()
    old = stand.door_port
    stand.close_door()
    stand.publish_door(0, stand.identity.cert_sha256)
    stand.restart_manager()
    channel = wait_until(lambda: (c := stand.channel(link_id)).get("reason") == "remote_door_unreachable" and c)
    assert channel["next_retry_at"] is not None and stand.row(link_id)["remote_door_port"] == old
    stand.open_door()
    stand.wait_up(link_id)
    assert stand.row(link_id)["remote_door_port"] == stand.door_port


@_POSIX
def test_a_return_path_the_host_cannot_verify_is_tried_again_until_it_can(stand: WindowsHost) -> None:
    link_id = stand.linked()
    stand.stop_manager()
    stand.set_state(return_broken=True)
    stand.restart_manager()
    channel = wait_until(lambda: (c := stand.channel(link_id)).get("subreason") == "channel_return_unverified" and c)
    assert channel["reason"] == "session_closed" and not stand.row(link_id).get("remote_unknown_at")
    stand.set_state(return_broken=False)
    stand.wait_up(link_id)


@_POSIX
def test_a_return_port_open_beyond_loopback_is_not_used_and_is_tried_again(stand: WindowsHost) -> None:
    link_id = stand.linked()
    stand.stop_manager()
    before = stand.host_row(link_id)
    stand.monkeypatch.setattr(platform_tcp_owner, "port_is_loopback_only", lambda _port: False)
    stand.restart_manager()
    channel = wait_until(lambda: (c := stand.channel(link_id)).get("subreason") == "gateway_ports_exposed" and c)
    assert channel["reason"] == "session_closed"
    assert stand.host_row(link_id)["channel_return_port"] == before["channel_return_port"]
    stand.monkeypatch.setattr(platform_tcp_owner, "port_is_loopback_only", lambda _port: True)
    stand.wait_up(link_id)


@_POSIX
def test_an_exposed_return_port_on_first_introduction_stops_that_ssh_and_refuses_connect(stand: WindowsHost) -> None:
    """When the host refuses the first return port as exposed beyond loopback, Connect returns gateway_ports_exposed,
    stops that SSH session at once, leaves no holder or return port promoted, and keeps the pending introduction."""
    stand.monkeypatch.setattr(platform_tcp_owner, "port_is_loopback_only", lambda _port: False)
    answer = stand.connect()
    assert answer.status_code == 409, answer.text
    body = answer.json()
    assert body["refusal_code"] == "gateway_ports_exposed"
    assert ALIAS in body["detail"] and "GatewayPorts no" in body["detail"]

    masters = [row["pid"] for row in stand.ssh_rows() if row["kind"] == "master"]
    assert masters
    wait_until(lambda: not any(pid_is_alive(pid) for pid in masters), "the exposed SSH session stayed alive")
    assert peer_ssh_manager.get_manager(stand.root)._holders == {}
    assert "show" not in stand.commands()

    links = stand.links()
    assert len(links) == 1
    link_id, row = next(iter(links.items()))
    assert not row.get("code_confirmed_at") and not row.get("channel_announce_seq")
    assert not peer_channel.opener_socket_path(stand.root, link_id).exists()
    host_row = stand.host_row(link_id)
    assert not host_row.get("code_confirmed_at") and not host_row.get("channel_return_port")
    assert not host_row.get("channel_return_verified_at")

    # Once GatewayPorts is fixed, Connect resumes that pending introduction and confirming brings the channel up.
    stand.monkeypatch.setattr(platform_tcp_owner, "port_is_loopback_only", lambda _port: True)
    resumed = stand.connect()
    assert (resumed.status_code, resumed.json()["refusal_code"], resumed.json()["link_id"]) == (
        409, "link_already_pending", link_id)
    done = stand.client.post(f"/api/peer-links/{link_id}/confirm", json={"confirm_remote": True})
    assert done.status_code == 200, done.text
    stand.wait_up(link_id)
    assert stand.letter(stand.host_root, stand.host_row(link_id)["place_id"], "after-gateway-fix") == "delivered"


@_POSIX
def test_an_exposed_return_port_on_manual_v3_accept_stops_that_ssh_and_refuses(stand: WindowsHost) -> None:
    """A pasted v3 invitation with an exposed return port stops its pairing SSH and refuses with the same code."""
    with acting_as(stand.host_root):
        stand.monkeypatch.setattr(peer_links, "remote_invite_version", lambda: 3)
        stand.monkeypatch.setattr(peer_door, "ensure_tls_door_running", _host_door(stand))
        invite = peer_links.create_invite(stand.host_root, may_start=True, remote=True)["invite"]
    stand.monkeypatch.setattr(platform_tcp_owner, "port_is_loopback_only", lambda _port: False)
    refused = stand.client.post("/api/peer-links/accept", json={"invite": invite, "ssh_alias": ALIAS, "may_start": True})
    assert refused.status_code == 409 and refused.json()["refusal_code"] == "gateway_ports_exposed", refused.text
    masters = [row["pid"] for row in stand.ssh_rows() if row["kind"] == "master"]
    assert masters
    wait_until(lambda: not any(pid_is_alive(pid) for pid in masters), "the manual pairing SSH stayed alive")
    assert peer_ssh_manager.get_manager(stand.root)._holders == {}
    link_id = peer_links.parse_invite(invite)["link_id"]
    assert not stand.row(link_id).get("code_confirmed_at")
    assert not stand.host_row(link_id).get("channel_return_port")


@_POSIX
def test_a_host_that_removed_the_link_ends_it_here(stand: WindowsHost) -> None:
    link_id = stand.linked()
    stand.stop_manager()
    with acting_as(stand.host_root):
        peer_links.revoke(stand.host_root, link_id)
    stand.restart_manager()
    wait_until(lambda: stand.row(link_id).get("remote_unknown_at"), "the link was not marked unknown there")


@_POSIX
def test_they_differ_removes_a_v3_link_on_both_computers(stand: WindowsHost) -> None:
    link_id = stand.connect().json()["link"]["link_id"]
    removed = stand.client.post(f"/api/peer-links/{link_id}/revoke", json={"revoke_remote": True, "expect_pending": True})
    assert removed.status_code == 200 and removed.json()["remote_revoked"] is True, removed.text
    assert stand.host_row(link_id)["revoked_at"] and stand.commands()[-1] == "revoke"


@_POSIX
def test_the_owners_reconnect_and_a_shutdown_treat_a_v3_link_like_any_other(stand: WindowsHost) -> None:
    link_id = stand.linked()
    again = stand.client.post(f"/api/peer-links/{link_id}/reconnect", json={})
    assert again.status_code == 200 and again.json()["link"]["channel"]["state"] == "up", again.text
    masters = [row["pid"] for row in stand.ssh_rows() if row["kind"] == "master"]
    assert masters and pid_is_alive(masters[-1])
    stand.stop_manager()
    wait_until(lambda: not any(pid_is_alive(pid) for pid in masters), "an ssh process outlived the shutdown")


@_POSIX
def test_a_v3_link_lives_on_its_tls_door_while_the_plain_door_is_down(stand: WindowsHost) -> None:
    """A v3 link never uses this side's plain letters door. With only that door down, Circles still shows its
    channel up, Reconnect and a fresh manager restart keep it up, and letters cross; when its TLS door is down,
    Circles reports the TLS door's error even while the plain door listens."""
    link_id = stand.linked()
    plain = peer_channel.door_status(stand.root)
    tls = dict(plain["tls"])
    peer_channel.register_door_status(stand.root, listening=False, error_code="peer_door_bind_failed",
                                      error="the plain letters door ended")
    try:
        assert stand.channel(link_id)["state"] == "up", stand.channel(link_id)
        again = stand.client.post(f"/api/peer-links/{link_id}/reconnect", json={})
        assert again.status_code == 200 and again.json()["link"]["channel"]["state"] == "up", again.text
        assert stand.letter(stand.host_root, stand.host_row(link_id)["place_id"], "plain-door-down") == "delivered"
        stand.restart_manager()
        stand.wait_up(link_id)
        assert stand.channel(link_id)["state"] == "up", stand.channel(link_id)
        assert stand.letter(stand.host_root, stand.host_row(link_id)["place_id"], "restart-plain-down") == "delivered"
        peer_channel.register_door_status(stand.root, listening=True, door_dir=plain["door_dir"],
                                          socket_path=plain["socket_path"])
        peer_channel.register_tls_door_status(stand.root, listening=False, error_code="peer_door_tls_invalid",
                                              error="the door key could not be read")
        down = stand.channel(link_id)
        assert (down["state"], down["reason"], down["error_code"]) == (
            "stopped", "door_not_running", "peer_door_tls_invalid"), down
    finally:
        peer_channel.register_door_status(stand.root, listening=True, door_dir=plain["door_dir"],
                                          socket_path=plain["socket_path"])
        peer_channel.register_tls_door_status(
            stand.root, listening=tls["listening"], door_port=tls["door_port"], socket_path=tls["socket_path"],
            door_cert_sha256=tls["door_cert_sha256"], transport=tls["transport"],
            error_code=tls["error_code"], error=tls["error"])


# ── which rows hold a channel ─────────────────────────────────────────────────────────────────────────────────────

_V3 = {"transport": "channel", "channel_role": "opener", "ssh_alias": "pc", "code_confirmed_at": "2026-12-08",
       "invite_version": 3, "remote_door_port": 41000, "peer_door_cert_sha256": "c" * 64}
_V2 = {"transport": "channel", "channel_role": "opener", "ssh_alias": "pc", "code_confirmed_at": "2026-12-08",
       "remote_door_dir": "/run/user/1000/ouroboros-peer"}


@pytest.mark.parametrize("row,held", [
    (_V3, True),
    (_V2, True),
    ({**_V2, "invite_version": 2}, True),
    ({**_V3, "remote_door_port": 0}, False),
    ({**_V3, "remote_door_port": "41000"}, False),
    ({**_V3, "peer_door_cert_sha256": ""}, False),
    ({**_V3, "peer_door_cert_sha256": "not a digest"}, False),
    ({**_V3, "remote_door_dir": "/run/user/1000/ouroboros-peer", "remote_door_port": 0}, False),
    ({key: value for key, value in _V3.items() if key != "invite_version"}, False),
    ({**_V3, "ssh_alias": ""}, False),
], ids=["v3", "v2", "v2-named", "v3-no-port", "v3-text-port", "v3-no-cert", "v3-bad-cert", "v3-with-a-directory",
        "unversioned-v3", "v3-no-alias"])
def test_an_opener_row_holds_a_channel_when_its_version_names_the_host_door(tmp_path, monkeypatch, row, held) -> None:
    manager = peer_ssh_manager._PeerSshManager(tmp_path)
    monkeypatch.setattr(manager, "_panic_in_progress", lambda: False)
    place = SimpleNamespace(connector=peer_links.CONNECTOR, state="active")
    assert manager._is_eligible_permanent(row, place, "on") is held
    if held:
        manager._validate_reconnect(row)
    else:
        with pytest.raises(PeerLinkError) as refused:
            manager._validate_reconnect(row)
        assert refused.value.code == "peer_channel_refused"


# ── the ends of the forwards ──────────────────────────────────────────────────────────────────────────────────────


def test_a_v2_forward_keeps_its_exact_arguments() -> None:
    """Green before and after: a macOS or Linux host's forwards are those of every earlier version."""
    common = ["-F", "/dev/null", "-S", "/tmp/d/m.sock", "-o", "LogLevel=VERBOSE", "-o", "ForwardAgent=no", "-o",
              "ForwardX11=no", "-o", "Tunnel=no", "-o", "PermitLocalCommand=no", "-o", "BatchMode=yes", "-o",
              "ExitOnForwardFailure=yes", "-O", "forward"]
    for flag, listener, target in (("-L", "/tmp/d/l-1.sock", "/run/o/door.sock"), ("-R", "/run/o/r-1.sock", "/tmp/d/door.sock")):
        assert peer_ssh_argv.build_forward_argv("ssh", control_socket="/tmp/d/m.sock", alias="box", direction=flag,
                                                listener=listener, target=target) == [
            "ssh", *common, flag, f"{listener}:{target}", "box"]
    windows = peer_ssh_argv.build_windows_tunnel_argv(
        "ssh.exe", alias="lab-peer", local_port=50111, remote_door_sock="/run/o/door.sock",
        remote_return_sock="/run/o/r-0123456789abcdef-0000000000a1.sock", local_door_port=50222, client_version=(9, 5))
    assert [arg for arg in windows if arg != "-o"] == [
        "ssh.exe", "-N", "-T", "-v", "ForkAfterAuthentication=no", "SessionType=none", "RemoteCommand=none",
        "RequestTTY=no", "LogVerbose=none", "ControlMaster=no", "ControlPath=none", "ControlPersist=no",
        "ClearAllForwardings=no", "ForwardAgent=no", "ForwardX11=no", "Tunnel=no", "PermitLocalCommand=no",
        "BatchMode=yes", "StrictHostKeyChecking=yes", "ExitOnForwardFailure=no", "ConnectTimeout=10",
        "ServerAliveInterval=15", "ServerAliveCountMax=3", "-L", "127.0.0.1:50111:/run/o/door.sock", "-R",
        "/run/o/r-0123456789abcdef-0000000000a1.sock:127.0.0.1:50222", "lab-peer"]


def test_a_v3_windows_tunnel_names_only_the_literal_loopback_address() -> None:
    build = peer_ssh_argv.build_windows_tls_tunnel_argv
    argv = build("ssh.exe", alias="pc", local_port=50111, remote_door_port=41000, local_door_port=50222,
                 client_version=(9, 5))
    v2 = peer_ssh_argv.build_windows_tunnel_argv("ssh.exe", alias="pc", local_port=50111, remote_door_sock="/d/door.sock",
                                                 remote_return_sock="/d/r.sock", local_door_port=50222,
                                                 client_version=(9, 5))
    assert argv[-5:] == ["-L", "127.0.0.1:50111:127.0.0.1:41000", "-R", "127.0.0.1:0:127.0.0.1:50222", "pc"]
    assert argv[:-5] == v2[:-5]  # the same options as every Windows tunnel
    good = {"local_port": 50111, "remote_door_port": 41000, "local_door_port": 50222}
    for name in good:
        for bad in (0, -1, 65536, "41000", True, None, 41000.0):
            with pytest.raises(ValueError):
                build("ssh.exe", alias="pc", **{**good, name: bad})
    with pytest.raises(ValueError):
        build("ssh.exe", alias="pc", **{**good, "local_port": 50222})


@pytest.mark.parametrize("text", ["localhost:41000", "[::1]:41000", "::1:41000", "0.0.0.0:41000", "*:41000", "41000",
                                  "127.0.0.2:41000", "127.0.0.1:", "127.0.0.1:0", "127.0.0.1:65536", "127.0.0.1:041",
                                  "127.0.0.1:4 1", "pc:41000", "/run/o/door.sock", "127.0.0.1:41000\n", ""])
def test_a_v3_end_is_a_numbered_port_on_127_0_0_1_or_it_is_refused(text: str) -> None:
    assert peer_ssh_argv.loopback_end("127.0.0.1:41000") == "127.0.0.1:41000"
    assert peer_ssh_argv.loopback_end("127.0.0.1:0", allocate=True) == "127.0.0.1:0"
    with pytest.raises(ValueError):
        peer_ssh_argv.loopback_end(text)


def test_an_empty_introduction_shares_no_mapping_that_can_be_changed() -> None:
    """The empty parts of one introduction are not the same changeable objects as those of every other."""
    first, second = _opener().Introduction(), _opener().Introduction()
    for name in ("certs", "row", "body"):
        with pytest.raises(TypeError):
            getattr(first, name)["changed"] = "here"
        assert dict(getattr(second, name)) == {} and not getattr(second, name)


# ── words ─────────────────────────────────────────────────────────────────────────────────────────────────────────


def test_nothing_says_that_a_windows_computer_cannot_take_part() -> None:
    """The refusals and the copy of the version in which Windows only opened links are gone from the links' own files."""
    repo = pathlib.Path(__file__).resolve().parents[1]
    gone = re.compile("|".join(("two " + "Windows", "Windows " + "cannot host", "cannot host " + "the channel",
                                "which cannot " + "host", "remote_is_" + "windows", "REMOTE_IS_" + "WINDOWS",
                                "requires macOS " + "or Linux", "never hosts " + "the invitation")))
    files = [path for pattern in ("ouroboros/**/*peer*.py", "tests/*peer*.py", "web/modules/*peer*.js",
                                  "web/modules/own_ouroboroses.js", "web/tests/*peer*.js", "docs/DESIGN.md",
                                  "docs/CLIENT_CONTRACT.md", "docs/architecture/12-*.md")
             for path in sorted(repo.glob(pattern))]
    assert {"peer_channel.py", "peer_intro.js", "own_ouroboroses.js", "DESIGN.md", "CLIENT_CONTRACT.md"} <= {
        path.name for path in files}
    assert [f"{path.relative_to(repo)}:{number}: {line.strip()[:120]}" for path in files
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1) if gone.search(line)] == []


@pytest.mark.parametrize("windows", [False, True])
def test_a_refused_forward_names_the_setting_whichever_kind_of_forward_it_was(monkeypatch, windows: bool) -> None:
    monkeypatch.setattr(peer_channel, "IS_WINDOWS", windows)
    error = peer_ssh_manager._ssh_failure_to_link_error("forwarding_refused", "disabled", "administratively prohibited",
                                                        alias="pc")
    assert error.code == "forwarding_refused" and "pc" in str(error)
    assert "AllowTcpForwarding" in str(error) and "AllowStreamLocalForwarding" in str(error)


def test_a_changed_certificate_is_named_when_a_holder_stops_on_it() -> None:
    error = peer_ssh_manager._ssh_failure_to_link_error("peer_cert_mismatch", "", "raw words", alias="pc")
    assert (error.code, error.status, error.raw_detail) == ("peer_cert_mismatch", 502, "raw words")
    assert "pc" in str(error) and "introduce" in str(error).lower()


# ── the proposal of a return port, without SSH ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("code,status", [("channel_return_unverified", 409), ("gateway_ports_exposed", 409),
                                         ("channel_session_stale", 409), ("channel_end_missing", 400),
                                         ("peer_channel_refused", 400), ("peer_links_unreadable", 503),
                                         ("channel_unreachable", 502)])
def test_no_refusal_of_a_proposed_port_parks_the_link(tmp_path, monkeypatch, code: str, status: int) -> None:
    """Each of them can pass: the same port is checked again at the next attempt, or sshd gives another one."""
    manager = peer_ssh_manager._PeerSshManager(tmp_path)

    def refuse(*_a, **_k):
        raise PeerLinkError(code, "not now", status)

    monkeypatch.setattr(_opener(), "propose_return", refuse)
    monkeypatch.setattr(peer_channel, "announce_channel", lambda *_a, **_k: pytest.fail("a v3 host takes no bare session"))
    monkeypatch.setattr(peer_channel, "check_channel", lambda *_a, **_k: pytest.fail("nothing to check yet"))
    stopped: list = []
    holder = SimpleNamespace(status=lambda: SimpleNamespace(subreason="", remote_code_check=""),
                             request_stop=lambda: stopped.append(1), set_last_check=lambda _mark: None)
    session = SimpleNamespace(link_id=LINK, session="00000000000a", remote_end="127.0.0.1:40123")
    failure = manager._observe_channel(holder, session, announce=True, fresh=True)
    assert failure is not None and failure.subreason == code and stopped == []
    assert failure.reason == ("remote_door_unreachable" if code == "channel_unreachable" else "session_closed")
    supervisor = peer_ssh.PeerSshHolder(link_id=LINK, alias="pc", local_dir=tmp_path, remote_door_dir="/d",
                                        next_session=lambda: "00000000000b", drive_root=tmp_path)
    monkeypatch.setattr(supervisor, "_should_exit", lambda: True)  # read the plan of the wait, without waiting
    supervisor._wait_after_failure(failure, immediate=False)
    assert (supervisor.status().state, supervisor.status().next_retry_at is not None) == ("failed", True)


def test_gateway_ports_exposed_on_first_return_stops_only_that_holder_and_refuses(tmp_path, monkeypatch) -> None:
    """Portable check: an exposed return port on first introduction terminates only that pairing holder and surfaces
    gateway_ports_exposed, while another link's holder stays untouched and other refusals keep the pairing holder."""
    manager = peer_ssh_manager._PeerSshManager(tmp_path)
    monkeypatch.setattr(manager, "sync_link", lambda _link_id: None)
    other_id = "fedcba9876543210fedcba9876543210"

    class _FakeHolder:
        def __init__(self) -> None:
            self.stopped = False

        def request_stop(self) -> None:
            self.stopped = True

        def stop(self, timeout_sec: float = 3.0) -> None:
            self.stopped = True

        def is_stopped(self) -> bool:
            return self.stopped

    door = _opener().HostDoor("c" * 64, 41000)
    pairing_holder, other_holder = _FakeHolder(), _FakeHolder()
    entry = peer_ssh_manager._ManagedHolder(LINK, "win-pc", door, pairing_holder, pairing=True)
    other = peer_ssh_manager._ManagedHolder(other_id, "other-pc", door, other_holder, pairing=False)
    manager._holders[LINK] = entry
    manager._holders[other_id] = other
    opened = _opener().OpenedChannel(session="00000000000a", return_port=40123, door_cert_sha256="d" * 64)

    def unverified(*_a, **_k):
        raise PeerLinkError("channel_return_unverified", "not yet", 409)

    monkeypatch.setattr(_opener(), "propose_return", unverified)
    manager._propose_first_return(LINK, entry, "win-pc", opened)
    assert not pairing_holder.stopped and LINK in manager._holders

    def exposed(*_a, **_k):
        raise PeerLinkError("gateway_ports_exposed", "port 40123 is not proven to listen on loopback only", 409)

    monkeypatch.setattr(_opener(), "propose_return", exposed)
    with pytest.raises(PeerLinkError) as refused:
        manager._propose_first_return(LINK, entry, "win-pc", opened)
    assert (refused.value.code, refused.value.status) == ("gateway_ports_exposed", 409)
    assert "win-pc" in str(refused.value) and "GatewayPorts no" in str(refused.value)
    assert "40123" in refused.value.raw_detail and "so SSH was stopped" in str(refused.value)
    assert pairing_holder.stopped and LINK not in manager._holders
    assert not other_holder.stopped and manager._holders.get(other_id) is other


def test_an_exposed_return_port_whose_ssh_has_not_ended_says_it_was_asked_to_stop(tmp_path, monkeypatch) -> None:
    """RR2: when the refused holder's SSH process does not confirm its end within the wait, the refusal says SSH was
    asked to stop (never that it stopped), and the holder keeps its reservation until that process has ended."""
    import threading

    manager = peer_ssh_manager._PeerSshManager(tmp_path)
    monkeypatch.setattr(manager, "sync_link", lambda _link_id: None)

    class _SlowHolder:
        def __init__(self) -> None:
            self.requested, self.ended = False, threading.Event()

        def request_stop(self) -> None:
            self.requested = True

        def stop(self, timeout_sec: float = 3.0) -> None:
            return None  # the wait ran out before the process ended

        def is_stopped(self) -> bool:
            return self.ended.is_set()

        def wait_for_stop(self) -> None:
            self.ended.wait(10)

    holder = _SlowHolder()
    entry = peer_ssh_manager._ManagedHolder(LINK, "win-pc", _opener().HostDoor("c" * 64, 41000), holder, pairing=True)
    manager._holders[LINK] = entry
    opened = _opener().OpenedChannel(session="00000000000a", return_port=40123, door_cert_sha256="d" * 64)

    def exposed(*_a, **_k):
        raise PeerLinkError("gateway_ports_exposed", "port 40123 is not proven to listen on loopback only", 409)

    monkeypatch.setattr(_opener(), "propose_return", exposed)
    with pytest.raises(PeerLinkError) as refused:
        manager._propose_first_return(LINK, entry, "win-pc", opened)
    text = str(refused.value)
    assert refused.value.code == "gateway_ports_exposed" and "asked to stop" in text and "SSH was stopped" not in text
    assert holder.requested and manager._holders.get(LINK) is entry
    holder.ended.set()
    assert wait_until(lambda: LINK not in manager._holders, "the holder kept its reservation after it ended")
