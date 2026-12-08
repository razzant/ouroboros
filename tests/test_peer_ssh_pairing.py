"""SSH introduction, confirmation and owner-door contract regressions with disposable peers."""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import peer_channel, peer_link_store, peer_links, peer_ssh, peer_ssh_manager, places
from ouroboros.gateway.peer_letters_api import peer_owner_routes
from ouroboros.gateway.schema import contract_document
from ouroboros.install_identity import acting_as
from ouroboros.peer_ssh_exec import PeerSshCommandResult
from tests import test_peer_ssh_manager

_POSIX = pytest.mark.skipif(os.name == "nt", reason="Requires local Unix sockets, using fake SSH")
two_node_stand = test_peer_ssh_manager.two_node_stand


def _connect(stand):
    reply = stand["mac_client"].post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": False})
    assert reply.status_code == 200, reply.text
    return reply.json()


def _pending(stand, link_id):
    for name in ("mac_root", "srv_root"):
        row = peer_link_store.read_registry(stand[name])["links"][link_id]
        assert not row.get("code_confirmed_at") and not row.get("revoked_at"), name


@pytest.fixture
def synthetic_pairing(tmp_path, monkeypatch):
    """Both registries and places are real; only the pairing transport and its receipt are doubled."""
    here, there = tmp_path / "here", tmp_path / "there"
    here.mkdir()
    there.mkdir()
    monkeypatch.setattr(peer_channel, "require_door_running", lambda _root: ("/synthetic/peer", "/synthetic/peer/door.sock"))
    monkeypatch.setattr(peer_channel, "verify_channel_socket", lambda _root, path, **_kw: path)
    monkeypatch.setattr(peer_channel, "opener_socket_path", lambda _root, _id: Path("/synthetic/peer/open.sock"))
    monkeypatch.setattr(peer_channel, "receiver_socket_path", lambda *_args: Path("/synthetic/peer/return.sock"))
    monkeypatch.setattr(peer_ssh_manager, "notify_link_changed", lambda *_args: None)
    with acting_as(there):
        invitation = peer_links.create_invite(there, may_start=True, remote=True)
    return here, there, invitation


@pytest.mark.parametrize("receipt", ["success", "refused", "lost"])
def test_synthetic_connect_receipt_owns_the_same_pair(synthetic_pairing, monkeypatch, receipt):
    here, there, invite = synthetic_pairing
    attempt, link_id, sends = "connect-" + "a" * 32, invite["link_id"], []

    def submit(_url, token, body, **_kw):
        sends.append(body["link_id"])
        if receipt == "refused":
            raise peer_link_store.PeerLinkError("introduce_refused", "typed refusal before the remote write", 502)
        with acting_as(there):
            response = peer_links.introduce(there, token, body, expected_remote=True)
        if receipt == "lost":
            raise peer_link_store.PeerLinkError("introduce_unreachable", "acknowledgement lost", 502)
        return response

    monkeypatch.setattr(peer_links, "_post_introduce", submit)
    with acting_as(here):
        peer_links.reserve_ssh_connect_attempt(here, attempt, "box-dev")
        assert peer_links.read_ssh_connect_attempt(here, attempt) == {"link": None}
        def accept():
            return peer_links.accept_invite(here, invite["invite"], ssh_alias="box-dev", may_start=False,
                                          _start_channel=lambda: "c" * 12, _ssh_auto=True, _connect_attempt=attempt)

        if receipt == "success":
            assert accept()["link_id"] == link_id
        else:
            with pytest.raises(peer_link_store.PeerLinkError) as exc:
                accept()
            assert exc.value.code == ("introduce_refused" if receipt == "refused" else "introduce_unreachable")
        link = peer_links.read_ssh_connect_attempt(here, attempt)["link"]
        assert link["link_id"] == link_id and link["remote_may_start"] is True
        assert bool(link["revoked_at"]) is (receipt == "refused")
        assert peer_link_store.token_path(here, link_id).exists() is (receipt != "refused")
        with pytest.raises(peer_link_store.PeerLinkError, match="Read this Connect attempt"):
            peer_links.reserve_ssh_connect_attempt(here, attempt, "box-dev")
        if receipt == "lost":
            assert link["ssh_pending_step"] == "introduce"
            assert places.place_records(here).peer(link["place_id"])["may_start"] is False
            with pytest.raises(peer_link_store.PeerLinkError, match="First check"):
                peer_links.confirm(here, link_id)
    with acting_as(there):
        remote = peer_links.introduction_view(there, link_id)
        assert (remote is None) is (receipt == "refused")
        if remote:
            assert remote["code"] == link["code"] and remote["remote_may_start"] is False
    assert sends == [link_id]


@pytest.mark.parametrize("recovery", ["complete", "local_remove", "changed_terms", "wrong_place"])
def test_synthetic_lost_confirm_ack_never_resends_or_revokes_remote(synthetic_pairing, monkeypatch, recovery):
    here, there, invite = synthetic_pairing
    link_id = invite["link_id"]

    def introduce(_url, token, body, **_kw):
        with acting_as(there):
            return peer_links.introduce(there, token, body, expected_remote=True)

    monkeypatch.setattr(peer_links, "_post_introduce", introduce)
    calls = []

    def remote(_self, lid, _alias, argv, **_kw):
        assert lid == link_id
        calls.append(argv[1])
        with acting_as(there):
            if argv[1] == "confirm":
                peer_links.confirm(there, lid)
                return PeerSshCommandResult(returncode=0, stdout="", stderr="")  # reply body lost after write
            assert argv[1] == "show"
            view = peer_links.link_view(there, lid)
            if view["code_check"] == "confirmed" and recovery == "changed_terms":
                view["remote_may_start"] = True
            elif view["code_check"] == "confirmed" and recovery == "wrong_place":
                view["peer"] = None
            return PeerSshCommandResult(returncode=0, stdout=json.dumps({"link": view}), stderr="")

    monkeypatch.setattr(peer_ssh_manager._PeerSshManager, "_run_remote_for_link", remote)
    manager = peer_ssh_manager._PeerSshManager(here)
    with acting_as(here):
        peer_links.accept_invite(here, invite["invite"], ssh_alias="box-dev", may_start=False,
                               _start_channel=lambda: "d" * 12, _ssh_auto=True)
        with pytest.raises(peer_link_store.PeerLinkError) as lost:
            manager.confirm_with_remote(link_id, confirm_remote=True)
        assert lost.value.code == "remote_confirm_unconfirmed"
        assert peer_links.introduction_view(here, link_id)["ssh_pending_step"] == "confirm"
        if recovery == "complete":
            assert manager.remote_code(link_id)["code_check"] == "confirmed"
            assert manager.confirm_with_remote(link_id, confirm_remote=True)["code_check"] == "confirmed"
        elif recovery == "local_remove":
            assert manager.remote_code(link_id)["code_check"] == "confirmed"
            assert peer_ssh_manager.revoke_with_remote(here, link_id, revoke_remote=False)["revoked_at"]
        else:
            with pytest.raises(peer_link_store.PeerLinkError) as rejected:
                manager.confirm_with_remote(link_id, confirm_remote=True)
            assert rejected.value.code == "pairing_terms_unconfirmed"
            assert peer_links.introduction_view(here, link_id)["code_check"] == "pending"
    with acting_as(there):
        remote_view = peer_links.introduction_view(there, link_id)
        assert remote_view["code_check"] == "confirmed" and not remote_view["revoked_at"]
    assert calls == ["show", "confirm", "show"] + (["show"] if recovery == "complete" else [])


@_POSIX
def test_disconnect_retires_unconfirmed_pairing_holder(two_node_stand):
    stand = two_node_stand
    paired = _connect(stand)["link"]
    root, link_id, place_id = stand["mac_root"], paired["link_id"], paired["place_id"]
    mgr = peer_ssh_manager.get_manager(root, create=False)
    entry = mgr._holders[link_id]
    assert entry.pairing and entry.holder.status().state == "up"
    # Pending introductions intentionally use a Paused place. Ordinary reconciliation must keep it.
    assert places.place_records(root).places[place_id].state == "paused"
    mgr.sync_link(link_id)
    assert mgr._holders[link_id] is entry and not entry.holder.stopping

    places.edit_place(root, place_id, "disconnect", author=places.AUTHOR_OWNER)
    assert place_id not in places.place_records(root).places
    assert test_peer_ssh_manager._wait_until(
        lambda: entry.holder.is_stopped() and link_id not in mgr._holders, timeout=2,
    ), "committed Disconnect left the unconfirmed SSH holder alive"


@_POSIX
def test_same_target_connect_keeps_only_the_committed_pending_link(two_node_stand):
    stand = two_node_stand
    paired = _connect(stand)["link"]
    before = stand["ssh_log"].read_bytes()
    link_id = paired["link_id"]
    before_registry = [peer_link_store.read_registry(stand[name]) for name in ("mac_root", "srv_root")]
    reply = stand["mac_client"].post("/api/peer-links/connect-ssh", json={
        "ssh_alias": " box-dev ", "may_start": True, "label": "retry label",
    })
    assert reply.status_code == 409, reply.text
    assert reply.json()["refusal_code"] == "link_already_pending"
    assert reply.json()["link_id"] == link_id
    for name, previous in zip(("mac_root", "srv_root"), before_registry, strict=True):
        registry = peer_link_store.read_registry(stand[name])
        assert set(registry["links"]) == {link_id}
        assert registry == previous
    assert len(places.place_records(stand["mac_root"]).places) == 1
    # The real holder may poll; only commands that start or read pairing must not multiply.
    after = stand["ssh_log"].read_bytes()[len(before):].splitlines()
    assert not any(json.loads(line)["kind"] in {"oneshot_exec", "mux_exec", "master"} for line in after)
    reopened = stand["mac_client"].get(f"/api/peer-links/{link_id}").json()["link"]
    assert reopened["ssh_auto"] is True and reopened["ssh_alias"] == "box-dev" and reopened["transport"] == "channel"


@_POSIX
def test_same_target_inflight_connect_does_not_issue_a_second_invite(two_node_stand, monkeypatch):
    stand = two_node_stand
    original = peer_ssh.run_ssh_command
    entered, release = threading.Event(), threading.Event()
    invite_calls, first = [], []

    def hold_first_invite(alias, cmd, **kwargs):
        if "link invite" in cmd:
            invite_calls.append(alias)
            if len(invite_calls) == 1:
                entered.set()
                assert release.wait(timeout=5)
        return original(alias, cmd, **kwargs)

    monkeypatch.setattr(peer_ssh, "run_ssh_command", hold_first_invite)
    worker = threading.Thread(target=lambda: first.append(_connect(stand)))
    worker.start()
    try:
        assert entered.wait(timeout=3)
        second = stand["mac_client"].post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": False})
        assert second.status_code == 409 and second.json()["refusal_code"] == "link_connecting", second.text
        assert invite_calls == ["box-dev"]
    finally:
        release.set()
        worker.join(timeout=8)
    assert not worker.is_alive() and len(first) == 1
    assert set(peer_link_store.read_registry(stand["mac_root"])["links"]) == {first[0]["link"]["link_id"]}


@_POSIX
def test_remote_code_survives_receiver_first_confirmation(two_node_stand):
    stand = two_node_stand
    paired = _connect(stand)["link"]
    link_id = paired["link_id"]
    path = f"/api/peer-links/{link_id}"
    mac, srv = stand["mac_client"], stand["srv_client"]
    assert srv.post(f"{path}/confirm", json={}).status_code == 200
    reply = mac.post(f"{path}/remote-code", json={})
    assert reply.status_code == 200, reply.text
    assert reply.json() == {"link_id": link_id, "remote_code": paired["code"],
                            "ssh_alias": "box-dev", "code_check": "confirmed", "ssh_pending_step": ""}
    assert mac.get(path).json()["link"]["code_check"] == "pending"

    before = stand["ssh_log"].read_bytes()
    completed = mac.post(f"{path}/confirm", json={"confirm_remote": True})
    assert completed.status_code == 200 and completed.json()["code_check"] == "confirmed", completed.text
    after = stand["ssh_log"].read_bytes()[len(before):].splitlines()
    assert not any("link confirm" in json.loads(line).get("cmd", "") for line in after)


@_POSIX
def test_missing_remote_confirmation_stays_distinct(two_node_stand, monkeypatch):
    stand = two_node_stand
    monkeypatch.setattr(peer_ssh_manager, "PeerSshHolder",
                        lambda **kwargs: peer_ssh.PeerSshHolder(**kwargs, check_interval_sec=0.15))
    paired = _connect(stand)["link"]
    link_id, root = paired["link_id"], stand["mac_root"]
    mgr = peer_ssh_manager.get_manager(root, create=False)
    real_announce = peer_channel.set_channel_session
    real_check = peer_channel.check_channel_session
    old_peer_answered = threading.Event()

    def legacy_announce(target, *args):
        answer = real_announce(target, *args)
        if Path(target).resolve() == stand["srv_root"].resolve():
            answer.pop("code_check", None)
        return answer

    def legacy_check(target, *args):
        if Path(target).resolve() == stand["srv_root"].resolve():
            old_peer_answered.set()
            raise peer_link_store.PeerLinkError("unexpected_fields", "channel announce takes exactly {session}", 400)
        return real_check(target, *args)

    monkeypatch.setattr(peer_channel, "set_channel_session", legacy_announce)
    monkeypatch.setattr(peer_channel, "check_channel_session", legacy_check)
    path = f"/api/peer-links/{link_id}"
    assert stand["srv_client"].post(f"{path}/confirm", json={}).status_code == 200
    assert stand["mac_client"].post(f"{path}/confirm", json={}).status_code == 200
    assert test_peer_ssh_manager._wait_until(
        lambda: mgr.channel_status_for_link(link_id)["state"] == "up"
        and mgr.channel_status_for_link(link_id).get("subreason"),
    )
    channel = mgr.channel_status_for_link(link_id)
    assert channel["subreason"] == "channel_check_unsupported", channel
    assert channel["remote_code_check"] == "unreported", channel
    assert old_peer_answered.wait(timeout=3)
    # It answered the link checks. Its 400 never becomes proof of a session or a confirmed code.
    card = peer_links.link_card(root, paired["place_id"])
    assert card["code_check"] == "confirmed" and card["channel"]["remote_code_check"] == "unreported"


@_POSIX
def test_idle_channel_notices_receiver_revoke_while_its_door_still_listens(two_node_stand, monkeypatch):
    stand = two_node_stand
    monkeypatch.setattr(peer_ssh_manager, "PeerSshHolder",
                        lambda **kwargs: peer_ssh.PeerSshHolder(**kwargs, check_interval_sec=0.15))
    link_id = _connect(stand)["link"]["link_id"]
    path = f"/api/peer-links/{link_id}"
    mac, srv = stand["mac_client"], stand["srv_client"]
    announced = threading.Event()
    original_announce = peer_channel.announce_channel

    def first_live_announce(*args):
        answer = original_announce(*args)
        announced.set()
        return answer

    monkeypatch.setattr(peer_channel, "announce_channel", first_live_announce)
    assert mac.post(f"{path}/confirm", json={"confirm_remote": True}).status_code == 200
    mgr = peer_ssh_manager.get_manager(stand["mac_root"], create=False)
    holder = mgr._holders[link_id].holder
    assert announced.wait(timeout=3), "the holder has only the old pre-confirmation up snapshot"
    assert test_peer_ssh_manager._wait_until(lambda: holder.status().state == "up")
    assert srv.post(f"{path}/revoke", json={}).status_code == 200
    assert peer_channel.door_status(stand["srv_root"])["listening"]
    assert test_peer_ssh_manager._wait_until(
        lambda: holder.is_stopped() and mgr.channel_status_for_link(link_id)["state"] != "up", timeout=2.5,
    ), "the opener reported Connected after its receiver revoked this link"


@_POSIX
def test_channel_check_observes_session_without_announcing_or_waking(two_node_stand, monkeypatch):
    from ouroboros import peer_channel_queue, peer_door

    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    root, receiver = stand["mac_root"], stand["srv_root"]
    sender = peer_link_store.read_registry(root)["links"][link_id]
    before = peer_link_store.read_registry(receiver)
    session = before["links"][link_id]["channel_session"]
    headers = {
        peer_links.LINK_HEADER: f"{link_id}.{peer_link_store._read_secret(root, link_id)}",
        peer_links.INSTALL_HEADER: sender["own_install_id"],
        peer_links.PROTOCOL_HEADER: str(peer_links.PROTOCOL),
    }
    deliveries = []
    monkeypatch.setattr(peer_channel_queue, "trigger_link_flush", lambda *args: deliveries.append(args))
    with TestClient(peer_door.create_peer_door_app(receiver)) as door:
        path = "/api/letters/channel"
        checked = door.post(path, json={"check": session}, headers=headers)
        assert checked.status_code == 200, checked.text
        assert checked.json() == {"ok": True, "link_id": link_id, "session": session, "code_check": "pending"}
        assert checked.headers["cache-control"] == "no-store"
        other = f"{int(session, 16) + 1:012x}"
        stale = door.post(path, json={"check": other}, headers=headers)
        assert stale.status_code == 409 and stale.json()["refusal_code"] == "channel_session_stale"
        assert door.post(path, json={"check": session}).status_code == 401
    assert peer_link_store.read_registry(receiver) == before
    assert deliveries == []


@_POSIX
def test_busy_channel_check_does_not_restart_or_announce(two_node_stand, monkeypatch):
    stand = two_node_stand
    root, receiver = stand["mac_root"], stand["srv_root"]
    monkeypatch.setattr(peer_ssh_manager, "PeerSshHolder",
                        lambda **kwargs: peer_ssh.PeerSshHolder(**kwargs, check_interval_sec=0.15))
    link_id = _connect(stand)["link"]["link_id"]
    assert stand["mac_client"].post(f"/api/peer-links/{link_id}/confirm", json={"confirm_remote": True}).status_code == 200
    holder = peer_ssh_manager.get_manager(root, create=False)._holders[link_id].holder
    assert test_peer_ssh_manager._wait_until(lambda: holder.status().remote_code_check == "confirmed")
    pid, session = holder.status().master_pid, holder.status().session
    before = [peer_link_store.read_registry(target) for target in (root, receiver)]
    checks = []

    def busy(_root, lid, sess):
        checks.append((lid, sess))
        raise peer_link_store.PeerLinkError("store_unavailable", "test receiver is busy", 503)

    monkeypatch.setattr(peer_channel, "check_channel_session", busy)
    assert test_peer_ssh_manager._wait_until(lambda: len(checks) >= 2, timeout=4)
    assert set(checks) == {(link_id, session)}
    current = holder.status()
    assert (current.state, current.master_pid, current.session) == ("up", pid, session)
    assert [peer_link_store.read_registry(target) for target in (root, receiver)] == before


@_POSIX
def test_reconnect_deadline_returns_pending_with_last_up_observation(two_node_stand, monkeypatch):
    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    path = f"/api/peer-links/{link_id}"
    mac, root = stand["mac_client"], stand["mac_root"]
    assert mac.post(f"{path}/confirm", json={"confirm_remote": True}).status_code == 200
    mgr = peer_ssh_manager.get_manager(root, create=False)
    assert test_peer_ssh_manager._wait_until(lambda: mgr.channel_status_for_link(link_id)["state"] == "up")
    assert test_peer_ssh_manager._wait_until(
        lambda: mgr.channel_status_for_link(link_id)["subreason"] == "return_check_verified",
    )
    entered, release = threading.Event(), threading.Event()
    original_check = peer_channel.check_channel

    def slow_check(*args):
        mgr._holders[link_id].holder.set_up_note("return_check_verified", "unrelated status publication during check")
        entered.set()
        assert release.wait(timeout=5)
        return original_check(*args)

    original_reconnect = peer_ssh_manager.reconnect_link
    monkeypatch.setattr(peer_channel, "check_channel", slow_check)
    monkeypatch.setattr(peer_ssh_manager, "reconnect_link",
                        lambda root, link_id: original_reconnect(root, link_id, wait_sec=0.25))
    try:
        recent = mac.post(f"{path}/reconnect", json={})
        assert recent.status_code == 200 and entered.wait(timeout=2), recent.text
        outcome = recent.json()
        assert outcome["link"]["channel"]["state"] == "up"
        assert outcome.get("check") == "pending", outcome
    finally:
        release.set()
    monkeypatch.setattr(peer_ssh_manager, "reconnect_link", original_reconnect)
    finished = mac.post(f"{path}/reconnect", json={})
    assert finished.status_code == 200 and finished.json().get("check") == "completed", finished.text


@_POSIX
def test_fake_remote_cli_lives_in_its_disposable_home(two_node_stand, tmp_path):
    # Ask the fake SSH remote shell for its HOME without invoking any ouroboros binary.
    result = peer_ssh.run_ssh_command(
        "box-dev", 'printf "%s" "$HOME"', drive_root=two_node_stand["mac_root"],
        ssh_executable=two_node_stand["fake_ssh"],
    )
    assert result.ok, result.stderr
    remote_home = Path(result.stdout).resolve()
    assert tmp_path.resolve() in remote_home.parents, "fake remote shell inherited HOME instead of using its own"
    assert (remote_home / ".local" / "bin" / "ouroboros").is_file()


@_POSIX
def test_connect_ssh_records_auto_and_reads_matching_pending_code(two_node_stand):
    stand = two_node_stand
    paired = _connect(stand)
    link_id = paired["link"]["link_id"]
    row = peer_link_store.read_registry(stand["mac_root"])["links"][link_id]
    assert row.get("ssh_auto") is True
    assert "ssh_auto" not in peer_link_store.read_registry(stand["srv_root"])["links"][link_id]
    _pending(stand, link_id)
    assert paired["code_check"] == "pending"
    pairing = stand["mac_client"].get(f"/api/peer-links/{link_id}")
    assert pairing.status_code == 200 and pairing.headers["cache-control"] == "no-store"
    assert set(pairing.json()["link"]) == {
        "link_id", "place_id", "code_check", "peer_label", "peer_install_id", "code", "revoked_at",
        "ssh_auto", "ssh_alias", "transport", "remote_may_start", "own_install_id", "ssh_pending_step",
    }
    reread = stand["mac_client"].post(f"/api/peer-links/{link_id}/remote-code", json={})
    assert reread.status_code == 200, reread.text
    assert reread.headers["cache-control"] == "no-store"
    assert reread.json() == {"link_id": link_id, "remote_code": paired["link"]["code"], "ssh_alias": "box-dev",
                             "code_check": "pending", "ssh_pending_step": ""}
    _pending(stand, link_id)
    confirmed = stand["mac_client"].post(f"/api/peer-links/{link_id}/confirm", json={"confirm_remote": True})
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["code_check"] == "confirmed"
    assert peer_link_store.read_registry(stand["srv_root"])["links"][link_id]["code_confirmed_at"]


@_POSIX
@pytest.mark.parametrize("failure", ("mismatch", "unreadable", "missing"))
def test_two_sided_confirm_refuses_without_a_matching_remote_code(two_node_stand, failure):
    stand = two_node_stand
    paired = _connect(stand)
    link_id, local_code = paired["link"]["link_id"], paired["link"]["code"]
    if failure == "missing":
        peer_link_store.update_registry(stand["srv_root"], lambda doc: doc["links"].pop(link_id))
        change, status, code = None, 409, "remote_link_missing"
    else:
        change = f"{(int(local_code) + 1) % 1000000:06d}" if failure == "mismatch" else ""
        peer_link_store.update_registry(stand["srv_root"], lambda doc: doc["links"][link_id].update(code=change))
        status, code = (409, "remote_code_mismatch") if failure == "mismatch" else (502, "remote_code_unreadable")
    path = f"/api/peer-links/{link_id}"
    reply = stand["mac_client"].post(f"{path}/confirm", json={"confirm_remote": True})
    assert reply.status_code == status, reply.text
    assert reply.json()["refusal_code"] == code
    if failure != "missing":
        _pending(stand, link_id)
    else:
        assert not peer_link_store.read_registry(stand["mac_root"])["links"][link_id].get("code_confirmed_at")
    read = stand["mac_client"].post(f"{path}/remote-code", json={})
    if failure == "mismatch":
        assert read.status_code == 200 and read.json()["remote_code"] == change
        # The read reports the actual pair, but is not confirmation.
        _pending(stand, link_id)
    else:
        assert read.status_code == status and read.json()["refusal_code"] == code


@_POSIX
def test_two_sided_actions_require_the_local_link_pending(two_node_stand):
    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    path = f"/api/peer-links/{link_id}"
    mac = stand["mac_client"]
    assert mac.post(f"{path}/confirm", json={}).status_code == 200
    for suffix, body in (("confirm", {"confirm_remote": True}), ("remote-code", {})):
        reply = mac.post(f"{path}/{suffix}", json=body)
        assert reply.status_code == 409 and reply.json()["refusal_code"] == "link_not_pending", reply.text
    assert not peer_link_store.read_registry(stand["srv_root"])["links"][link_id].get("code_confirmed_at")


@_POSIX
def test_both_side_confirm_reports_remote_revocation_without_confirming_here(two_node_stand):
    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    path = f"/api/peer-links/{link_id}"
    assert stand["srv_client"].post(f"{path}/revoke", json={}).status_code == 200
    for suffix, body in (("confirm", {"confirm_remote": True}), ("remote-code", {})):
        reply = stand["mac_client"].post(f"{path}/{suffix}", json=body)
        assert reply.status_code == 409 and reply.json()["refusal_code"] == "remote_link_revoked", reply.text
    local = stand["mac_client"].get(path).json()["link"]
    assert local["code_check"] == "pending" and not local["revoked_at"]


@_POSIX
@pytest.mark.parametrize("failure,refusal", [("no_manager", "peer_door_not_running"), ("ssh", "host_unreachable")])
def test_revoke_removes_the_local_key_even_if_remote_cleanup_cannot_run(two_node_stand, monkeypatch, failure, refusal):
    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    log_before = stand["ssh_log"].read_bytes()
    if failure == "no_manager":
        monkeypatch.setattr(peer_ssh_manager, "get_manager", lambda *_args, **_kwargs: None)
    else:
        stand["set_state"](remote_cmd_mode="fail", remote_cmd_rc=255,
                           remote_cmd_stderr="ssh: connect to host box-dev: Operation timed out")
    assert peer_link_store._read_secret(stand["mac_root"], link_id)
    path = f"/api/peer-links/{link_id}"
    reply = stand["mac_client"].post(f"{path}/revoke", json={"revoke_remote": True})
    assert reply.status_code == 200, reply.text
    result = reply.json()
    assert result["state"] == "removed" and result["revoked_at"]
    assert result["remote_revoked"] is False and result["remote_refusal_code"] == refusal
    assert not peer_link_store._read_secret(stand["mac_root"], link_id)
    assert not stand["srv_client"].get(path).json()["link"]["revoked_at"]
    if failure == "no_manager":
        assert stand["ssh_log"].read_bytes() == log_before


@_POSIX
def test_expect_pending_revoke_refuses_a_link_confirmed_from_another_tab(two_node_stand):
    """A code-check sheet's removal (expect_pending) is checked inside the registry update that marks the
    revoke: an introduction confirmed while its stale dialog waited is refused, and nothing retires anywhere."""
    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    path = f"/api/peer-links/{link_id}"
    mac = stand["mac_client"]
    assert mac.post(f"{path}/confirm", json={}).json()["code_check"] == "confirmed"
    log_before = stand["ssh_log"].read_bytes()
    reply = mac.post(f"{path}/revoke", json={"expect_pending": True, "revoke_remote": True})
    assert reply.status_code == 409 and reply.json()["refusal_code"] == "link_not_pending", reply.text
    assert not peer_link_store.read_registry(stand["mac_root"])["links"][link_id].get("revoked_at")
    assert peer_link_store.read_registry(stand["mac_root"])["links"][link_id]["code_confirmed_at"]
    assert not peer_link_store.read_registry(stand["srv_root"])["links"][link_id].get("revoked_at")
    assert peer_link_store._read_secret(stand["mac_root"], link_id)
    assert stand["ssh_log"].read_bytes() == log_before, "the refused sheet revokes nothing on the other machine"


@_POSIX
def test_expect_pending_revoke_still_removes_a_waiting_link_and_ordinary_revoke_is_unchanged(two_node_stand):
    stand = two_node_stand
    mac = stand["mac_client"]
    waiting = _connect(stand)["link"]["link_id"]
    assert mac.post(f"/api/peer-links/{waiting}/revoke", json={"expect_pending": True}).status_code == 200
    assert peer_link_store.read_registry(stand["mac_root"])["links"][waiting]["revoked_at"]
    # An ordinary removal of a settled link keeps its meaning.
    settled = _connect(stand)["link"]["link_id"]
    assert mac.post(f"/api/peer-links/{settled}/confirm", json={}).json()["code_check"] == "confirmed"
    assert mac.post(f"/api/peer-links/{settled}/revoke", json={}).status_code == 200
    assert peer_link_store.read_registry(stand["mac_root"])["links"][settled]["revoked_at"]


@pytest.mark.parametrize(("field", "step"), [("ssh_confirm_sent", "confirm"), ("ssh_intro_unconfirmed", "introduce")])
def test_expect_pending_revoke_checks_two_sided_scope_at_the_registry_update(synthetic_pairing, monkeypatch, field, step):
    here, there, invite = synthetic_pairing
    link_id = invite["link_id"]

    def introduce(_url, token, body, **_kwargs):
        with acting_as(there):
            return peer_links.introduce(there, token, body, expected_remote=True)

    monkeypatch.setattr(peer_links, "_post_introduce", introduce)
    monkeypatch.setattr(peer_channel, "remove_link_channel_sockets", lambda *_args: None)
    with acting_as(here):
        peer_links.accept_invite(here, invite["invite"], ssh_alias="box-dev", may_start=False,
                                 _start_channel=lambda: "d" * 12, _ssh_auto=True)
    assert peer_links.introduction_view(here, link_id)["ssh_pending_step"] == ""
    other_before = peer_link_store.read_registry(there)
    remote_calls = []
    manager = peer_ssh_manager._PeerSshManager(here)
    monkeypatch.setattr(manager, "_revoke_remote", lambda lid, alias: remote_calls.append((lid, alias)))
    monkeypatch.setattr(peer_ssh_manager, "_manager_for_pairing", lambda _root: manager)

    update = peer_link_store.update_registry

    def advance_before_mark(root, mark):
        # The opener lookup has happened; the competing step wins the registry lock before the revoke does.
        update(root, lambda doc: doc["links"][link_id].update({field: True}))
        return update(root, mark)

    app = Starlette(routes=peer_owner_routes())
    app.state.drive_root = here
    path = f"/api/peer-links/{link_id}/revoke"
    with TestClient(app) as client:
        with monkeypatch.context() as race:
            race.setattr(peer_links, "update_registry", advance_before_mark)
            refused = client.post(path, json={"revoke_remote": True, "expect_pending": True})
        assert refused.status_code == 409 and refused.json()["refusal_code"] == "revoke_scope_changed", refused.text
        local = peer_links.introduction_view(here, link_id)
        assert local["ssh_pending_step"] == step and not local["revoked_at"]
        assert peer_link_store.token_path(here, link_id).is_file()
        assert not remote_calls and peer_link_store.read_registry(there) == other_before

        # A fresh sheet can still remove only here. Ordinary Circles removal has no new precondition.
        body = {"expect_pending": True} if step == "confirm" else {"revoke_remote": True}
        allowed = client.post(path, json=body)
        assert allowed.status_code == 200 and allowed.json()["revoked_at"], allowed.text
        assert remote_calls == ([] if step == "confirm" else [(link_id, "box-dev")])


@pytest.mark.parametrize("remote", [False, True], ids=["here", "both_sides"])
@pytest.mark.parametrize("state", ["removed", "removed_confirmed", "removed_ssh_step", "fully_removed", "confirmed"])
def test_expect_pending_retry_finishes_only_a_removal_committed_here(synthetic_pairing, monkeypatch, state, remote):
    """A removal can commit ``revoked_at`` here and stop before its files leave. The sheet's expect_pending retry,
    local-only or two-sided, finishes that link's local cleanup, then refuses ``link_not_pending`` without calling
    the other machine or changing the place. A confirmed live link is refused before anything changes."""
    here, there, invite = synthetic_pairing
    link_id = invite["link_id"]

    def introduce(_url, token, body, **_kwargs):
        with acting_as(there):
            return peer_links.introduce(there, token, body, expected_remote=True)

    monkeypatch.setattr(peer_links, "_post_introduce", introduce)
    sockets = []
    monkeypatch.setattr(peer_channel, "remove_link_channel_sockets", lambda _root, lid, _row: sockets.append(lid))
    with acting_as(here):
        peer_links.accept_invite(here, invite["invite"], ssh_alias="box-dev", may_start=False,
                                 _start_channel=lambda: "d" * 12, _ssh_auto=True)
    place_id = peer_link_store.read_registry(here)["links"][link_id]["place_id"]
    peer_link_store.record_message(here, link_id, "letter-1", task_id="t-1", chat_id=1, content_sha256="0" * 64)
    key = peer_link_store.token_path(here, link_id)
    receipt = peer_link_store._message_receipt_path(here, link_id, "letter-1")
    assert key.is_file() and receipt.is_file()
    other_before = peer_link_store.read_registry(there)
    remote_calls, notified = [], []
    manager = peer_ssh_manager._PeerSshManager(here)
    monkeypatch.setattr(manager, "_revoke_remote", lambda lid, alias: remote_calls.append((lid, alias)))
    monkeypatch.setattr(peer_ssh_manager, "_manager_for_pairing", lambda _root: manager)
    monkeypatch.setattr(peer_ssh_manager, "sync_place", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(peer_ssh_manager, "notify_link_changed", lambda _root, lid: notified.append(lid))

    app = Starlette(routes=peer_owner_routes())
    app.state.drive_root = here
    path = f"/api/peer-links/{link_id}/revoke"
    body = {"expect_pending": True, **({"revoke_remote": True} if remote else {})}
    with TestClient(app) as client:
        if state == "fully_removed":
            first = client.post(path, json={"expect_pending": True})
            assert first.status_code == 200 and first.json()["state"] == "removed", first.text
            revoked_at = first.json()["revoked_at"]
            assert revoked_at and not key.exists() and not receipt.exists()
            sockets.clear()
            notified.clear()
        else:
            # Model the registry write landing before cleanup, or a live confirmation winning.
            at = "2026-12-01T00:00:00+00:00"
            fields = {} if state == "confirmed" else {"revoked_at": at}
            if state in {"confirmed", "removed_confirmed"}:
                fields["code_confirmed_at"] = at
            if state == "removed_ssh_step":
                fields["ssh_confirm_sent"] = True
            peer_link_store.update_registry(here, lambda doc: doc["links"][link_id].update(fields))
            revoked_at = fields.get("revoked_at")
            assert key.is_file() and receipt.is_file()
        if revoked_at:
            with acting_as(here):
                places.edit_place(here, place_id, "set_state", author=places.AUTHOR_OWNER, state=places.STATE_ACTIVE)
        before = places.place_records(here).places[place_id]
        assert before.state == (places.STATE_ACTIVE if revoked_at else places.STATE_PAUSED)
        reply = client.post(path, json=body)
    assert reply.status_code == 409 and reply.json()["refusal_code"] == "link_not_pending", reply.text
    assert not remote_calls and peer_link_store.read_registry(there) == other_before
    assert places.place_records(here).places[place_id] == before
    row = peer_link_store.read_registry(here)["links"][link_id]
    if revoked_at:
        assert not key.exists() and not receipt.exists() and row["revoked_at"] == revoked_at
        assert sockets == notified == [link_id]
    else:
        assert key.is_file() and receipt.is_file() and not row.get("revoked_at")
        assert not sockets and not notified


@_POSIX
def test_opener_confirm_and_reconnect_read_the_receiver_confirmation_from_the_door(two_node_stand):
    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    path = f"/api/peer-links/{link_id}"
    mac, srv = stand["mac_client"], stand["srv_client"]
    assert mac.post(f"{path}/confirm", json={}).json()["code_check"] == "confirmed"

    def awaiting_remote():
        ch = peer_ssh_manager.channel_status_for_link(stand["mac_root"], link_id)
        return ch and (ch["state"], ch["subreason"]) == ("up", "awaiting_remote_confirm")

    assert test_peer_ssh_manager._wait_until(awaiting_remote)
    assert srv.get(path).json()["link"]["code_check"] == "pending"
    assert srv.post(f"{path}/confirm", json={}).json()["code_check"] == "confirmed"
    reply = mac.post(f"{path}/reconnect", json={})
    assert reply.status_code == 200, reply.text
    assert reply.json()["check"] == "completed"
    channel = reply.json()["link"]["channel"]
    assert (channel["state"], channel["subreason"]) == ("up", "return_check_verified"), channel
    assert channel["remote_code_check"] == "confirmed"


@_POSIX
@pytest.mark.parametrize("suffix,body", [("confirm", {"confirm_remote": True}), ("revoke", {"revoke_remote": True}),
                                         ("remote-code", {})])
def test_manual_ssh_alias_does_not_authorize_remote_owner_actions(two_node_stand, suffix, body):
    stand = two_node_stand
    invitation = stand["srv_client"].post("/api/peer-links/invite", json={"remote": True, "may_start": False})
    assert invitation.status_code == 200, invitation.text
    mac = stand["mac_client"]
    accepted = mac.post("/api/peer-links/accept", json={
        "invite": invitation.json()["invite"], "ssh_alias": "box-dev", "may_start": False,
    })
    assert accepted.status_code == 200, accepted.text
    link_id = accepted.json()["link_id"]
    row = peer_link_store.read_registry(stand["mac_root"])["links"][link_id]
    assert row["ssh_alias"] == "box-dev" and "ssh_auto" not in row
    path = f"/api/peer-links/{link_id}"
    reply = mac.post(f"{path}/{suffix}", json=body)
    assert reply.status_code == 409 and reply.json()["refusal_code"] == "not_ssh_auto", reply.text
    _pending(stand, link_id)
    assert mac.post(f"{path}/confirm", json={}).status_code == 200
    assert not peer_link_store.read_registry(stand["srv_root"])["links"][link_id].get("code_confirmed_at")


@_POSIX
@pytest.mark.parametrize("route", ("connect-ssh", "accept"))
@pytest.mark.parametrize("field,value", [("label", 0), ("own_label", False), ("note", "n" * 2001)],
                         ids=("label-type", "own-label-type", "note-length"))
def test_ssh_intro_validates_text_before_any_command(two_node_stand, route, field, value):
    stand = two_node_stand
    body = {"ssh_alias": "box-dev", "may_start": False, field: value}
    if route == "accept":
        invitation = stand["srv_client"].post("/api/peer-links/invite", json={"remote": True, "may_start": False})
        assert invitation.status_code == 200, invitation.text
        body["invite"] = invitation.json()["invite"]
    reply = stand["mac_client"].post(f"/api/peer-links/{route}", json=body)
    assert reply.status_code == 400 and reply.json()["refusal_code"] == "invalid_request", reply.text
    assert field in reply.json()["detail"]
    assert stand["ssh_log"].read_bytes() == b"", "a rejected request reached fake SSH"


@_POSIX
def test_remote_code_rejects_fields_and_is_absent_from_the_letters_door(two_node_stand):
    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    path = f"/api/peer-links/{link_id}/remote-code"
    wrong = stand["mac_client"].post(path, json={"ssh_alias": "other"})
    assert wrong.status_code == 400 and wrong.json()["refusal_code"] == "unexpected_fields", wrong.text
    with TestClient(stand["mac_door_app"]) as door:
        assert door.post(path, json={}).status_code in {403, 404}
    _pending(stand, link_id)


@pytest.mark.parametrize("windows,status,code", [(False, 503, "peer_door_not_running"),
                                                (True, 501, "peer_door_unsupported")])
def test_pairing_manager_unavailable_is_a_typed_refusal(monkeypatch, tmp_path, windows, status, code):
    # Exercise the E1a get_manager seam locally without starting a holder or real SSH.
    monkeypatch.setattr(peer_ssh_manager, "get_manager", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(peer_channel, "is_door_supported", lambda: not windows)
    app = Starlette(routes=peer_owner_routes())
    app.state.drive_root = tmp_path
    with TestClient(app, raise_server_exceptions=False) as client:
        reply = client.post("/api/peer-links/connect-ssh", json={"ssh_alias": "box-dev", "may_start": True})
    assert reply.status_code == status and reply.json()["refusal_code"] == code, reply.text


@pytest.mark.parametrize("case,code", [("usage", "remote_cli_failed"), ("door", "remote_door_not_running"),
                                       ("overflow", "remote_cli_output_too_large")])
def test_remote_cli_result_keeps_distinct_owner_refusals(case, code):
    stderr = "usage: ouroboros " + ("x" * 2200) + " trailing diagnostic\n"
    if case == "usage":
        result = PeerSshCommandResult(2, "", stderr)
    elif case == "door":
        result = PeerSshCommandResult(1, '{"refusal_code":"peer_door_not_running","status":503}', "")
    else:
        result = PeerSshCommandResult(0, '{"would_be_success":true}', stderr, overflow=True)
    with pytest.raises(peer_link_store.PeerLinkError) as refused:
        peer_ssh_manager._parse_remote_cli_result(result, alias="box-dev")
    assert (refused.value.code, refused.value.status) == (code, 502)
    assert "box-dev" in str(refused.value)
    if case != "door":
        assert refused.value.raw_detail == stderr.strip()[-2000:]


@pytest.mark.parametrize("here_windows", [False, True])
def test_a_windows_peer_refusal_never_sends_a_windows_owner_in_a_loop(monkeypatch, here_windows):
    """R7: from macOS/Linux, start Connect on the Windows computer; from Windows, two Windows computers
    cannot be linked in this version (no advice that sends the owner back where they started)."""
    monkeypatch.setattr(peer_channel, "IS_WINDOWS", here_windows)
    door_refusal = PeerSshCommandResult(1, '{"refusal_code":"peer_door_unsupported","status":501}', "")
    with pytest.raises(peer_link_store.PeerLinkError) as refused:
        peer_ssh_manager._parse_remote_cli_result(door_refusal, alias="box-win")
    text = str(refused.value)
    assert (refused.value.code, refused.value.status) == ("remote_is_windows", 422) and "box-win" in text
    assert ("Start Connect" not in text and "can't be linked in this version" in text) if here_windows else (
        "Start Connect from that Windows computer" in text)


def test_peer_pairing_machine_contract_names_the_exact_wire_shapes():
    contract = contract_document()
    rows = {(row["method"], row["path"]): row for row in contract["http"]}
    read = rows["POST", "/api/peer-links/{link_id}/remote-code"]
    assert read["auth"] == "gate" and read["request"]["schemas"] == ["PeerRemoteCodeRequest"]
    assert read["responses"]["200"]["schemas"] == ["PeerRemoteCodeResponse"]
    assert {"400", "401", "403", "409", "501", "502", "503", "504"} <= set(read["responses"])
    schemas = contract["schemas"]
    assert schemas["PeerRemoteCodeRequest"]["properties"] == {}
    assert set(schemas["PeerRemoteCodeResponse"]["required"]) == {"link_id", "remote_code", "ssh_alias", "code_check"}
    assert rows["GET", "/api/peer-links/{link_id}"]["responses"]["200"]["schemas"] == ["PeerLinkIntroResponse"]
    variants = schemas["PeerLinkIntroResponse"]["properties"]["link"]["anyOf"]
    pairing = next(variant for variant in variants if variant["type"] == "object")
    assert schemas["PeerRemoteCodeResponse"]["properties"]["ssh_pending_step"] == pairing["properties"]["ssh_pending_step"]
    assert {"type": "null"} in variants
    assert set(pairing["required"]) == {
        "link_id", "place_id", "code_check", "peer_label", "peer_install_id", "code", "revoked_at",
        "ssh_auto", "ssh_alias", "transport",
    }
    assert schemas["PeerLinkView"]["properties"]["ssh_auto"] == {"type": "boolean"}
    assert "409" in rows["POST", "/api/peer-links/{link_id}/confirm"]["responses"]
    assert "409" in rows["POST", "/api/peer-links/{link_id}/revoke"]["responses"]
    for action in ("invite", "accept"):
        assert "403" in rows["POST", f"/api/peer-links/{action}"]["responses"]
    reconnect = rows["POST", "/api/peer-links/{link_id}/reconnect"]["responses"]
    assert set(reconnect) == {"200", "400", "401", "403", "409", "501", "503"}
    assert all(response["schemas"] == ["PeerLinkRefusal"] for status, response in reconnect.items() if status != "200")


def test_client_contract_keeps_the_pairing_read_separate_and_revoke_no_resend():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "CLIENT_CONTRACT.md").read_text(encoding="utf-8")
    pairing = next(line for line in doc.splitlines() if line.lstrip().startswith("- `GET /api/peer-links/{link_id}`"))
    assert "Connect attempt ID" in pairing and "actual `link_id`" in pairing
    assert "`place.link` in `GET /api/places`" in pairing
    revoke = next(
        line for line in doc.splitlines() if line.lstrip().startswith("- `POST /api/peer-links/{link_id}/revoke`")
    )
    assert "whose delivery is still unknown keeps that fact in its room and is not sent again" in revoke


@_POSIX
def test_r5a4_connect_first_read_carries_remote_withdrawal_additively(two_node_stand, monkeypatch):
    stand = two_node_stand
    calls = {"n": 0}
    real = peer_ssh_manager._PeerSshManager._read_remote_code

    def withdrawn_once(self, link_id, alias):
        calls["n"] += 1
        if calls["n"] == 1:
            raise peer_link_store.PeerLinkError("remote_link_revoked", "withdrawn on the remote", 409)
        return real(self, link_id, alias)

    monkeypatch.setattr(peer_ssh_manager._PeerSshManager, "_read_remote_code", withdrawn_once)
    paired = _connect(stand)
    link_id = paired["link"]["link_id"]
    assert paired["remote_code"] == "" and paired["code_check"] == "unreported"
    assert paired["remote_withdrawal"] == "revoked"
    # The pairing itself stays comparable by hand once a read succeeds again.
    _pending(stand, link_id)


@_POSIX
def test_r5k1_remote_withdrawal_marks_unknown_and_admits_a_new_connect(two_node_stand):
    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    assert stand["srv_client"].post(f"/api/peer-links/{link_id}/revoke", json={}).status_code == 200
    reply = stand["mac_client"].post(f"/api/peer-links/{link_id}/remote-code", json={})
    assert reply.status_code == 409 and reply.json()["refusal_code"] == "remote_link_revoked", reply.text
    # The dead pairing stops matching the pending automatic opener for this SSH name...
    assert peer_channel.pending_automatic_opener(stand["mac_root"], "box-dev") == ""
    assert peer_link_store.read_registry(stand["mac_root"])["links"][link_id].get("remote_unknown_at")
    # ...so a new connect-ssh is admitted instead of 409 link_already_pending.
    fresh = _connect(stand)
    assert fresh["link"]["link_id"] != link_id


@_POSIX
def test_r5a1_confirm_after_place_disconnect_is_typed_place_gone(two_node_stand):
    stand = two_node_stand
    paired = _connect(stand)
    link_id = paired["link"]["link_id"]
    place_id = peer_link_store.read_registry(stand["mac_root"])["links"][link_id]["place_id"]
    places.edit_place(stand["mac_root"], place_id, "disconnect", author=places.AUTHOR_OWNER)
    reply = stand["mac_client"].post(f"/api/peer-links/{link_id}/confirm", json={"confirm_remote": True})
    assert reply.status_code == 409 and reply.json()["refusal_code"] == "place_gone", reply.text
    local = peer_link_store.read_registry(stand["mac_root"])["links"][link_id]
    assert not local.get("code_confirmed_at") and not local.get("revoked_at")


@_POSIX
def test_r5c8_unreadable_check_marks_last_check_failed_until_success(two_node_stand, monkeypatch):
    import types

    from ouroboros.place_projection import peer_channel_view

    stand = two_node_stand
    link_id = _connect(stand)["link"]["link_id"]
    mgr = peer_ssh_manager.get_manager(stand["mac_root"])
    with mgr._lock:
        holder = mgr._holders[link_id].holder
    session = types.SimpleNamespace(link_id=link_id, session="000000000001")

    def unavailable(*args, **kwargs):
        raise peer_link_store.PeerLinkError(
            "channel_check_unavailable", "the channel check did not answer in time", 503)

    monkeypatch.setattr(peer_channel, "check_channel", unavailable)
    assert mgr._observe_channel(holder, session) is None
    assert holder.status().last_check == "failed"
    view = peer_channel_view(stand["mac_root"], link_id, None, holder=holder)
    assert view is not None and view.get("last_check") == "failed"

    monkeypatch.setattr(
        peer_channel, "check_channel",
        lambda *args, **kwargs: {"ok": True, "link_id": link_id, "session": "000000000001", "code_check": "pending"},
    )
    assert mgr._observe_channel(holder, session) is None
    assert holder.status().last_check == ""
    view = peer_channel_view(stand["mac_root"], link_id, None, holder=holder)
    assert "last_check" not in view


@_POSIX
def test_r5c10_kick_completion_publishes_place_change_on_unchanged_observation(two_node_stand, monkeypatch):
    stand = two_node_stand
    import ouroboros.place_projection as projection
    from tests.test_peer_ssh import _wait_until

    published: list = []
    monkeypatch.setattr(projection, "queue_peer_channel_change", lambda root, lid: published.append(lid))
    paired = _connect(stand)
    link_id = paired["link"]["link_id"]
    mgr = peer_ssh_manager.get_manager(stand["mac_root"])
    with mgr._lock:
        holder = mgr._holders[link_id].holder
    assert _wait_until(lambda: holder.status().state == "up"), holder.status()
    published.clear()
    status, completed = holder.kick_and_wait(timeout_sec=10.0)
    assert completed is True, status
    assert link_id in published, "a completed check must invalidate the place view even without a state change"


def test_the_sheet_reads_a_remote_confirmation_recorded_before_its_send(tmp_path, monkeypatch):
    """The step the code-check sheet reads after a lost answer: the one send is recorded before it leaves and once,
    so a reported empty step is this host's word that none is in flight (peer_intro.js settleConfirm)."""
    from ouroboros.peer_link_store import PeerLinkError
    from tests._peer_letters_shared import introduce

    pair = introduce(tmp_path, monkeypatch, confirm=False)
    root, link_id = pair.root_a, pair.link_id
    step = lambda: peer_links.introduction_view(root, link_id)["ssh_pending_step"]  # noqa: E731
    row = peer_link_store.read_registry(root)["links"][link_id]
    assert step() == ""
    peer_links.reserve_remote_confirmation(root, link_id, row)
    assert step() == "confirm"
    with pytest.raises(PeerLinkError) as again:
        peer_links.reserve_remote_confirmation(root, link_id, row)
    assert again.value.code == "remote_confirm_unconfirmed"
    peer_links.clear_remote_confirmation(root, link_id)  # only after a definite refusal there
    assert step() == ""
