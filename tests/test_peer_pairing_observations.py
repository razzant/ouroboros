"""Verify pairing against fabricated remote observations, with no SSH or browser processes."""
import json

import pytest

from ouroboros import peer_link_store, peer_links, peer_ssh_manager, places
from ouroboros.gateway.schema import contract_typed_dict, json_schema_for, validate_ingress
from ouroboros.install_identity import acting_as
from ouroboros.peer_ssh_exec import PeerSshCommandResult
from tests import test_peer_ssh_pairing

synthetic_pairing = test_peer_ssh_pairing.synthetic_pairing


@pytest.fixture
def paired(synthetic_pairing, monkeypatch):
    here, there, invite = synthetic_pairing

    def introduce(_url, token, body, **_kwargs):
        with acting_as(there):
            return peer_links.introduce(there, token, body, expected_remote=True)

    monkeypatch.setattr(peer_links, "_post_introduce", introduce)
    with acting_as(here):
        link = peer_links.accept_invite(here, invite["invite"], ssh_alias="box-dev", may_start=False,
                                       _start_channel=lambda: "b" * 12, _ssh_auto=True)
    return here, there, link


@pytest.mark.parametrize("observation,read_error,confirm_error", [
    ("different", None, (409, "remote_code_mismatch")),
    ("non_ascii", (502, "remote_code_unreadable"), (502, "remote_code_unreadable")),
    ("missing", (409, "remote_link_missing"), (409, "remote_link_missing")),
    ("conflicting_terms", (503, "pairing_terms_unconfirmed"), (503, "pairing_terms_unconfirmed")),
    ("unreported", None, (503, "pairing_terms_unconfirmed")),
])
def test_code_observation_is_not_local_or_two_sided_consent(paired, monkeypatch, observation, read_error, confirm_error):
    here, there, link = paired
    lid, local_code = link["link_id"], link["code"]
    wrong_code = f"{(int(local_code) + 1) % 1000000:06d}"
    remote = peer_links.link_view(there, lid)
    if observation == "different":
        remote["code"] = wrong_code
    elif observation == "non_ascii":
        remote["code"] = "１２３４５６"
    elif observation == "missing":
        remote = None
    elif observation == "conflicting_terms":
        remote["remote_may_start"] = True  # here recorded False
    else:
        remote.pop("code_check")

    manager = peer_ssh_manager._PeerSshManager(here)

    def show(_lid, _alias, argv, **_kwargs):
        assert argv[1] == "show", "an unresolved comparison only reads"
        return PeerSshCommandResult(returncode=0, stdout=json.dumps({"link": remote}), stderr="")

    monkeypatch.setattr(manager, "_run_remote_for_link", show)
    # Use the ordinary owner-side entry even when the manager was not yet registered.
    monkeypatch.setattr(peer_ssh_manager, "get_manager", lambda *_a, **_kw: None)
    monkeypatch.setattr(peer_ssh_manager, "_manager_for_pairing", lambda _root: manager)
    with acting_as(here):
        if read_error:
            with pytest.raises(peer_link_store.PeerLinkError) as refused:
                manager.remote_code(lid)
            assert (refused.value.status, refused.value.code) == read_error
        else:
            assert manager.remote_code(lid) == {
                "link_id": lid, "ssh_alias": "box-dev",
                "remote_code": wrong_code if observation == "different" else local_code,
                "code_check": "pending" if observation == "different" else "unreported",
                "ssh_pending_step": "",
            }
        for confirm_remote in (False, True):
            with pytest.raises(peer_link_store.PeerLinkError) as refused:
                peer_ssh_manager.confirm_with_remote(here, lid, confirm_remote=confirm_remote)
            assert (refused.value.status, refused.value.code) == confirm_error
        assert peer_links.introduction_view(here, lid)["code_check"] == "pending"
        assert peer_links.introduction_view(here, lid)["ssh_pending_step"] == ""
        assert places.get_place(here, link["place_id"]).state == "paused"


@pytest.mark.parametrize("change", ["reserved", "confirmed", "revoked"])
def test_remote_code_observes_local_changes_during_the_code_read(paired, monkeypatch, change):
    here, there, link = paired
    lid = link["link_id"]
    remote = peer_links.link_view(there, lid)
    manager = peer_ssh_manager._PeerSshManager(here)
    calls = []

    def show(link_id, alias, argv, **_kwargs):
        calls.append((link_id, alias, argv))
        if change == "reserved":
            row = peer_link_store.read_registry(here)["links"][lid]
            peer_links.reserve_remote_confirmation(here, lid, row)
        elif change == "confirmed":
            peer_links.confirm(here, lid)
        else:
            peer_links.revoke(here, lid)
        return PeerSshCommandResult(returncode=0, stdout=json.dumps({"link": remote}), stderr="")

    monkeypatch.setattr(manager, "_run_remote_for_link", show)
    with acting_as(here):
        if change == "reserved":
            response = manager.remote_code(lid)
            assert response.get("ssh_pending_step") == "confirm"
            assert response["code_check"] == "pending"  # the local reservation isn't a confirmation there
        else:
            with pytest.raises(peer_link_store.PeerLinkError) as refused:
                manager.remote_code(lid)
            assert (refused.value.status, refused.value.code) == (409, "link_not_pending")
    assert calls == [(lid, "box-dev", ["link", "show", lid, "--json"])], "the read never writes to the peer"


@pytest.mark.parametrize("mode,expected_writes", [("both", 1), ("receiver_first", 0), ("here_only", 0)])
def test_a_verified_matching_pair_can_confirm(paired, monkeypatch, mode, expected_writes):
    here, there, link = paired
    lid = link["link_id"]
    calls = []
    manager = peer_ssh_manager._PeerSshManager(here)

    def observe(_lid, _alias, argv, **_kwargs):
        calls.append(argv[1])
        with acting_as(there):
            view = peer_links.confirm(there, lid) if argv[1] == "confirm" else peer_links.link_view(there, lid)
        return PeerSshCommandResult(returncode=0, stdout=json.dumps({"link": view}), stderr="")

    monkeypatch.setattr(manager, "_run_remote_for_link", observe)
    if mode == "receiver_first":
        with acting_as(there):
            peer_links.confirm(there, lid)
    with acting_as(here):
        assert manager.confirm_with_remote(lid, confirm_remote=mode != "here_only")["code_check"] == "confirmed"
        assert places.place_records(here).peer(link["place_id"])["may_start"] is False
        assert peer_links.introduction_view(here, lid)["remote_may_start"] is True
    assert calls == ["show"] + ["confirm"] * expected_writes
    assert peer_links.introduction_view(there, lid)["code_check"] == ("pending" if mode == "here_only" else "confirmed")


def test_connect_declares_an_optional_typed_code_read_refusal(paired):
    here, _, link = paired
    kind = contract_typed_dict("PeerConnectSshResponse")
    schema = json_schema_for(kind)
    assert "remote_read_refusal" in schema["properties"] and "remote_read_refusal" not in schema["required"]
    view = peer_links.link_view(here, link["link_id"])
    body = {"link": view, "ssh_alias": "box-dev", "remote_code": "", "code_check": "unreported", "remote_withdrawal": ""}
    assert not validate_ingress(body, kind)
    refusal = {"error": "pairing_terms_unconfirmed", "refusal_code": "pairing_terms_unconfirmed"}
    assert not validate_ingress({**body, "remote_read_refusal": refusal}, kind)
    assert validate_ingress({**body, "remote_read_refusal": "invalid"}, kind)
