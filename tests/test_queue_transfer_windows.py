"""Native Windows custody of synthetic queue originals (#7113)."""
from __future__ import annotations

import hashlib
import os

import pytest

from ouroboros import platform_layer, platform_tcp_owner
from ouroboros.utils import write_owner_only_bytes
from supervisor import queue_transfer as transfer
from supervisor import queue_transfer_codec as codec
from tests._queue_transfer import DISPATCH, INTENT, SNAP, _land, _read, _save, _task, _verified_return
from tests._queue_transfer import profile as profile
from tests._queue_transfer import root as root

pytestmark = pytest.mark.skipif(os.name != "nt", reason="requires Windows file security and rename semantics")


@pytest.fixture
def pair(profile):
    packet = profile / transfer.PACKET_REL
    transfer._new_folder(packet)
    return profile / "state" / SNAP, packet / SNAP


def _write(path, protected):
    if protected:
        write_owner_only_bytes(path, b"{}")
    else:
        path.write_bytes(b"{}")


def _changed(before, after):
    if after is None:
        return ["missing"]
    return sorted(k for k in before.keys() | after.keys() if before.get(k, ...) != after.get(k, ...))


@pytest.mark.parametrize("protected", [False, True], ids=["inherited", "protected"])
def test_original_round_trip(pair, protected):
    _write(pair[0], protected)
    expected = codec._read(pair[0])[1]
    with pair[0].open("rb") as file:
        owner, dacl = platform_tcp_owner.windows_stored_file_security(file.fileno())
        if protected:  # Existing v1 manifests hashed GetSecurityInfo's bytes on these files.
            assert (owner, dacl) == platform_tcp_owner._handle_security(file.fileno())
    assert expected["owner"] == hashlib.sha256(owner).hexdigest()
    assert dacl is not None and expected["dacl"] == hashlib.sha256(dacl).hexdigest()
    for source, target in (pair, pair[::-1]):
        transfer._move(source, target, expected)
        with pytest.raises(FileNotFoundError):
            source.lstat()
        assert not _changed(expected, transfer._read(target)[1])


@pytest.mark.parametrize("custom", [False, True], ids=["inherited", "distinct-protected"])
def test_move_refuses_changed_dacl_on_the_same_file(pair, custom):
    from ouroboros.win_hosting_setup import _set_security

    source, target = pair
    _write(source, False)
    if custom:
        _set_security(source, "D:P(A;;FA;;;OW)(A;;FR;;;SY)")
    expected = transfer._read(source)[1]
    if custom:
        _set_security(source, "D:P(A;;FA;;;OW)(A;;FA;;;SY)")
    else:
        platform_layer.restrict_to_owner(str(source))
    current = transfer._read(source)[1]
    assert _changed(expected, current) == ["dacl"]
    with pytest.raises(ValueError):
        transfer._move(source, target, expected)
    with pytest.raises(FileNotFoundError):
        target.lstat()
    assert not _changed(current, transfer._read(source)[1])


def test_move_never_replaces_an_occupied_name(pair):
    source, target = pair
    _write(source, False)
    write_owner_only_bytes(target, b"new arrival")
    before = [transfer._read(path)[1] for path in pair]
    with pytest.raises(FileExistsError):
        transfer._move(source, target, before[0])
    for path, expected in zip(pair, before):
        assert not _changed(expected, transfer._read(path)[1])


def test_dacl_change_after_rename_stops_isolation_with_all_originals_and_copies(root, monkeypatch):
    state, packet = root / "state", root / transfer.PACKET_REL
    _save(root, _task("saved"))
    before = transfer.read_inputs(root)
    transfer.freeze(root, intent=INTENT)
    rename = transfer.rename_exclusive

    def protect_after_rename(source, target):
        rename(source, target)
        if target == packet / SNAP:
            platform_layer.restrict_to_owner(str(target))

    monkeypatch.setattr(transfer, "rename_exclusive", protect_after_rename)
    with pytest.raises(ValueError):
        transfer.isolate(root, intent=INTENT)
    assert _read(packet / "manifest")["files"] == before.inventory
    assert _changed(before.inventory[SNAP], transfer._read(packet / SNAP)[1]) == ["dacl"]
    with pytest.raises(FileNotFoundError):
        (state / SNAP).lstat()
    for name, raw in before.raw.items():
        assert (packet / (name + ".copy")).read_bytes() == raw
        if name != SNAP:
            assert transfer._read(state / name) == (raw, before.inventory[name])


def test_inherited_and_protected_originals_survive_abandon_and_return(root):
    def publish(tid):
        _save(root, _task(tid))
        platform_layer.restrict_to_owner(str(root / "state" / DISPATCH))
        saved = transfer.read_inputs(root)
        assert saved.inventory[SNAP]["dacl"] != saved.inventory[DISPATCH]["dacl"]
        return saved

    first = publish("saved")
    transfer.freeze(root, intent=INTENT)
    step = transfer.isolate(root, intent=INTENT)
    assert transfer.read_packet(root, intent=INTENT, step=step) == first
    transfer.abandon(root, intent=INTENT)
    assert transfer.read_inputs(root) == first

    transfer.freeze(root, intent=INTENT)
    assert transfer.isolate(root, intent=INTENT) == step
    packet = _land(root, step)
    later = publish("later")
    assert {row["id"] for row in _verified_return(root, step)["pending"]} == {"saved", "later"}
    archive = packet.with_name("queue_returned-" + step["sha256"])
    for name in first.inventory:
        assert transfer._read(archive / name) == (first.raw[name], first.inventory[name])
        assert transfer._read(archive / "applied" / (name + ".old")) == (later.raw[name], later.inventory[name])
