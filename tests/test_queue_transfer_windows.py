"""Native Windows custody of synthetic queue originals (#7113)."""
from __future__ import annotations

import os
from contextlib import contextmanager

import pytest

from ouroboros import platform_layer, platform_tcp_owner
from ouroboros.confined_files import ConfinedDirectory
from ouroboros.utils import write_owner_only_bytes
from supervisor import queue_transfer as transfer
from tests._queue_transfer import SNAP
from tests._queue_transfer import profile as profile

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
def test_original_round_trip(pair, protected, monkeypatch):
    _write(pair[0], protected)
    with _probe(monkeypatch, pair, protected):
        expected = transfer._read(pair[0])[1]
        for source, target in (pair, pair[::-1]):
            transfer._move(source, target, expected)
            with pytest.raises(FileNotFoundError):
                source.lstat()
            changed = _changed(expected, transfer._read(target)[1])
            assert not changed


def test_move_refuses_changed_dacl_on_the_same_file(pair):
    source, target = pair
    _write(source, False)
    expected = transfer._read(source)[1]
    platform_layer.restrict_to_owner(str(source))
    current = transfer._read(source)[1]
    changed = _changed(expected, current)
    assert changed == ["dacl"]
    with pytest.raises(ValueError, match="^queue original changed before move$"):
        transfer._move(source, target, expected)
    with pytest.raises(FileNotFoundError):
        target.lstat()
    changed = _changed(current, transfer._read(source)[1])
    assert not changed


def test_move_never_replaces_an_occupied_name(pair):
    source, target = pair
    _write(source, False)
    write_owner_only_bytes(target, b"new arrival")
    before = [transfer._read(path)[1] for path in pair]
    with pytest.raises(FileExistsError):
        transfer._move(source, target, before[0])
    for path, expected in zip(pair, before):
        changed = _changed(expected, transfer._read(path)[1])
        assert not changed


# Temporary #7113 measurements. Remove this section and the _probe context after the native run.
def _kernel_security(fd):
    """Digest the self-relative descriptor independently of the platform layer's GetSecurityInfo."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    get = platform_layer._advapi32["GetKernelObjectSecurity"]
    get.argtypes = (wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.LPDWORD)
    get.restype = wintypes.BOOL
    handle, flags = msvcrt.get_osfhandle(fd), 0x1 | 0x4  # OWNER | DACL
    size = wintypes.DWORD()
    get(handle, flags, None, 0, ctypes.byref(size))
    if ctypes.get_last_error() != 122 or not size.value:  # ERROR_INSUFFICIENT_BUFFER
        raise ctypes.WinError(ctypes.get_last_error())
    descriptor = ctypes.create_string_buffer(size.value)
    if not get(handle, flags, descriptor, len(descriptor), ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    return transfer._digest(descriptor.raw)


def _comparison(before, after):
    _, fields, original = before
    _, current, observed = after
    changed = ",".join(_changed(fields, current)) or "none"
    same = " ".join(f"{api}={value == observed[api]}" for api, value in original.items() if api in observed)
    return f"changed={changed} same({same})"


def _reverse(pair, seen, note):
    source, target = pair
    moved = next(row for row in seen if row[0] == target)
    note(f"_move out {_comparison(seen[0], moved)}")
    try:
        if seen[-1][0] == target and moved[1] is not None:
            # Only in this synthetic pair, use the actual landing as the reverse baseline.
            transfer._move(target, source, moved[1])
    finally:
        if seen[-1][0] == source:
            note(f"_move back {_comparison(moved, seen[-1])} restored={seen[0] == seen[-1]}")


def _alternative(pair, protected, seen, note):
    fresh = tuple(path.with_name("alternative.json") for path in pair)
    _write(fresh[0], protected)
    transfer._read(fresh[0])
    for leg, (source, target) in zip(("out", "back"), (fresh, fresh[::-1])):
        with ConfinedDirectory(source.parent) as start, ConfinedDirectory(target.parent) as end:
            handle, info = start.open(source.name)  # fstat, not the potentially wider volume ID from stat
            handle.close()  # no reader can deny DELETE to the rename handle
            stamp = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]
            start.move_selected(source.name, end, target.name, stamp)
        transfer._read(target)
        note(f"move_selected {leg} {_comparison(*seen[-2:])}")


@contextmanager
def _probe(monkeypatch, pair, protected):
    """Observe the exact reads compared by _move, including a transient mismatch."""
    read, query = transfer._read, platform_tcp_owner._handle_security
    seen = []

    def observe(path, **kwargs):
        native = {}

        def security(fd):
            owner, dacl = query(fd)
            native["GetSecurityInfo.owner"] = transfer._digest(owner)
            native["GetSecurityInfo.dacl"] = transfer._digest(dacl) if dacl is not None else None
            native["GetKernelObjectSecurity"] = _kernel_security(fd)
            return owner, dacl

        with monkeypatch.context() as patch:
            patch.setattr(platform_tcp_owner, "_handle_security", security)
            raw, fields = read(path, **kwargs)
        seen.append((path, fields, native))
        return raw, fields

    monkeypatch.setattr(transfer, "_read", observe)
    try:
        yield
    except ValueError as error:
        if error.args != ("queue original changed during move",):  # queue_transfer.py:786
            raise
        note = getattr(error, "add_note", print)  # pytest captures stdout on Python 3.10
        try:
            _reverse(pair, seen, note)
        except Exception as reverse:
            note(f"reverse probe raised {type(reverse).__name__}")
        try:
            _alternative(pair, protected, seen, note)
        except Exception as alternative:
            note(f"move_selected raised {type(alternative).__name__}")
        raise
    if not seen[0][2]:
        pytest.fail("No independent Windows security sample", pytrace=False)
    for row in seen[1:]:
        if row[2] != seen[0][2]:
            pytest.fail(_comparison(seen[0], row), pytrace=False)
