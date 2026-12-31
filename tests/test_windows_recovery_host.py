"""Offline recovery: no real installation identifiers or restarts needed."""

import contextlib
import os
import pathlib
import re
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import platform_layer as platform, platform_win32_abi as abi


def test_host_witness_is_private_stable_and_remeasured(monkeypatch, caplog):
    value = "12345678-9abc-4def-8123-456789abcdef"
    key = object()
    registry = SimpleNamespace(
        HKEY_LOCAL_MACHINE=object(), KEY_QUERY_VALUE=1, KEY_WOW64_64KEY=256, REG_SZ=1,
        OpenKey=Mock(return_value=contextlib.nullcontext(key)), QueryValueEx=Mock(return_value=(value, 1)),
    )
    monkeypatch.setattr(abi, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setitem(sys.modules, "winreg", registry)
    host = platform.windows_recovery_host()
    registry.OpenKey.assert_called_once_with(registry.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0, 257)
    registry.QueryValueEx.assert_called_once_with(key, "MachineGuid")
    assert re.fullmatch("[0-9a-f]{64}", host) and value.replace("-", "") not in host
    registry.QueryValueEx.return_value = (value.upper(), 1)
    assert platform.windows_recovery_host() == host
    registry.QueryValueEx.return_value = ("2" + value[1:], 1)
    assert platform.windows_recovery_host() not in ("", host)
    for bad in ((value, 2), (None, 1), ("", 1), ("?" * 36, 1), (value.replace("-", ""), 1),
                ("00000000-0000-0000-0000-000000000000", 1), ("ffffffff-ffff-ffff-ffff-ffffffffffff", 1)):
        registry.QueryValueEx.return_value = bad
        assert platform.windows_recovery_host() == ""
    registry.QueryValueEx.side_effect = PermissionError(value)
    assert platform.windows_recovery_host() == ""
    assert value not in caplog.text.lower()


def test_other_platform_is_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(abi, "sys", SimpleNamespace(platform="linux"))
    assert platform.windows_recovery_host() == ""
    assert not platform.windows_recovery_fixed_drive(tmp_path)
    with pytest.raises(OSError):
        platform.windows_replace_unchanged(tmp_path / "stage", tmp_path / "ledger", b"")


@pytest.mark.skipif(sys.platform != "win32", reason="Windows volume API")
def test_native_recovery_volume(tmp_path):
    root = tmp_path.resolve(strict=True)
    if platform._kernel32.GetDriveTypeW(root.anchor) != 3:
        pytest.skip("needs local scratch on a fixed drive")
    assert platform.windows_recovery_fixed_drive(root)
    assert not platform.windows_recovery_fixed_drive(root / "missing")
    assert not platform.windows_recovery_fixed_drive(pathlib.Path("relative"))
    assert not platform.windows_recovery_fixed_drive(pathlib.Path(r"\\server\share\data"))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows paths")
def test_containing_mount_must_be_observed_and_fixed(monkeypatch, tmp_path):
    root = tmp_path.resolve(strict=True)

    def mount(path, buffer, length):
        assert path == str(root)
        buffer.value = "C:\\mount\\"
        return True

    kernel = SimpleNamespace(GetVolumePathNameW=mount, GetDriveTypeW=Mock())
    monkeypatch.setattr(abi, "_kernel32", kernel)
    for kind in range(7):
        kernel.GetDriveTypeW.return_value = kind
        assert platform.windows_recovery_fixed_drive(root) is (kind == 3)
        kernel.GetDriveTypeW.assert_called_with("C:\\mount\\")
    kernel.GetDriveTypeW.return_value = 3
    kernel.GetVolumePathNameW = Mock(return_value=False)
    assert not platform.windows_recovery_fixed_drive(root)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing and POSIX rename")
def test_publish_excludes_append_through_native_rename(tmp_path, monkeypatch):
    target, stage = tmp_path / "ledger-\U0001f40d.jsonl", tmp_path / "stage"
    original = b"\x00" * (1024 * 1024) + b"\r\n"
    target.write_bytes(original)
    stage.write_bytes(b"new\n")
    rename = abi._kernel32.SetFileInformationByHandle

    def contend(*args):
        # Both opening paths in utils._open_jsonl_append, after the last byte check.
        with pytest.raises(PermissionError):
            os.close(os.open(target, os.O_APPEND | os.O_WRONLY | os.O_CREAT | os.O_BINARY))
        with pytest.raises(PermissionError):
            target.open("ab", buffering=0).close()
        return rename(*args)

    witness = Mock(side_effect=contend)
    monkeypatch.setattr(abi._kernel32, "SetFileInformationByHandle", witness)
    platform.windows_replace_unchanged(stage, target, original)
    witness.assert_called_once()
    assert not stage.exists()
    with target.open("ab") as stream:
        stream.write(b"late\n")
    assert target.read_bytes() == b"new\nlate\n"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing and POSIX rename")
def test_publish_refuses_open_writer_changed_bytes_and_rename_conflict(tmp_path):
    target, stage = tmp_path / "ledger", tmp_path / "stage"
    target.write_bytes(b"old")
    stage.write_bytes(b"new")
    with target.open("ab") as writer:
        with pytest.raises(PermissionError):
            platform.windows_replace_unchanged(stage, target, b"old")
        writer.write(b"!")
    for expected in (b"old", b"old!!", b"old?"):
        with pytest.raises(ValueError):
            platform.windows_replace_unchanged(stage, target, expected)
    with target.open("rb"):  # CPython reader permits the comparison but denies DELETE.
        with pytest.raises(PermissionError):
            platform.windows_replace_unchanged(stage, target, b"old!")
    assert target.read_bytes() == b"old!" and stage.read_bytes() == b"new"
    platform.windows_replace_unchanged(stage, target, b"old!")
    assert target.read_bytes() == b"new" and not stage.exists()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows sharing and POSIX rename")
def test_unsupported_rename_never_retries_without_hold(tmp_path, monkeypatch):
    import ctypes

    target, stage = tmp_path / "ledger", tmp_path / "stage"
    target.write_bytes(b"old")
    stage.write_bytes(b"new")

    def unsupported(*args):
        ctypes.set_last_error(87)  # ERROR_INVALID_PARAMETER: no FileRenameInfoEx here
        return False

    monkeypatch.setattr(abi._kernel32, "SetFileInformationByHandle", unsupported)
    with pytest.raises(OSError) as exc:
        platform.windows_replace_unchanged(stage, target, b"old")
    assert exc.value.winerror == 87
    assert target.read_bytes() == b"old" and stage.read_bytes() == b"new"
