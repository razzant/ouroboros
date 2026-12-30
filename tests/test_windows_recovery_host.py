"""Offline recovery: no real installation identifiers or restarts needed."""

import contextlib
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
