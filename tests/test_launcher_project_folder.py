"""The Windows desktop bridge stages one native folder selection."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock


def test_native_project_picker_returns_one_path_or_cancellation(monkeypatch):
    from ouroboros.launcher_background import DesktopApi

    api = DesktopApi()
    if sys.platform != "win32":
        assert not hasattr(api, "pick_project_folder")
        return
    path = r"D:\Projects\Field notes"
    pick = Mock(side_effect=[(path,), None])
    monkeypatch.setitem(sys.modules, "webview", SimpleNamespace(FOLDER_DIALOG=20))
    api._background = SimpleNamespace(window=SimpleNamespace(create_file_dialog=pick))
    assert api.pick_project_folder() == {"path": path}
    assert api.pick_project_folder() == {"path": None}
    assert pick.call_count == 2
    pick.assert_called_with(20, directory=str(Path.home()), allow_multiple=False)
