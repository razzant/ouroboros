"""The launcher's real bridge class over a local server, without starting another application or a window."""
from __future__ import annotations

import ast
import logging
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

LAUNCHER = Path(__file__).resolve().parents[1] / "launcher.py"


def native_file_api(port, read_sizes=None, data_root=None, **names):
    """``launcher.MainApi`` as ``main`` builds it, headless, and the launcher's digest. Its class body runs here, so a
    name it newly reads at class time fails in the default lane, not only inside a browser run. With ``read_sizes``
    every read of the server is recorded and must be bounded; ``names`` are what else of the launcher a test puts there."""
    from ouroboros.desktop_files import FileBridge
    from ouroboros.launcher_background import DesktopApi
    from ouroboros.loopback_http import open_url

    [main_api] = [node for node in ast.walk(ast.parse(LAUNCHER.read_text(encoding="utf-8")))
                  if isinstance(node, ast.ClassDef) and node.name == "MainApi"]

    def open_recorded(*args, **kwargs):
        response = open_url(*args, **kwargs)
        original = response.read

        def read(size=-1):
            assert 0 < size <= 1024 * 1024, "native download must stream bounded reads"
            read_sizes.append(size)
            return original(size)

        response.read = read
        return response

    namespace = {"actual_port": port, "host": "127.0.0.1", "_generation_at": None, "DATA_DIR": data_root, "log": logging.getLogger(__name__),
                 "FileBridge": FileBridge, "DesktopApi": DesktopApi, "background": None, "_shell_facts": lambda: {},
                 "SimpleNamespace": SimpleNamespace, **names}
    exec(compile(ast.Module(body=[main_api], type_ignores=[]), str(LAUNCHER), "exec"), namespace)
    api = namespace["MainApi"]()
    if read_sizes is not None:
        api._open_url = open_recorded
    return api, sha256(LAUNCHER.read_bytes()).hexdigest()
