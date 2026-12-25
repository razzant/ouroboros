"""The permission-granting recursive removal every retirer of a copied tree shares.

``shutil.rmtree(ignore_errors=True)`` silently FAILS on read-only files (Windows git pack and
object files under ``.git``, copies that keep read-only modes), leaving the tree behind forever.
``force_rmtree`` clears the owner bits and retries, only inside the tree and never through a
link, so worktree and genesis-project teardown, review evidence copies and the custody trash of
a settled drive are really removed. Best effort: the caller checks whether the path is gone.
"""

from __future__ import annotations

import os
import pathlib
import shutil
import stat
from typing import Any, Callable


def _permission_retry(root: str) -> Callable:
    def _linked(info):  # a link, or a Windows junction (reparse point)
        return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)

    def _grant(target, bits):
        info = os.lstat(target)  # one look: the mode written is this entry's own
        if os.path.commonpath([root, target]) == root and not _linked(info):
            os.chmod(target, stat.S_IMODE(info.st_mode) | bits)

    def _on_error(func, p, _exc):
        p = os.path.abspath(p)  # a relative tree reports relative paths
        try:
            if func in (os.unlink, os.remove, os.rmdir):
                if os.path.dirname(p) != os.path.dirname(root):
                    _grant(os.path.dirname(p), stat.S_IRWXU)
                _grant(p, stat.S_IRWXU if os.path.isdir(p) else stat.S_IWRITE | stat.S_IREAD)
                func(p)
            elif not _linked(os.lstat(p)) and os.path.isdir(p):
                _grant(p, stat.S_IRWXU)
                shutil.rmtree(p, onerror=_on_error)
        except Exception:
            pass

    return _on_error


def force_rmtree(path: Any) -> None:
    """Best-effort recursive delete, granting owner bits only inside the tree; never follows links."""
    root = os.path.abspath(os.fspath(path))
    try:
        shutil.rmtree(pathlib.Path(path), onerror=_permission_retry(root))
    except Exception:
        pass


def force_remove_child(path: pathlib.Path, *, remove: Callable) -> None:
    """Remove one child of a verified disposable container. The same permission retry may grant its
    parent (the container), but the remover never traverses siblings. The caller verifies absence.
    Only a real directory uses ``shutil.rmtree``; a file/link uses ``os.unlink`` (junction: ``os.rmdir``)."""
    retry = _permission_retry(os.path.abspath(path.parent))
    if remove is shutil.rmtree:
        shutil.rmtree(path, onerror=retry)
    else:
        try:
            remove(path)
        except PermissionError:
            retry(remove, path, None)


__all__ = ["force_rmtree"]
