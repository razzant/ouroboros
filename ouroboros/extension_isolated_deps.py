"""A skill's own Python packages, and the rule that its handlers run one at a time.

Packages: the per-call child (``extension_process_runner``) is the one process that puts a skill's
packages on its import path, once, before the plugin is imported and until the process ends
(``expose_isolated_packages``). The host never does, so nothing has to be taken off again.
Handlers: ``one_handler`` and ``one_async_handler`` hold a skill's short callbacks apart from each
other and never from another skill's.
"""

from __future__ import annotations

import asyncio
import importlib
import pathlib
import sys
import threading
from contextlib import asynccontextmanager, contextmanager
from typing import AsyncIterator, Dict, Iterator, List

from ouroboros.skill_loader import _SKILL_DIR_CACHE_NAMES

_lock = threading.RLock()
_handler_locks: Dict[str, threading.Lock] = {}  # one per skill folder


def is_skill_cache_path(path: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        return False
    return any(part in _SKILL_DIR_CACHE_NAMES for part in rel_parts)


def _env_python_minor(env_root: pathlib.Path):
    """``(major, minor)`` that the environment's ``pyvenv.cfg`` records, or None when it records none."""
    try:
        lines = (env_root / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return None
    cfg = {key.strip().lower(): value.strip() for key, sep, value in (line.partition("=") for line in lines) if sep}
    parts = (cfg.get("version") or cfg.get("version_info") or "").split(".")
    try:
        return int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return None


def _isolated_python_site_dirs(skill_dir: pathlib.Path) -> List[pathlib.Path]:
    """The environment's packages for THIS interpreter: another Python's packages are not importable here.

    POSIX names the minor in the path (``lib/pythonX.Y``); Windows keeps one ``Lib`` and records the minor only in
    ``pyvenv.cfg``, so an environment built by another minor contributes nothing there either."""
    env_root = pathlib.Path(skill_dir) / ".ouroboros_env" / "python"
    candidates = [env_root / "lib" / "python{}.{}".format(*sys.version_info[:2]) / "site-packages"]
    if _env_python_minor(env_root) in (None, tuple(sys.version_info[:2])):
        candidates.append(env_root / "Lib" / "site-packages")
    out: List[pathlib.Path] = []
    for path in candidates:
        try:
            resolved = path.resolve()
            resolved.relative_to(pathlib.Path(skill_dir).resolve())
        except Exception:
            continue
        if resolved.is_dir() and resolved not in out:
            out.append(resolved)
    return out


def invalidate_import_caches() -> None:
    """Run ``importlib.invalidate_caches()`` under the importer-cache lock.

    CPython's ``PathFinder`` sweep snapshots ``sys.path_importer_cache`` and
    then deletes its ``None`` entries by key, so two overlapping sweeps can
    delete one key twice (``KeyError``).  Every Ouroboros-owned sweep holds
    ``_lock``; plugin import, register and handlers do not.
    """
    with _lock:
        importlib.invalidate_caches()


def expose_isolated_packages(skill_dir: pathlib.Path) -> None:
    """Put the skill's reviewed packages first on this process's import path, for the rest of its life.

    Called only in the per-call child, after the skill was admitted and right before its plugin is
    imported. The folders are only searched: their ``.pth`` files never run."""
    for site_dir in _isolated_python_site_dirs(skill_dir):
        sys.path.insert(0, str(site_dir))
    invalidate_import_caches()


def _handler_lock(skill_dir: pathlib.Path) -> threading.Lock:
    """The lock of one skill payload; two spellings of one folder are one skill."""
    try:
        key = str(pathlib.Path(skill_dir).resolve())
    except OSError:
        key = str(skill_dir)
    with _lock:
        return _handler_locks.setdefault(key, threading.Lock())


@contextmanager
def one_handler(skill_dir: pathlib.Path) -> Iterator[None]:
    """Run one short handler (or the load) of a skill while none of its others runs: a skill author may rely on
    it (the Telegram card renderer reads a message id, sends and records it). Not re-entrant."""
    with _handler_lock(skill_dir):
        yield


@asynccontextmanager
async def one_async_handler(skill_dir: pathlib.Path) -> AsyncIterator[None]:
    """``one_handler`` for a coroutine: it polls, so the event loop never blocks on another thread's handler."""
    lock = _handler_lock(skill_dir)
    while not lock.acquire(blocking=False):
        await asyncio.sleep(0.01)
    try:  # no await since the grant: a cancellation arrives while polling or inside the handler
        yield
    finally:
        lock.release()
