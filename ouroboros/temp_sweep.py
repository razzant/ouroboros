"""The stale temp sweep: orphaned atomic-write temps and the script fallback a hard kill left.

``utils.atomic_write_json`` writes to a unique ``.{name}.tmp.<pid>.<tid>.<uuid>`` sibling and
``os.replace``s it into place; a SIGKILL between create and rename orphans the temp. The
maintenance child's ``temp_sweep`` job reaps those in the atomic writers' directories once per
installed release; the server sweeps the ``tmp_scripts`` fallback at startup.
"""
from __future__ import annotations

import os
import pathlib
import re
import stat
import threading
import time
import uuid
from typing import Iterator

# Where the atomic writers place their temp siblings (the data root's own files aside): the
# temp sweep walks only these, pruning trees with an owner of their own (a child drive goes
# whole with its drive's GC; checkouts and runtimes are foreign; the custody trash is being
# deleted, maybe right now). Never ``observability/`` but the small folder its loose bodies are
# staged in (``platform_file_rename.staged_beneath``), and never the Project shelves an owner
# Reset set aside (``projects/.before-reset-*``): they are the owner's record now, no writer
# of ours works there and nothing automatic removes from them.
ATOMIC_TEMP_DIRS = ("state", "logs", "memory", "projects", "task_results")
_ATOMIC_TEMP_PRUNED = (("state", "headless_tasks"), ("state", "review_checkouts"), ("state", "cx"),
                       ("state", "custody_trash"))


# A file name is at most 255 bytes on the filesystems Ouroboros runs on (a physical limit).
_NAME_MAX_BYTES = 255
# What the writers put after the final ``.tmp.``: pid, tid and an 8-hex uuid (``atomic_temp_path``), pid and an 8-hex
# uuid (``observability``), pid and a 32-hex uuid (``verified_download``, ``betterleaks_runtime``), or a 32-hex uuid
# alone (``chat_annotations``, ``peer_link_store``).
_SIGNATURE = re.compile(r"(?:[0-9]+\.){1,2}[0-9a-f]{8}|(?:[0-9]+\.)?[0-9a-f]{32}")
_SCRIPT_NAME = re.compile(r"script_[0-9a-f]{32}\.(?:py|sh|js|cjs|mjs)")  # tools/shell.py fallback writer


def is_atomic_temp(name: str) -> bool:
    """A temporary in one of the writers' forms (``_SIGNATURE``) after the final ``.tmp.`` of a dotfile, so neither a
    user dotfile such as ``.config.tmp.backup`` nor a file saved as ``.report.tmp.2026`` matches."""
    suffix = name.rsplit(".tmp.", 1)
    return name.startswith(".") and len(suffix) == 2 and bool(_SIGNATURE.fullmatch(suffix[1]))


def atomic_temp_path(path: pathlib.Path, *, tag: str = "") -> pathlib.Path:
    """The sibling temp name every atomic writer uses, ``.{name}.tmp.<pid>.<tid>.<uuid>``: the one
    signature this sweep reaps, so a hard kill's leftover is reclaimed instead of surviving beside
    the file it was meant to replace (and, in an artifact folder, being listed as a deliverable).
    A writer's own ``tag`` (``.{name}.{tag}.tmp…``) lets it know its own siblings; it is never cut.
    A name too long to fit beside that suffix keeps a prefix and a digest of the whole name."""
    path = pathlib.Path(path)
    suffix = f"{'.' + tag if tag else ''}.tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}"
    stem = path.name
    room = _NAME_MAX_BYTES - 1 - len(suffix.encode("utf-8"))
    # POSIX may have returned surrogate-escaped bytes in this basename. Measure
    # those filesystem bytes, not a strict UTF-8 rendering of the name as prose.
    name_bytes = stem.encode("utf-8", "surrogateescape")
    if len(name_bytes) > room:
        import hashlib

        digest = "~" + hashlib.sha256(name_bytes).hexdigest()[:12]
        keep = name_bytes[:max(0, room - len(digest))].decode("utf-8", "ignore")
        stem = keep + digest
    return path.with_name(f".{stem}{suffix}")


def _atomic_temp_candidates(root: pathlib.Path) -> Iterator[pathlib.Path]:
    yield from root.glob(".*.tmp.*")
    yield from root.glob("opened_files/.*.tmp.*")  # beside the copies; what stands inside their folders is a person's
    yield from root.glob("observability/blobs/.staged/.*.tmp.*")
    pruned = {root.joinpath(*parts) for parts in _ATOMIC_TEMP_PRUNED}
    for rel in ATOMIC_TEMP_DIRS:
        for current, dirs, files in os.walk(root / rel):  # never follows a symlinked directory
            here = pathlib.Path(current)
            dirs[:] = [name for name in dirs if here / name not in pruned
                       and not (rel == "projects" and here == root / rel and name.startswith(".before-reset-"))]
            yield from (here / name for name in files if name.startswith(".") and ".tmp." in name)


def _sweep_fallback_scripts(root: pathlib.Path, cutoff: float) -> int:
    from ouroboros.confined_files import confined_directory

    removed = 0
    try:
        with confined_directory(root, ("tmp_scripts",)) as directory:
            for name, is_dir in directory.entries():
                if is_dir or not _SCRIPT_NAME.fullmatch(name):
                    continue
                path = root / "tmp_scripts" / name
                try:
                    info = path.lstat() if directory.api else os.stat(name, dir_fd=directory.handle, follow_symlinks=False)
                    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_mtime > cutoff
                            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                        continue
                    if directory.api:  # Windows exposes no dir_fd unlink: revalidate the parent name before removing.
                        with confined_directory(root, ("tmp_scripts",)) as current:
                            if current.revision()[:2] == directory.revision()[:2] and path.lstat() == info:
                                path.unlink()
                            else:
                                continue
                    else:
                        os.unlink(name, dir_fd=directory.handle)
                    removed += 1
                except OSError:
                    continue
    except OSError:
        pass  # missing, linked or unavailable fallback directory: nothing to retire
    return removed


def sweep_stale_temp_files(root: pathlib.Path, *, min_age_sec: float = 3600.0,
                           atomic_temps: bool = True, scripts: bool = True) -> int:
    """Remove orphaned atomic-write temp files left behind by a hard kill.

    ``atomic_write_json`` writes to a unique ``.{name}.tmp.<pid>.<tid>.<uuid>``
    sibling then ``os.replace``s it into place; a SIGKILL between create and
    rename can orphan the temp file (its try/finally cleanup never runs). This
    sweeps the atomic writers' directories (``ATOMIC_TEMP_DIRS``, never the whole
    root) for such temp files older than ``min_age_sec`` — the age guard avoids
    deleting a temp file from an in-flight write in another process.
    Returns the number removed. Best-effort: never raises.

    Only files whose suffix after the final ``.tmp.`` is a writer's form
    (``is_atomic_temp``) are reaped, so a legitimate user dotfile such as
    ``.config.tmp.backup`` or a result saved as ``.report.tmp.2026`` is never deleted.

    The data-root ``tmp_scripts/`` fallback is in scope too (CPL4-C20):
    ``tools/shell.py`` unlinks its ``script_<uuid>.<ext>`` files in a
    ``finally``, so one that survived is a hard-kill orphan. Only the
    TOP-LEVEL fallback dir is swept here — task-drive copies die with their
    drive's own GC prune — and only at startup, when no script can be live
    (``scripts``); the walk for atomic temps (``atomic_temps``) is the maintenance
    child's ``temp_sweep`` job, once per installed release (ouroboros/maintenance.py).
    """
    root = pathlib.Path(root)
    if not root.is_dir():
        return 0
    now = time.time()
    removed = _sweep_fallback_scripts(root, now - min_age_sec) if scripts else 0
    try:
        candidates = list(_atomic_temp_candidates(root)) if atomic_temps else []
    except OSError:
        return removed
    for tmp in candidates:
        try:
            if not is_atomic_temp(tmp.name) or not tmp.is_file():
                continue  # never an unrelated dotfile that happens to match
            if now - tmp.stat().st_mtime < min_age_sec:
                continue
            tmp.unlink()
            removed += 1
        except OSError:
            continue
    return removed
