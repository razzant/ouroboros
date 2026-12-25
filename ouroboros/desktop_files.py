"""Files the desktop app puts on the person's disk or opens there: a download, the copy behind Open, a file of Files.

A file lands whole or not at all: its bytes arrive under a temporary name in the same folder and take the first free
name (``report.docx``, ``report-1.docx``) only once all of them are there (``save_new``).

Open hands a delivered document to another program, where the person may change it, so the copy is theirs from then on.
Each document has one copy, ``opened_files/<name>-<start of its SHA-256>/<name>.<ext>`` in the data folder, and opening
the document again opens that copy, changes included; Download saves the document as it was delivered. The folder's name is
the only record: a file whose bytes still match it was never changed, and the maintenance child removes it a retention term
after it was last opened (``prune_unchanged_copies``). An edited copy, and everything beside it, is removed by nobody but
the person. Storage counts the place as ``opened_files``.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import itertools
import json
import logging
import os
import pathlib
import re
import shutil
import stat
import subprocess
import urllib.parse
from typing import Any, BinaryIO, Callable, Dict, Iterator, Optional

from ouroboros.loopback_http import open_url
from ouroboros.platform_file_rename import publish_new
from ouroboros.platform_layer import open_path_external
from ouroboros.retention import age_cutoff, get_gc_retention_days, keep_until
from ouroboros.temp_sweep import atomic_temp_path

log = logging.getLogger(__name__)
OPENED_DIR = "opened_files"
_DIGEST_CHARS = 12  # of the folder's name: enough to tell documents and edits apart, short enough to read past
_STEM_CHARS, _SUFFIX_CHARS = 40, 10  # of the document's name in its folder's: a Windows path has little room
_COPY_FOLDER = re.compile(r".*-([0-9a-f]{%d})" % _DIGEST_CHARS, re.DOTALL)
_FOLDER_LITTER = frozenset({".DS_Store", "Thumbs.db"})  # what a file manager leaves where it looked
Write = Callable[[BinaryIO], Any]


def _leaf(filename: Any) -> str:
    name = pathlib.Path(str(filename or "")).name
    return name if name.strip(".") else "download"


def _digest(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:_DIGEST_CHARS]


def _unchanged(path: pathlib.Path, digest: str) -> Optional[bool]:
    """Whether a file still holds the bytes delivered; None when it cannot be read now (another program keeps it). One
    saved over while it was read here is not the file that was read."""
    try:
        before = path.lstat()
        same = stat.S_ISREG(before.st_mode) and _digest(path) == digest
        after = path.lstat()
        return same and (before.st_ino, before.st_mtime_ns, before.st_size) == (after.st_ino, after.st_mtime_ns, after.st_size)
    except OSError:
        return None


@contextlib.contextmanager
def _whole(directory: pathlib.Path, name: str, write: Write) -> Iterator[pathlib.Path]:
    """All the bytes ``write`` gives, under a temporary name in ``directory`` that is gone when the caller is done."""
    directory.mkdir(parents=True, exist_ok=True)
    staged = atomic_temp_path(directory / name)
    try:
        with staged.open("xb") as handle:
            write(handle)
        yield staged
    finally:
        with contextlib.suppress(OSError):
            staged.unlink()


def save_new(directory: pathlib.Path, filename: Any, write: Write) -> pathlib.Path:
    """The bytes as a new file in ``directory`` under the first free name; nothing there is replaced or left in part."""
    name = pathlib.PurePath(_leaf(filename))
    with _whole(directory, name.name, write) as staged:
        for number in itertools.count():
            target = directory / (f"{name.stem}-{number}{name.suffix}" if number else name.name)
            with contextlib.suppress(FileExistsError):
                publish_new(staged, target)
                return target


def open_copy(data_root: Any, filename: Any, write: Write) -> Dict[str, Any]:
    """The ``path`` of the one copy of this document to hand to another program, the copy opened before or a new one;
    whether the person has ``edited`` it, and what they saved ``beside`` it last under another name ("": nothing)."""
    name = _leaf(filename)
    root = pathlib.Path(data_root) / OPENED_DIR
    with _whole(root, name, write) as staged:
        digest = _digest(staged)
        said = pathlib.PurePath(name)  # a leading dot would hide the folder
        copy = root / f"{(said.stem[:_STEM_CHARS] + said.suffix[:_SUFFIX_CHARS]).lstrip('.')}-{digest}" / name
        copy.parent.mkdir(mode=0o700, exist_ok=True)
        try:
            publish_new(staged, copy)
            edited = False
        except FileExistsError:
            edited = _unchanged(copy, digest) is False
    os.utime(copy.parent)  # last opened: its term starts again
    beside = [path for path in copy.parent.iterdir() if path != copy and not path.name.startswith((".", "~$"))
              and path.name not in _FOLDER_LITTER]  # an editor's locks and its swap file are nobody's work
    latest = max(beside, key=lambda path: path.lstat().st_mtime, default=None)
    return {"path": str(copy), "edited": edited, "beside": latest.name if latest else ""}


def prune_unchanged_copies(data_root: Any, retention_days: Optional[int] = None, *, now: Optional[float] = None) -> Dict[str, Any]:
    """Remove the copies nobody changed, a retention term after they were last opened; everything else stays.

    Every file in a copy's folder must still be the document delivered: an edit, a file saved beside it or an editor's lock
    keeps them all; they are read again a term later at the earliest, by a pass owed for something else. The emptied folder
    waits one term more: a program that still holds the document saves it by its path. With nothing left the whole place goes."""
    days = get_gc_retention_days() if retention_days is None else retention_days
    cutoff, report, root = age_cutoff(days, now), {"removed": 0, "kept": 0}, pathlib.Path(data_root) / OPENED_DIR
    for folder in sorted(root.iterdir()) if root.is_dir() else ():
        named = _COPY_FOLDER.fullmatch(folder.name)
        if not named or folder.is_symlink() or not folder.is_dir():
            continue  # not one of ours
        with contextlib.suppress(OSError):  # another program holds it (Windows) or it is gone: a later pass looks again
            entries = list(folder.iterdir())
            documents = [path for path in entries if path.name not in _FOLDER_LITTER]
            if folder.stat().st_mtime < cutoff:
                if not all(_unchanged(path, named[1]) for path in documents):
                    os.utime(folder)
                    report["kept"] += 1
                    continue
                for path in documents or entries:
                    path.unlink()
                report["removed"] += len(documents)
                if not documents:
                    folder.rmdir()
                    continue
            report["kept"] += 1
            keep_until(report, folder.stat().st_mtime, days)
    with contextlib.suppress(OSError):
        left = list(root.iterdir())
        if all(path.name in _FOLDER_LITTER for path in left):
            for path in left:
                path.unlink()
            root.rmdir()
    return report


def _hand_over(path: pathlib.Path) -> None:
    """Open a path in the system's own program for it. ``open`` and ``xdg-open`` answer at once when there is none; one
    still running has found a program."""
    try:
        started = open_path_external(path)
        if started is None or not started.wait(timeout=3):
            return
    except subprocess.TimeoutExpired:
        return
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1155:  # Windows' own answer for a kind of file no program opens
            raise
    raise OSError("The folder could not be opened." if path.is_dir() else f"no program on this computer opens {path.name}")


def _said(exc: Exception) -> str:
    """The server's own sentence for a refusal, else the error's."""
    with contextlib.suppress(Exception):  # only an HTTPError has an answer to read
        return str(json.loads(exc.read())["error"])  # type: ignore[attr-defined]
    return str(exc)


def local_file_url(port: int, raw_url: Any) -> str:
    """The full address of one file of the server on this machine's ``port``; any other address is refused."""
    full_url = urllib.parse.urljoin(f"http://127.0.0.1:{port}", str(raw_url or ""))
    parsed = urllib.parse.urlparse(full_url)
    if parsed.scheme != "http":
        raise ValueError("file URL must be http://")
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise ValueError("desktop file access is limited to the local Ouroboros server")
    if parsed.port != port:
        raise ValueError("file URL port must match the local Ouroboros server")
    if parsed.path != "/api/files/download" and not parsed.path.startswith(("/api/extensions/", "/api/tasks/")):
        raise ValueError("file URL path must be /api/files/download, /api/extensions/<skill>/... or /api/tasks/...")
    return full_url


class FileBridge:
    """The page's file methods (``window.pywebview.api``); each answers ``{ok: true, …}`` or ``{ok: false, error}``.
    A page that finds ``show_file`` knows this shell keeps the copies it opens: one without it cleared them at start."""

    _data_root: Any = None
    _open_url = staticmethod(open_url)

    @staticmethod
    def _server_port() -> int:  # the serving generation's, supplied by launcher.MainApi
        raise NotImplementedError

    def _fetch(self, raw_url: Any) -> Write:
        full_url = local_file_url(self._server_port(), raw_url)

        def write(handle: BinaryIO) -> None:
            with self._open_url(full_url, timeout=60) as resp:
                shutil.copyfileobj(resp, handle)
                if resp.length:  # a stream cut short reads as an ordinary end
                    raise OSError("the transfer stopped before the end, and nothing was saved")
        return write

    def _answer(self, act: Callable[[], Dict[str, Any]]) -> dict:
        try:
            return {"ok": True, **act()}
        except Exception as exc:
            log.warning("Desktop file request failed: %s", exc, exc_info=True)
            return {"ok": False, "error": _said(exc)}

    def download_file_to_downloads(self, url: str, filename: str, open_external: bool = False) -> dict:
        def act() -> Dict[str, Any]:
            target = save_new(pathlib.Path.home() / "Downloads", filename, self._fetch(url))
            if open_external:
                _hand_over(target)
            return {"path": str(target)}
        return self._answer(act)

    def save_bytes_to_downloads(self, filename: str, b64: str) -> dict:
        def act() -> Dict[str, Any]:
            data = base64.b64decode(str(b64 or ""), validate=True)
            return {"path": str(save_new(pathlib.Path.home() / "Downloads", filename, lambda handle: handle.write(data)))}
        return self._answer(act)

    def open_file_with_default_app(self, url: str, filename: str) -> dict:
        """Open the document's copy in the system's own program, never in the app's window (its full screen locked up);
        the answer is ``open_copy``'s."""
        def act() -> Dict[str, Any]:
            copy = open_copy(self._data_root, filename, self._fetch(url))
            _hand_over(pathlib.Path(copy["path"]))
            return copy
        return self._answer(act)

    def open_listed_file(self, path: str) -> dict:
        """Open a file of the Files page itself, no copy, in the system's own program: the folder the page lists is on
        this machine, and the server says where the entry stands there, or refuses it as it refuses to read it."""
        def act() -> Dict[str, Any]:
            asked = f"http://127.0.0.1:{self._server_port()}/api/files/read?{urllib.parse.urlencode({'path': path})}"
            with self._open_url(asked, timeout=60) as resp:
                entry = json.load(resp)
            _hand_over(pathlib.Path(entry["root_path"], entry["path"]))
            return {}
        return self._answer(act)

    def show_file(self, path: str = "") -> dict:
        """Open the folder of an opened copy in the system's file manager; without ``path``, the folder of them all."""
        def act() -> Dict[str, Any]:
            root = (pathlib.Path(self._data_root) / OPENED_DIR).resolve()
            folder = pathlib.Path(path).parent.resolve() if path else root
            if folder != root and folder.parent != root:
                raise ValueError("Only the folder of an opened document can be shown.")
            if not folder.is_dir():
                raise FileNotFoundError("The folder is no longer there.")
            _hand_over(folder)
            return {}
        return self._answer(act)
