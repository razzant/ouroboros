"""A call card wherever its task keeps it: its own file, or the dense container of a finished task.

A call's card (its manifest) is written as ``observability/calls/<task>/<call>.json``. When its task has rested, the
maintenance job ``call_records`` moves the task's evidence cards into its call container (``task_source_dense``) and
removes the files. The address stays good: whoever opens, lists or searches cards by it asks here. A file at the address
is newer than the container's copy and wins. What cannot be read now is ``EvidenceUnavailable`` or ``EvidenceCorrupt``,
never an absence. Whoever finds no file asks the container and then for the file once more, for the way back may just have
put it there: each time as the first, by the same check of where its address leads.
"""
from __future__ import annotations

import contextlib
import fnmatch
import os
import pathlib
import sqlite3
import sys
from functools import partial
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros import task_source_dense as dense


def _too_large(size: int) -> ValueError:
    from ouroboros.task_source_store import SourceSizeExceeded

    refusal = SourceSizeExceeded("observability call manifest exceeds byte limit")
    refusal.size = size
    return refusal


def file_bytes(path: pathlib.Path, max_bytes: Optional[int] = None) -> bytes:
    """The bytes of the card file at PATH, wherever else the card may lie; ``SourceSizeExceeded``, with the card's
    ``size``, past MAX_BYTES."""
    if max_bytes is None:
        return path.read_bytes()
    with path.open("rb") as handle:
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise _too_large(path.stat().st_size)
    return raw


def first_of(places: Iterable[Callable[[], bytes]], refused: Callable[[], bool]) -> bytes:
    """What the first of PLACES that has the bytes gives; one that has none raises ``FileNotFoundError``, and only such a
    one, named twice, is asked again. Once a place was REFUSED nobody else is asked. Else the failure told is the first
    that is no absence after the first place's own, or that one."""
    failures: List[Tuple[Callable[[], bytes], Exception]] = []
    for place in places:
        if any(asked is place and not isinstance(exc, FileNotFoundError) for asked, exc in failures):
            continue
        try:
            return place()
        except (OSError, ValueError, sqlite3.Error) as exc:
            if refused():
                raise
            failures.append((place, exc))
    raise next((exc for _, exc in failures[1:] if not isinstance(exc, FileNotFoundError)), failures[0][1])


class CallFolder:
    """The cards of one folder ``<root>/observability/calls/<task>``. Its container is opened when a file is missing, once
    for every card asked here; ADMIT judges it before that (the caller judges a card's own address)."""

    def __init__(self, folder: Any, *, admit: Optional[Callable[[pathlib.Path], None]] = None) -> None:
        self.folder, self._admit = pathlib.Path(folder), admit
        self._opened, self._conn = contextlib.ExitStack(), None

    def __enter__(self) -> "CallFolder":
        return self

    def __exit__(self, *exc: Any) -> None:
        self._opened.__exit__(*exc)

    @contextlib.contextmanager
    def _container(self) -> Iterator[Optional[sqlite3.Connection]]:
        """The container the cards of this folder moved into, at one moment; ``None`` while none has moved. Only ADMIT's own
        refusal leaves here as a ``PermissionError``."""
        from ouroboros.store import _read_header
        from ouroboros.task_source_store import _ro_conn
        from ouroboros.task_source_views import _translate_container_error

        place, label = self.folder.parent.parent / "call_containers" / f"{self.folder.name}.sqlite", f"cards of {self.folder.name}"
        if self._conn is None and self.folder.parts[-3:-1] == ("observability", "calls"):
            try:
                ask = dense.may_hold_cards(_read_header(place))
            except FileNotFoundError:  # a link that leads nowhere, to it or to its folder, says nothing of what it held
                ask = any(path.is_symlink() and not path.exists() for path in (place, place.parent))
            except OSError as exc:
                raise _translate_container_error(exc, label) from exc
            if ask and self._admit is not None:
                self._admit(place)
        else:
            ask = False
        try:
            if ask:
                self._conn = self._opened.enter_context(_ro_conn(place.parents[2], self.folder.name, place))[0]
                if self._conn is None:  # its header was read just now: this is a refusal to look, no absence
                    raise OSError(f"{place.name} did not open")
            if self._conn is not None:
                self._conn.execute("BEGIN")
            yield self._conn
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise _translate_container_error(exc, label) from exc
        finally:
            if self._conn is not None and self._conn.in_transaction:
                self._conn.execute("ROLLBACK")

    def names(self, pattern: str = "*.json") -> Dict[str, int]:
        """``{file name: mtime_ns}`` of the cards whose names match PATTERN, in either place. The container is asked before
        and after the folder: a card that moves one way or the other meanwhile is in one of the answers. A name that stands
        there without the facts of a file is as new as can be: whoever reads it learns why. What stands at the folder's
        place and is none raises."""
        moved, files, bare = self.moved_names(), {}, {}
        try:
            listing = os.scandir(self.folder)
        except FileNotFoundError:
            listing = contextlib.nullcontext(())
        with listing as entries:
            for entry in entries:
                if fnmatch.fnmatchcase(entry.name, pattern):
                    try:
                        files[entry.name] = entry.stat().st_mtime_ns
                    except OSError:  # it moved just now, or is a link that leads nowhere
                        bare[entry.name] = sys.maxsize
        moved.update(self.moved_names())
        return {**bare, **{name: at for name, (at, _) in moved.items() if fnmatch.fnmatchcase(name, pattern)}, **files}

    def moved_names(self) -> Dict[str, Tuple[int, int]]:
        """``{file name: (mtime_ns, size)}`` of the cards that moved."""
        with self._container() as conn:
            return dense.cards(conn) if conn is not None else {}

    def size(self, name: str) -> Optional[int]:
        """The card's length in bytes, ``None`` when neither place holds it; no byte of it is read."""
        for _ in range(2):  # again after the container: the way back may just have put the file there
            with contextlib.suppress(FileNotFoundError, NotADirectoryError):
                return (self.folder / name).stat().st_size
            with self._container() as conn:
                if fact := dense.card_fact(conn, name) if conn is not None else None:
                    return fact[1]
        return None

    def moved(self, name: str, *, max_bytes: Optional[int] = None) -> Optional[bytes]:
        """The exact bytes of a card that moved, ``None`` when the container holds none of that name, ``SourceSizeExceeded``
        past MAX_BYTES."""
        with self._container() as conn:
            fact = dense.card_fact(conn, name) if conn is not None else None
            raw = dense.card(conn, name) if fact and (max_bytes is None or fact[1] <= max_bytes) else None
        if fact and raw is None:
            raise _too_large(fact[1])
        return raw

    def read(self, name: str, *, max_bytes: Optional[int] = None, look: Optional[Callable[[], bytes]] = None) -> bytes:
        """The card's exact bytes; ``FileNotFoundError`` when neither place holds it, ``SourceSizeExceeded`` past MAX_BYTES.
        LOOK is the caller's own way to open the file."""
        look = look or partial(file_bytes, self.folder / name, max_bytes)
        try:
            return look()
        except FileNotFoundError:
            found = self.moved(name, max_bytes=max_bytes)
        return look() if found is None else found


def folders_under(path: pathlib.Path, unread: set) -> Iterator[pathlib.Path]:
    """The call folders whose cards at or under PATH may have moved: the one PATH is or lies in, or every one with a
    container on the drive when PATH is its ``observability/calls``, a folder around that or the drive itself. UNREAD gains
    a folder of containers that refuses its listing."""
    for folder in (path, path.parent):
        if folder.parts[-3:-1] == ("observability", "calls"):
            yield folder
            return
    for drive in (path, path.parent, path.parent.parent):
        calls, containers = drive / "observability" / "calls", drive / "observability" / "call_containers"
        if calls.is_relative_to(path):
            try:
                names = sorted(os.listdir(containers))
            except FileNotFoundError:
                unread.update([containers] if containers.is_symlink() else [])  # it leads nowhere
                continue
            except OSError as exc:
                if not (isinstance(exc, NotADirectoryError) and drive.is_file()):  # but in one file nothing lies
                    unread.add(containers)
                continue
            yield from (calls / name[:-len(".sqlite")] for name in names if name.endswith(".sqlite"))


def newest(folder: Any, pattern: str) -> Iterator[Tuple[str, Optional[bytes]]]:
    """The cards of FOLDER whose names match PATTERN, newest first: ``(file name, bytes)``, ``None`` for the bytes of one
    that cannot be read now (and an empty name when the folder's cards cannot be listed now)."""
    with CallFolder(folder) as cards:
        try:
            written = cards.names(pattern)
        except (OSError, ValueError):
            yield "", None
            return
        for name in sorted(written, key=lambda name: written[name], reverse=True):
            try:
                raw = cards.read(name)
            except (OSError, ValueError):
                raw = None
            yield name, raw


def read(path: Any, *, admit: Optional[Callable[[pathlib.Path], None]] = None, **bounds: Any) -> bytes:
    """``CallFolder.read`` of the one card at PATH."""
    path = pathlib.Path(path)
    with CallFolder(path.parent, admit=admit) as cards:
        return cards.read(path.name, **bounds)


def size(path: Any) -> Optional[int]:
    """``CallFolder.size`` of the one card at PATH."""
    path = pathlib.Path(path)
    with CallFolder(path.parent) as cards:
        return cards.size(path.name)


def moved(path: Any, *, admit: Optional[Callable[[pathlib.Path], None]] = None, **bounds: Any) -> Optional[bytes]:
    """``CallFolder.moved`` of the one card at PATH."""
    path = pathlib.Path(path)
    with CallFolder(path.parent, admit=admit) as cards:
        return cards.moved(path.name, **bounds)
