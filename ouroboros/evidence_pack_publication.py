"""The pack sweep's in-flight pairs: each pair's small binding to its two fsynced temps.

A writer seals its pair under its own receipt (``RECEIPTS/<final pack name>``) before the two renames, which alone
take the index lock, and clears it once the pair's index rows are written or a durable rebuild debt reads its map;
the sweep lock orders writers and recovery. One pair's receipt never refuses another pair. Neither a generation's
spelling nor equality of compressed streams identifies its owner: the receipt names its task, and the temp map is
promoted byte for byte, not copied into the receipt.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import stat
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from ouroboros import store
from ouroboros.utils import atomic_write_json, fsync_folder, replace_atomic

RECEIPTS = ".pack-publications"  # one receipt per in-flight pair, named by its final pack
HELD = ".pack-publication-held"  # a receipt whose files no longer prove its pair, kept with them
_SUFFIX = re.compile(r"\.tmp\.[0-9]+\.[0-9]+\.[0-9a-f]{8}")


class AmbiguousPublication(ValueError):
    """The sweep cannot prove that a file belongs to the interrupted writer."""


def _stat(path: Path):
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def receipt_path(directory: Path, pack: Path) -> Path:
    """Where the receipt of the pair publishing ``pack`` lies: named by that final pack, one per pair."""
    return directory / RECEIPTS / pack.name


def listed(directory: Path, prefix: str, suffix: str,
           missing: Tuple[type, ...] = (FileNotFoundError, NotADirectoryError)) -> List[Path]:
    """A folder's own entries named PREFIX...SUFFIX, sorted, by one listing: a folder MISSING has none (a caller
    that keeps the folder narrows this: a file where it belongs is a refusal), a listing it refuses raises
    (``OSError``), never "none" (``Path.glob`` would answer an empty list for it)."""
    try:
        with os.scandir(directory) as entries:
            return sorted(Path(entry.path) for entry in entries if not entry.name.startswith(".")
                          and entry.name.startswith(prefix) and entry.name.endswith(suffix))
    except missing:
        return []


def receipts(directory: Path) -> List[Path]:
    """Every receipt still waiting (a listing of in-flight pairs, usually none: never of the packs)."""
    return listed(directory / RECEIPTS, "", ".xz")


def pending(directory: Path) -> bool:
    return bool(receipts(directory))


def snapshot(directory: Path) -> dict:
    """Each waiting receipt by its file's identity (``None``: unreadable as a file): what a pass left unfinished, so
    the same receipts unchanged start no pass of their own before the next retry look."""
    out = {}
    for marker in receipts(directory):
        try:
            stamp = _stamp(marker)
        except (OSError, ValueError):
            stamp = None
        out[marker.name] = list(stamp) if stamp else None
    return out


def waits_for(directory: Path, task: str) -> bool:
    """Inspect only possible generation names; readable receipts disambiguate ``a`` from ``a.2``.
    If one such receipt cannot be read, neither possible owner publishes or unlinks on its authority."""
    for marker in receipts(directory):
        stem = marker.name[:-len(".xz")]
        if stem != task and not (stem.startswith(task + ".") and stem[len(task) + 1:].isdigit()):
            continue
        try:
            receipt = Receipt.read(marker)
        except (AmbiguousPublication, OSError):
            return True
        if receipt is not None and receipt.task == task:
            return True
    return False


def has_receipt(marker: Path) -> bool:
    """Only proven absence lets a failed writer discard the temp files it created."""
    return _stat(marker) is not None


def require_idle(directory: Path, pack: Path) -> None:
    if _stat(receipt_path(directory, pack)) is not None:
        raise store.StoreBusy("an evidence pack publication still needs its sweep", reason="contention")


def _stamp(path: Path) -> tuple | None:
    """A file's identity beside its receipt: device, inode, size, mtime. Equal inode, size and mtime on another
    device are not the same file: a pair renumbered by a remount is held with its files, never assumed."""
    info = _stat(path)
    if info is None:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise AmbiguousPublication(f"not a regular publication file: {path.name}")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


@dataclass(frozen=True)
class Receipt:
    task: str
    generation: int
    suffix: str
    stamps: tuple[tuple, ...]

    @property
    def pack_size(self) -> int:
        return self.stamps[0][2]

    @staticmethod
    def read(marker: Path) -> Receipt | None:
        if _stamp(marker) is None:
            return None
        try:
            task, generation, suffix, stamps = json.loads(marker.read_text(encoding="utf-8"))
            if (not isinstance(task, str) or type(generation) is not int or generation < 1
                    or not _SUFFIX.fullmatch(suffix) or len(stamps) != 2
                    or any(len(s) != 4 or any(type(v) is not int for v in s) or not s[1] for s in stamps)):
                raise ValueError("invalid publication receipt")
            return Receipt(task, generation, suffix, tuple(map(tuple, stamps)))
        except (TypeError, ValueError, KeyError, IndexError, UnicodeDecodeError) as exc:
            raise AmbiguousPublication("unreadable publication receipt") from exc

    def sources(self, *finals: Path) -> tuple[Path, ...]:
        """Each sealed inode is either still staged or already at its final name."""
        sources = []
        for final, expected in zip(finals, self.stamps, strict=True):
            temp = temp_path(final, self.suffix)
            staged, placed = _stamp(temp), _stamp(final)
            if staged == expected and placed is None:
                sources.append(temp)
            elif placed == expected and staged is None:
                sources.append(final)
            else:
                raise AmbiguousPublication(f"file identity no longer proves publication: {final.name}")
        return tuple(sources)


def temp_path(final: Path, suffix: str) -> Path:
    return final.with_name(f".{final.name}{suffix}")


def seal(directory: Path, task: str, generation: int, suffix: str, *finals: Path) -> Path:
    """Durably name the exact temp pair before either rename, under the pair's own receipt, which is returned."""
    pack = finals[0]
    require_idle(directory, pack)
    if occupied := next((path for path in finals if _stat(path) is not None), None):
        raise FileExistsError(f"evidence pack generation already occupied: {occupied.name}")
    stamps = [_stamp(temp_path(path, suffix)) for path in finals]
    if None in stamps:
        raise FileNotFoundError("the evidence pack temp pair is incomplete")
    folder = directory / RECEIPTS
    if _stat(folder) is None:
        folder.mkdir(exist_ok=True)
    fsync_folder(directory)  # both staged names, even when another receipt already created the folder
    marker = receipt_path(directory, pack)
    atomic_write_json(marker, [task, generation, suffix, stamps], fsync=True)
    fsync_folder(folder)
    return marker


def _drop_folder(directory: Path) -> None:
    with contextlib.suppress(OSError):  # another pair still waits there, or a killed write left its scratch
        (directory / RECEIPTS).rmdir()
        store.fsync_directory(directory)


def clear(directory: Path, marker: Path) -> None:
    marker.unlink()
    store.fsync_directory(marker.parent)
    _drop_folder(directory)


def hold(directory: Path, marker: Path) -> str:
    """Retain an ambiguous receipt and all its files; it is no longer a retry trigger."""
    held = directory / f"{HELD}.{uuid.uuid4().hex}"
    replace_atomic(marker, held)
    store.fsync_directory(directory)
    store.fsync_directory(marker.parent)
    _drop_folder(directory)
    return held.name


def discard_temps(*paths: Path) -> None:
    for path in paths:
        with contextlib.suppress(FileNotFoundError):
            path.unlink()
