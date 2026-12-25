"""Compare local project placement by directory identity and the volume's name rules."""
from __future__ import annotations

import os
import pathlib
import stat
import sys
import unicodedata
from string import ascii_lowercase, ascii_uppercase


def _allocation_directory_stat(path: pathlib.Path) -> os.stat_result | None:
    try:
        info = path.stat()
    except OSError:
        return None
    return info if stat.S_ISDIR(info.st_mode) else None


def _allocation_prefix(path: pathlib.Path) -> tuple[pathlib.Path, os.stat_result, tuple[str, ...]] | None:
    """Deepest observable directory and unobserved components of a local path."""
    for depth, folder in enumerate((path, *path.parents)):
        if (info := _allocation_directory_stat(folder)) is not None:
            return folder, info, path.parts[len(path.parts) - depth:]
    return None


_ASCII_SWAPCASE = str.maketrans(ascii_lowercase + ascii_uppercase, ascii_uppercase + ascii_lowercase)


def _allocation_volume_rules(prefix: pathlib.Path, info: os.stat_result) -> tuple[bool, bool]:
    """Case and canonical Unicode equivalence for a missing name; never create a witness."""
    darwin = sys.platform == "darwin"
    device = info.st_dev
    for entry in (prefix, *prefix.parents):
        parent = _allocation_directory_stat(entry.parent)
        if parent is None or parent.st_dev != device:
            break  # The entry's name would test the parent volume instead.
        alternate = entry.name.translate(_ASCII_SWAPCASE)
        if alternate == entry.name:
            continue
        try:
            original = entry.lstat()
        except OSError:
            continue
        try:
            other = entry.with_name(alternate).lstat()
        except (FileNotFoundError, NotADirectoryError):
            return False, darwin
        except OSError:
            continue
        # Compare directory entries themselves: an alias of the same link agrees, a second
        # link to the same directory does not establish case equivalence.
        if original.st_ino and other.st_ino:
            return os.path.samestat(original, other), darwin
    return darwin or os.name == "nt", darwin  # No usable witness on this volume; native default.


def allocation_side(suffix: tuple[str, ...], guard: tuple[str, ...]) -> str:
    """Compare component prefixes, preserving exact spelling."""
    if suffix[:len(guard)] == guard:
        return "inside"
    return "around" if guard[:len(suffix)] == suffix else ""


def _has_allocation_ancestor(path: pathlib.Path, target: pathlib.Path, info: os.stat_result) -> bool:
    return any(parent.parts == target.parts or (
        info.st_ino and (ancestor := _allocation_directory_stat(parent)) is not None
        and os.path.samestat(ancestor, info)
    ) for parent in path.parents)


def _fold_allocation_case(part: str) -> str:
    if sys.platform != "win32":
        return part.casefold()  # APFS and Linux casefold volumes can support expansions.
    # Windows volumes such as NTFS use an uppercase table, not linguistic case folding.
    # Approximate its one-to-one mapping for absent names; an observed directory wins over this fallback.
    return "".join(upper if len(upper) == 1 else char for char, upper in zip(part, map(str.upper, part)))


def local_allocation_overlap(folder: pathlib.Path, target: pathlib.Path) -> str:
    """Use existing directory identity and compare missing suffixes in that directory's namespace."""
    if literal := allocation_side(folder.parts, target.parts):
        return literal  # Stat gaps cannot undo containment already proved by spelling.
    folder_prefix, target_prefix = _allocation_prefix(folder), _allocation_prefix(target)
    if folder_prefix is None or target_prefix is None:
        return ""
    left, a, suffix = folder_prefix
    right, b, guard = target_prefix
    if left.parts == right.parts or (a.st_ino and os.path.samestat(a, b)):
        exact = allocation_side(suffix, guard)
        if exact:
            return exact
        fold_case, normalize = _allocation_volume_rules(left, a)

        def folded(part: str) -> str:
            part = _fold_allocation_case(part) if fold_case else part
            return unicodedata.normalize("NFD", part) if normalize else part

        return allocation_side(tuple(map(folded, suffix)), tuple(map(folded, guard)))
    if not guard and _has_allocation_ancestor(left, right, b):
        return "inside"
    if not suffix and _has_allocation_ancestor(right, left, a):
        return "around"
    return ""
