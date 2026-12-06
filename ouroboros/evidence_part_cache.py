"""Reuse verified evidence parts inside one bounded, physical-root-keyed read or write scope."""
from __future__ import annotations

import collections
import contextlib
import contextvars
import os
import pathlib
from typing import Any, Iterator, Optional

PART_CACHE_BYTES = 64 << 20  # memory one pack write lends to reassembling views that share most parts


class PartCache:
    """The parts one scope already read, newest kept, bounded by ``PART_CACHE_BYTES``; ``packed_only`` keeps only
    parts whose root holds no loose copy, the ones a read decodes from a pack."""

    def __init__(self, limit: int, packed_only: bool = False) -> None:
        self.limit, self.size, self.parts, self.packed_only = limit, 0, collections.OrderedDict(), packed_only

    def get(self, key: tuple) -> Optional[bytes]:
        raw = self.parts.get(key)
        if raw is not None:
            self.parts.move_to_end(key)
        return raw

    def put(self, key: tuple, raw: bytes) -> None:
        if len(raw) > self.limit:
            return
        self.size += len(raw) - len(self.parts.pop(key, b""))  # a part offered again replaces its copy, newest
        self.parts[key] = raw
        while self.size > self.limit:
            _, old = self.parts.popitem(last=False)
            self.size -= len(old)

    def offer(self, root: Any, sha256: str, raw: bytes) -> None:
        if not (self.packed_only and (pathlib.Path(root) / "observability" / "blobs" / f"{sha256}.json.gz").is_file()):
            self.put((os.path.realpath(root), sha256), raw)


# Nested scopes join the outer walk; no bytes or admission decisions outlive it.
active_part_cache: contextvars.ContextVar[Optional[PartCache]] = contextvars.ContextVar(
    "evidence_part_cache", default=None)


@contextlib.contextmanager
def part_cache_scope(*, packed_only: bool = False) -> Iterator[None]:
    """One read per unique part of a root while reassembling views (``write_pack``, one walk); nesting joins."""
    if active_part_cache.get() is not None:
        yield
        return
    token = active_part_cache.set(PartCache(PART_CACHE_BYTES, packed_only))
    try:
        yield
    finally:
        active_part_cache.reset(token)


def remember_part(root: Any, sha256: str, raw: bytes) -> None:
    """Offer bytes verified at ``root`` to the current scope: a view reassembled there later need not decode them.
    Keyed by root, so one root's bytes never answer a check of another's."""
    cache = active_part_cache.get()
    if cache is not None:
        cache.offer(root, sha256, raw)
