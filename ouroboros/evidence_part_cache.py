"""Order packed reads and reuse verified evidence parts in a bounded, physical-root-keyed scope."""
from __future__ import annotations

import collections
import contextlib
import contextvars
import gzip
import hashlib
import heapq
import os
import pathlib
import stat
import sys
import zlib
from itertools import chain
from typing import Any, Iterator, Optional

PART_CACHE_BYTES = 64 << 20  # memory one walk lends to reassembling views that share most parts
HINT_BATCH_VIEWS = 128  # each view can ask for a body name and its skeleton name


class PackedReadOrder:
    """A forward-only pack pass interleaved with the walk's discovery and loose batches."""

    def __init__(self):
        self.queue = collections.deque()
        # An xz stream only reads forward, so packed members decode in ascending (pack, offset): N members cost one
        # pass, not one rewind each. ``sweep`` is the current pass; what is discovered behind it waits for the next.
        self.sweep: list[tuple] = []
        self.next_sweep: list[tuple] = []
        self.swept_to: tuple = ()
        self.after_packed = collections.deque()  # loose blobs in queue order: a view's skeleton follows its packed parts
        self.late_checkpoints: list[tuple] = []
        self.reading_loose = self.hinted = False

    def enqueue(self, node, *, first=False):
        (self.queue.appendleft if first else self.queue.append)(node)

    @property
    def pending(self):
        return bool(self.queue or self.sweep or self.next_sweep or self.after_packed or self.late_checkpoints)

    def largest_demand(self, directory, check_open):
        """Select one real demand for pricing its stream-relative scan budget."""
        minimum, position, demand = PART_CACHE_BYTES, (), None
        for candidate, hint, _, node in chain(self.sweep, self.next_sweep):
            check_open()
            if not hint and candidate[1] > minimum and pathlib.Path(candidate[0]).parent == directory:
                position, demand, minimum = candidate, node, candidate[1]
        return position, demand

    def _order(self, position, work):
        # A demanded member and all its carriers precede a hint at the same offset.
        entry = (position, callable(work), id(work), work)
        if position >= self.swept_to:
            heapq.heappush(self.sweep, entry)
        else:
            self.next_sweep.append(entry)

    def take(self, position_of, hints):
        """Manifests and loose sources first, then packed members and hints by offset, then loose blobs.

        A loose blob can discover an earlier packed checkpoint. Finish the loose batch before reading those
        checkpoints together, but don't defer a discovered manifest or its declared parts with them.
        """
        while self.queue:
            node = self.queue.popleft()
            position = () if node["kind"] == "manifest" else position_of(node)
            if position:
                if self.reading_loose and node["kind"] == "source":
                    self.late_checkpoints.append((position, node))
                else:
                    self._order(position, node)
            elif node["kind"] == "blob":
                self.after_packed.append(node)
            else:
                return node, ()
        if self.after_packed and not self.hinted:
            self.hinted = True
            views = ((node["task_id"], node["ref"]) for node in self.after_packed)
            for position, warm in hints(views):
                self._order(position, warm)
        if not self.after_packed:
            self.reading_loose = self.hinted = False
            for position, node in self.late_checkpoints:
                self._order(position, node)
            self.late_checkpoints.clear()
        if not self.sweep and self.next_sweep:
            self.sweep, self.next_sweep, self.swept_to = self.next_sweep, [], ()
            heapq.heapify(self.sweep)
        if self.sweep:
            self.swept_to, _, _, node = heapq.heappop(self.sweep)
            return node, self.swept_to
        if self.after_packed:
            self.reading_loose = True
            return self.after_packed.popleft(), ()
        return None, ()


class PackedPartReplay:
    """A walk's witnesses of parent XZ reads, not another payload cache or placement resolver."""

    def __init__(self, parent: pathlib.Path, child: pathlib.Path) -> None:
        from ouroboros.confined_files import confined_directory, physical_path, root_spellings
        from ouroboros.task_custody import child_layout_owner

        self.parent, self.anchor = parent, parent
        self.task, self.child_parts, self.child_id = "", (), None
        self.proofs, self.bytes = {}, 0
        try:
            spellings = root_spellings(parent)
            self.anchor = spellings[0]
            child = physical_path(spellings, child.absolute())
            self.child = child
            self.child_parts = child.relative_to(self.anchor).parts
            owner = child_layout_owner(self.child_parts)
            self.blobs = child / "observability" / "blobs"
            if owner and self.blobs.is_dir():
                with (confined_directory(self.anchor, self.child_parts) as directory,
                      directory.child("observability") as obs, obs.child("blobs")):
                    self.child_id = directory.revision()[:2]
                self.task = owner
        except (OSError, ValueError, RuntimeError):
            pass  # no eligible loose producer; the usual readers keep their reach

    def has_loose_part(self, digest):
        """Cheap eligibility only; the borrowed bytes are opened confined and verified below."""
        with contextlib.suppress(OSError):
            return stat.S_ISREG((self.blobs / f"{digest}.json.gz").lstat().st_mode)
        return False

    def matches(self, root, task):
        return bool(self.task and task == self.task and root in (self.parent, self.anchor))

    def key(self, root, task, pack, member):
        if (not self.matches(root, task) or pack.parent != root / "observability" / "packs"
                or not pack.name.endswith(".xz")):
            return None
        return (pack.name, member["task_id"], member["generation"]), member["sha256"], (member["offset"], member["size"])

    def stamp_for(self, key):
        pack, digest, span = key
        proof = self.proofs.get(pack)
        return proof[0] if proof is not None and proof[1].get(digest) == span else None

    def remember(self, key, stamp, limit):
        pack, digest, span = key
        proof = self.proofs.get(pack)
        if proof is not None and (proof[0] != stamp or digest in proof[1]):
            return self.stamp_for(key) == stamp  # no second proof for a changed generation during this walk
        # One signature per generation, one span per digest in it. Charge the dict slots and retained objects
        # to the same budget as raw parts (conservatively even when an integer/string is shared).
        cost = 2 * sys.getsizeof(span) + sum(map(sys.getsizeof, (digest, *span)))
        if proof is None:
            cost += 2 * sys.getsizeof(pack) + sys.getsizeof(stamp) + sys.getsizeof({}) + sum(map(sys.getsizeof, (*pack, *stamp)))
        if self.bytes + cost > limit:
            return False
        if proof is None:
            proof = self.proofs[pack] = (stamp, {})
        self.bytes += cost
        proof[1][digest] = span
        return True

    def open_pack(self, name):
        from ouroboros.confined_files import open_confined_file

        return open_confined_file(self.anchor, ("observability", "packs", name))

    def pack_stamp(self, name):
        from ouroboros.utils import file_identity

        handle, info = self.open_pack(name)
        with handle:
            return file_identity(info)

    def reloaded(self, key, cached):
        from ouroboros.confined_files import confined_directory

        if (stamp := self.stamp_for(key)) is None:
            return None
        (name, _owner, _generation), digest, (_offset, size) = key
        try:
            if self.pack_stamp(name) != stamp:
                return None
            if cached is not None:
                return cached if len(cached) == size else None
            with confined_directory(self.anchor, self.child_parts) as child:
                if child.revision()[:2] != self.child_id:
                    return None
                with child.child("observability") as obs, obs.child("blobs") as blobs:
                    handle, _ = blobs.open(f"{digest}.json.gz")
                    with handle, gzip.GzipFile(fileobj=handle, mode="rb") as stream:
                        raw = stream.read(size + 1)
            if len(raw) == size and hashlib.sha256(raw).hexdigest() == digest and self.pack_stamp(name) == stamp:
                return raw
        except (OSError, EOFError, zlib.error):
            pass  # a rejected or damaged duplicate cannot change the parent lookup's outcome
        return None


class LooseViewHintBatch:
    """Read a bounded prefix of loose skeletons; probe each relevant container at most once in this batch."""

    def __init__(self, replay, candidates):
        self.replay, self.candidates = replay, candidates
        self.rows = {}

    def _container_hints(self, root):
        from ouroboros import observability as obs
        from ouroboros import task_source_store as tss

        task = obs._call_task(self.replay.task)
        if not task or not self.candidates:
            return set()
        container = tss.call_container_path(root, task)
        try:
            container.lstat()
        except (FileNotFoundError, NotADirectoryError):
            return set()
        names = {obs.call_body_name(digest, "json", shared=shared)
                 for digest in self.candidates for shared in (False, True)}
        return tss.active_source_path_hints(root, task, names, container_path=container)

    def skeleton(self, digest, bound):
        from ouroboros.confined_files import open_confined_file
        from ouroboros.observability import call_body_name

        replay = self.replay
        body, shared = (call_body_name(digest, "json", shared=flag) for flag in (False, True))
        for root, prefix in ((replay.parent, ()), (replay.child, replay.child_parts)):
            blobs = root / "observability" / "blobs"
            for name in (body, shared):
                try:
                    info = (blobs / f"{name}.gz").lstat()
                except (FileNotFoundError, NotADirectoryError):
                    continue
                if not stat.S_ISREG(info.st_mode):
                    return None
                if name == body:
                    return b""  # whole loose bytes answer first; no container probe or inflate
                handle, _ = open_confined_file(replay.anchor, (*prefix, "observability", "blobs", f"{name}.gz"))
                with handle, gzip.GzipFile(fileobj=handle, mode="rb") as stream:
                    return stream.read(bound)
            if root not in self.rows:
                self.rows[root] = self._container_hints(root)
            held = self.rows[root]
            if held is None:
                return None
            if body in held:
                return b""
            if shared in held:
                return None  # only demand opens a container skeleton; later views may depend on its order
        return b""


class PartCache:
    """One bounded LRU of (bytes, taskless proof) entries; ``packed_only`` skips parts with a loose whole copy.

    Only a verified taskless read or a direct shared placement earns taskless reuse. Warming and refilling
    a pack member do not establish this on their own.
    """

    def __init__(self, limit: int, packed_only: bool = False, replay: Optional[PackedPartReplay] = None) -> None:
        self.limit, self.size, self.parts, self.packed_only = limit, 0, collections.OrderedDict(), packed_only
        self.replay = replay

    def get(self, key: tuple, *, taskless: bool = False) -> Optional[bytes]:
        entry = self.parts.get(key)
        if entry is None or (taskless and not entry[1]):
            return None
        self.parts.move_to_end(key)
        return entry[0]

    def put(self, key: tuple, raw: bytes, *, taskless: bool = False) -> None:
        if len(raw) > self.raw_budget:
            return
        old, was_taskless = self.parts.pop(key, (b"", False))
        self.size += len(raw) - len(old)
        self.parts[key] = (raw, taskless or was_taskless)
        self.trim()

    def move(self, source: tuple, target: tuple) -> None:
        """Move verified warm bytes without giving them stronger provenance than the target already had."""
        raw, _ = self.parts.pop(source)
        old, taskless = self.parts.pop(target, (b"", False))
        self.size -= len(old)
        self.parts[target] = (raw, taskless)

    @property
    def raw_budget(self) -> int:
        return self.limit - (0 if self.replay is None else self.replay.bytes)

    def trim(self) -> None:
        budget = self.raw_budget
        while self.parts and self.size > budget:
            _key, (old, _taskless) = self.parts.popitem(last=False)
            self.size -= len(old)

    def offer(self, root: Any, sha256: str, raw: bytes, *, place: Optional[str] = None, taskless: bool) -> None:
        if not (self.packed_only and (pathlib.Path(root) / "observability" / "blobs" / f"{sha256}.json.gz").is_file()):
            self.put((place if place is not None else os.path.realpath(root), sha256), raw, taskless=taskless)


# Nested scopes join the outer walk; no bytes or admission decisions outlive it.
active_part_cache: contextvars.ContextVar[Optional[PartCache]] = contextvars.ContextVar(
    "evidence_part_cache", default=None)


@contextlib.contextmanager
def part_cache_scope(*, packed_only: bool = False, replay: Optional[PackedPartReplay] = None) -> Iterator[None]:
    """Bound reassembly bytes for one drain; a promotion's packed witnesses can serve its next drain too."""
    if active_part_cache.get() is not None:
        yield
        return
    token = active_part_cache.set(PartCache(PART_CACHE_BYTES, packed_only, replay))
    try:
        yield
    finally:
        active_part_cache.reset(token)
