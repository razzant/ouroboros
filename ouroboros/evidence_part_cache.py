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
import sqlite3
import stat
import sys
import zlib
from functools import cached_property
from itertools import chain, islice, takewhile
from typing import Iterator, Optional

PART_CACHE_BYTES = 64 << 20  # memory one walk lends to reassembling views that share most parts
HINT_BATCH_VIEWS = 128  # each view can ask for a body name and its skeleton name
HINT_KEY_BYTES = 2048  # bound the number of retained hint identities independently of payload size


class PackedReadOrder:
    """A forward-only pack pass interleaved with the walk's discovery and loose batches."""

    def __init__(self):
        self.queue = collections.deque()
        self.manifest_parts: list[dict] = []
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

    @staticmethod
    def same_verified_member(read, data, node, blob_fields):
        """An adjacent carrier may reuse a demanded member only when its own scope and byte claims match."""
        if node["task_id"] != read["task_id"]:
            return False  # a packed ordering hint can lead to a task's private call container instead
        found, wanted = read["ref"], node["ref"]
        if node["kind"] == "source":
            return all(str(wanted.get(key)) == str(found.get(key)) for key in ("root", "path", "sha256", "size"))
        if (wanted.get("task_id") or "") != (found.get("task_id") or ""):
            return False  # a legacy carrier can need its independently reachable placement
        try:
            sha256, kind, size = blob_fields(wanted)
        except ValueError:
            return False
        # An empty member starts at the next member's offset. An ordering hint proves neither identity nor size.
        return (sha256, kind) == blob_fields(found)[:2] and size in (-1, len(data[0]))

    @property
    def pending(self):
        return bool(self.queue or self.manifest_parts or self.sweep or self.next_sweep or self.after_packed
                    or self.late_checkpoints)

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

    def _batch_manifest_parts(self, packed):
        """Defer only the order probes between manifests, not the parts' place in the worklist."""
        room = HINT_BATCH_VIEWS - len(self.manifest_parts) if packed else 0
        for count, node in enumerate(islice(self.queue, room)):
            if node["kind"] == "manifest":
                self.manifest_parts.extend(self.queue.popleft() for _ in range(count))
                return
            if node["kind"] != "blob" or node.get("carrier") != "shared_part":
                break
        self.queue.extendleft(reversed(self.manifest_parts))
        self.manifest_parts.clear()

    def take(self, position_of, hints):
        """Manifests and loose sources first, then packed members and hints by offset, then loose blobs.

        A loose blob can discover an earlier packed checkpoint. Finish the loose batch before reading those
        checkpoints together, but don't defer a discovered manifest or its declared parts with them.
        """
        if position_of is not None or self.manifest_parts:
            self._batch_manifest_parts(position_of is not None)
        remaining = 0
        while self.queue:
            node = self.queue.popleft()
            if position_of is None or node["kind"] == "manifest":
                position = ()
            elif node["kind"] == "blob":
                if not remaining:
                    task = node["task_id"]
                    tail = takewhile(lambda item: item["kind"] == "blob" and item["task_id"] == task,
                                     islice(self.queue, HINT_BATCH_VIEWS - 1))
                    refs = tuple(item["ref"] for item in chain((node,), tail))
                    probe = CallBodyHintBatch(task, ((ref.get("sha256"), ref.get("kind")) for ref in refs))
                    remaining = len(refs)
                position = position_of(node, _container_hints=probe.held)
                remaining -= 1
            else:
                position = position_of(node)
            if position:
                if self.reading_loose and node["kind"] == "source":
                    self.late_checkpoints.append((position, node))
                else:
                    self._order(position, node)
            elif node["kind"] == "blob":
                self.after_packed.append(node)
            else:
                return node, ()
        if position_of is not None and self.after_packed and not self.hinted:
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


class LegacyWholeRead:
    """One verified own-pack member for an independently selected shared-index read of that member."""

    def __init__(self, read):
        self.read = read
        self.proof = None

    @staticmethod
    def _member(pack, row):
        return pack, tuple(row[key] for key in ("task_id", "generation", "offset", "size", "kind", "sha256"))

    def capture(self, pack, row, indexed, *, witnessed=None):
        if indexed:
            return self.read(pack, row, **({"witnessed": witnessed} if witnessed is not None else {}))
        stamp = []  # stamp the decoder's actual descriptor as it verifies the bytes
        raw = self.read(pack, row, witnessed=stamp.append)
        if stamp:
            self.proof = self._member(pack, row), stamp[0], raw
            if witnessed is not None:
                witnessed(stamp[0])
        return raw

    def reselect(self, pack, row, indexed, *, witnessed=None):
        from ouroboros.utils import file_identity

        if indexed and self.proof is not None:
            member, stamp, raw = self.proof
            if member == self._member(pack, row):
                with contextlib.suppress(OSError):
                    if file_identity(pack.stat()) == stamp:
                        if witnessed is not None:
                            witnessed(stamp)
                        return raw
        return self.read(pack, row, **({"witnessed": witnessed} if witnessed is not None else {}))


def may_have_packs(directory):
    """An unreadable directory is not an absence proof; only skip ordering on a known miss."""
    try:
        return stat.S_ISDIR(directory.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True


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
            if owner:
                with confined_directory(self.anchor, self.child_parts) as directory:
                    self.child_id = directory.revision()[:2]
                self.task = owner
        except (OSError, ValueError, RuntimeError):
            pass  # no bound producer; the usual readers keep their reach

    @cached_property
    def _loose_directory(self) -> bool:
        """Only packed replay needs child gzip eligibility; a container hit never looks in that directory."""
        from ouroboros.confined_files import confined_directory

        try:
            with (confined_directory(self.anchor, self.child_parts) as child,
                  child.child("observability") as obs, obs.child("blobs")):
                return child.revision()[:2] == self.child_id
        except (OSError, ValueError, RuntimeError):
            return False

    def has_loose_part(self, digest):
        """Cheap eligibility only; the borrowed bytes are opened confined and verified below."""
        if self._loose_directory:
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


def call_body_hint_names(digest, kind):
    from ouroboros.observability import call_body_name

    return tuple(call_body_name(digest, kind, shared=flag) for flag in ((False, True) if kind == "json" else (False,)))


def call_body_hints(root, task_id, names):
    """Passive, exact container names for one hint batch. None leaves an unanswered lookup to demand."""
    from ouroboros import observability as obs, store, task_source_store as tss
    from ouroboros.task_custody import PublicationClosed

    if not names or not (task := obs._call_task(task_id)):
        return set()
    container = tss.call_container_path(root, task)
    try:
        container.lstat()
        return tss.active_source_path_hints(root, task, names, container_path=container)
    except (FileNotFoundError, NotADirectoryError):
        return set()
    except PublicationClosed:
        raise
    except (OSError, ValueError, sqlite3.Error, store.StoreBusy):
        return None  # neither a busy source nor an unreadable one is evidence of absence


class CallBodyHintBatch:
    """One passive snapshot per accessed root; its answers only order work within this batch."""

    def __init__(self, task, blobs):
        self.task = task
        self.names = {name for digest, kind in blobs for name in call_body_hint_names(digest, kind)}
        self.rows = {}

    def held(self, root, names):
        if not self.names.issuperset(names):
            return call_body_hints(root, self.task, names)
        if root not in self.rows:
            self.rows[root] = call_body_hints(root, self.task, self.names)
        rows = self.rows[root]
        return None if rows is None else rows.intersection(names)


class LooseViewHintBatch:
    """Read a bounded prefix of loose skeletons; probe each relevant container at most once in this batch."""

    def __init__(self, replay, candidates):
        self.replay = replay
        self.hints = CallBodyHintBatch(replay.task, ((digest, "json") for digest in candidates))

    def skeleton(self, digest, bound):
        from ouroboros.confined_files import open_confined_file

        replay = self.replay
        body, shared = names = call_body_hint_names(digest, "json")
        for root, prefix in ((replay.parent, ()), (replay.child, replay.child_parts)):
            held = self.hints.held(root, names)
            if held is None:
                return None
            if body in held:
                return b""
            if shared in held:
                return None  # only demand opens a container skeleton; later views may depend on its order
            blobs = root / "observability" / "blobs"
            for name in (body, shared):
                try:
                    info = (blobs / f"{name}.gz").lstat()
                except (FileNotFoundError, NotADirectoryError):
                    continue
                if not stat.S_ISREG(info.st_mode):
                    return None
                if name == body:
                    return b""  # a whole loose file needs no speculative inflate
                handle, _ = open_confined_file(replay.anchor, (*prefix, "observability", "blobs", f"{name}.gz"))
                with handle, gzip.GzipFile(fileobj=handle, mode="rb") as stream:
                    return stream.read(bound)
        return b""


def loose_view_digests(cache, views, proven, *, remaining, digest_of, check_open):
    """Read a bounded first-use prefix of loose skeletons, stopping at the first unproved ordering."""
    from ouroboros import store
    from ouroboros.evidence_xz import READ_CHUNK
    from ouroboros.shared_values import token_digests
    from ouroboros.task_custody import PublicationClosed

    limit = cache.limit // HINT_KEY_BYTES
    digests = {}
    eligible = (ref for owner, ref in islice(views, limit) if owner == cache.replay.task and ref.get("kind") == "json")
    while batch := tuple(islice(eligible, HINT_BATCH_VIEWS)):
        names = {sha for ref in batch if isinstance(sha := ref.get("sha256"), str) and len(sha) == 64}
        probe = LooseViewHintBatch(cache.replay, names)
        for ref in batch:
            check_open()
            bound = min(remaining, cache.limit, READ_CHUNK)
            try:
                skeleton = probe.skeleton(digest_of(ref), bound)
            except PublicationClosed:
                raise
            except (store.StoreError, OSError, sqlite3.Error, ValueError, EOFError, zlib.error):
                return digests  # only demand may retry the failed probe
            if skeleton is None or len(skeleton) >= bound:
                return digests  # later hints could jump past an earlier view's first part
            remaining -= len(skeleton)
            for digest in token_digests(skeleton):
                if (digest, "json") not in proven:
                    digests[digest] = None  # unique, in the order the splice will first need them
                if len(digests) == limit:
                    return digests
            del skeleton
    return digests


class PartCache:
    """Bounded part bytes with reach (shared or one task), plus scope-local hint cancellations.

    Only a verified taskless read or a direct shared placement earns taskless reuse. Warming and refilling
    a pack member do not establish this on their own.
    """

    def __init__(self, limit: int, packed_only: bool = False, replay: Optional[PackedPartReplay] = None) -> None:
        self.limit, self.size, self.parts, self.packed_only = limit, 0, collections.OrderedDict(), packed_only
        self.replay = replay
        self.container_hits = collections.OrderedDict()  # digests for this replay's parent and task only

    def get(self, key: tuple, *, taskless: bool = False, task_id: Optional[str] = None) -> Optional[bytes]:
        entry = self.parts.get(key)
        if entry is None or (entry[1] is not True and (taskless or (task_id and entry[1] != task_id))):
            return None
        self.parts.move_to_end(key)
        return entry[0]

    def put(self, key: tuple, raw: bytes, *, taskless: bool = False, task_id: Optional[str] = None) -> None:
        if len(raw) > self.raw_budget:
            return
        old, scope = self.parts.pop(key, (b"", False))
        self.size += len(raw) - len(old)
        self.parts[key] = (raw, taskless or scope is True or task_id or scope)
        self.trim()

    def move(self, source: tuple, target: tuple) -> None:
        """Move verified warm bytes without giving them stronger provenance than the target already had."""
        raw, _ = self.parts.pop(source)
        old, scope = self.parts.pop(target, (b"", False))
        self.size -= len(old)
        self.parts[target] = (raw, scope)

    @property
    def raw_budget(self) -> int:
        return self.limit - (0 if self.replay is None else self.replay.bytes)

    def trim(self) -> None:
        budget = self.raw_budget
        while self.parts and self.size > budget:
            _key, (old, _taskless) = self.parts.popitem(last=False)
            self.size -= len(old)

    def read_packed_member(self, root, task_id, pack, member, *, read, part="check", hint=False,
                           expected_size=-1, indexed=False):
        """Reuse a placement only after demand selects it; only a child gzip refill stays placement-bound."""
        replay = self.replay
        size = member["size"]
        key = (replay.key(root, task_id, pack, member) if type(size) is int and 0 < size <= self.limit else None)
        if key is None:
            return read(pack, member), False
        if not hint and expected_size in (-1, size):
            ordinary_key = (str(replay.anchor), member["sha256"])
            warm_key = ("warm", key)
            warm = self.get(warm_key)
            resident = self.get(ordinary_key) if warm is None else warm
            if resident is not None and replay.reloaded(key, resident) is not None:
                if warm is not None:
                    self.move(warm_key, ordinary_key)
                return resident, False  # only directly verified bytes live at the ordinary key
            if part in ("check", "carry"):
                refill_key = ("refill", key)
                refill = self.get(refill_key)
                if (raw := replay.reloaded(key, refill)) is not None:
                    if refill is None:
                        self.put(refill_key, raw)
                    return raw, True
        # Index bytes already serve a taskless splice. An own record still needs a placement witness
        # to reuse its resident bytes after the splice independently selects and restamps the index member.
        if (not hint and not (not indexed and part == "record" and expected_size in (-1, size)
                              and size <= self.raw_budget)
                and not replay.has_loose_part(member["sha256"])):
            return read(pack, member), False  # no cheap reload after eviction; don't spend cache on a witness
        witnessed = []
        raw = read(pack, member, witnessed=witnessed.append,
                   **({"_hint_opener": lambda: replay.open_pack(pack.name)[0]} if hint else {}))
        if witnessed and expected_size in (-1, size) and replay.remember(key, witnessed[0], self.limit):
            if hint:
                self.put(("warm", key), raw)
            self.trim()
        return raw, False

    def offer(self, root, sha256, raw, *, place, taskless, task_id, from_container, cache_bytes):
        if from_container and self.packed_only:
            # The hint is expendable: no bytes, path probe or lookup authorization comes from this observation.
            if self.replay is not None and self.replay.matches(root, task_id):
                self.container_hits[sha256] = None
                self.container_hits.move_to_end(sha256)
                if len(self.container_hits) > self.limit // HINT_KEY_BYTES:
                    self.container_hits.popitem(last=False)
        elif cache_bytes and not (self.packed_only and (root / "observability" / "blobs" / f"{sha256}.json.gz").is_file()):
            self.put((place if place is not None else os.path.realpath(root), sha256), raw,
                     taskless=taskless, task_id=task_id)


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
