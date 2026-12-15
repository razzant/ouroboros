"""Retain an immutable reference graph once, without retaining its payloads.

The existing call-id file is a marked accounting projection. Historical manifest
versions are exact UTF-8 objects in the existing CAS, addressed by their original
digest. Captured sources keep their bytes; readers resolve placement separately.
The worklist owns only references and file identities, never decoded history.
Immutable files share hardlinks where supported; repairs replace their names,
never write into a published inode. Every link failure keeps the copy path.
"""
from __future__ import annotations

import contextvars
import errno
import gzip
import hashlib
import heapq
import json
import os
import pathlib
import shutil
import sqlite3
import uuid
import zlib
from collections import deque
from contextlib import ExitStack, contextmanager
from functools import partial
from typing import Any

from ouroboros import evidence_packs as packs, store
from ouroboros.utils import file_identity

_WALK = contextvars.ContextVar("immutable_source_retention", default=None)
# The maintenance job whose row keeps the promotion retry's durable observations (``RetentionMemo``).
MEMO_JOB = "child_ref_promotion"


class InvalidRetainedSource(ValueError):
    """A deterministic retention refusal at captured bytes or a publication slot.

    ``paths`` names the files the verdict also read (an attachment's placement, an absent destination). The
    retry memo watches them beside the source, so only a change reopens the walk;
    transient I/O and store contention keep their own, retryable exceptions.
    """

    def __init__(self, message: str, *paths: Any, observed=None):
        super().__init__(message)
        self.paths = tuple(str(path) for path in paths if str(path or ""))
        self.observed = observed

    def retry_facts(self) -> dict:
        facts = {"failure_kind": "invalid_source", "watched_paths": sorted(set(self.paths))}
        if self.observed is not None:
            path, info = self.observed
            stamp = file_identity(info) if info is not None else ("FileNotFoundError", errno.ENOENT)
            facts.update(failed_path=str(path), failed_stamp=stamp)
        return facts


def active_walk():
    return _WALK.get()


def retained_child_root(canonical: pathlib.Path, child: pathlib.Path, task_id: str = "", *,
                        strict: bool = False, _canonical_row: Any = None) -> bool:
    """Only the installation's physical child layouts confer fallback custody. With ``strict=True``, unreadable store
    or directory checks raise instead of posing as absence; missing paths, links and non-matching rows stay ``False``."""
    import errno
    from ouroboros.confined_files import confined_directory, physical_path, real_directory, root_spellings
    from ouroboros.task_custody import recorded_execution_drive
    from ouroboros.task_store import read_document

    try:
        spellings = root_spellings(canonical)  # a configured child keeps its layout checks
        canonical, child = spellings[0], physical_path(spellings, child)
        try:
            parts = child.relative_to(canonical).parts
        except ValueError:
            return False
        if not ((len(parts) == 4 and parts[:2] == ("state", "headless_tasks") and parts[3] == "data")
                or (len(parts) == 2 and parts[0] == "task_drives")):
            return False
        owner = parts[2] if len(parts) == 4 else parts[1]
        if task_id and task_id != owner:
            # Prove a retry's execution placement from canonical facts BEFORE touching scratch or its store.
            proven = _canonical_row if isinstance(_canonical_row, dict) else (read_document(canonical, task_id) or {})
            if not recorded_execution_drive(proven, child, spellings):
                return False
        try:
            with confined_directory(canonical, parts):
                pass
        except OSError as exc:
            if (not strict or isinstance(exc, (FileNotFoundError, NotADirectoryError))
                    or exc.errno == errno.ELOOP or not real_directory(child)):
                return False
            raise
        if not task_id or task_id == owner:
            return True
        # A timeout successor may occupy the original drive; its own durable result binds that occupant.
        row = read_document(child, task_id)
        return isinstance(row, dict) and row.get("task_id") == task_id
    except Exception:
        if strict:
            raise
        return False


def retained_task_roots(canonical: pathlib.Path, task_id: str, *, strict: bool = False,
                        on_error: Any = None, gaps: Any = None) -> list[pathlib.Path]:
    """Read-only source candidates for the task's own retained execution bytes. With ``strict=True``, unreadable
    placements or retry lookups raise (or report via ``on_error(path, exc)`` and stop before staler fallbacks);
    otherwise a ``gaps`` list receives each unreadable path while the same candidates are returned."""
    from ouroboros.task_store import read_document

    strict = bool(strict or on_error is not None)

    def _fail(path: pathlib.Path, exc: Exception) -> bool:
        if on_error is not None:
            on_error(path, exc)
            return True
        if strict:
            raise exc
        if gaps is not None:
            gaps.append(str(path))
        return False

    def _row(path, owner):
        try:
            return read_document(path, owner) or {}
        except Exception as exc:
            _fail(path, exc)
            return None

    return list(_retained_task_roots(canonical, task_id, _row, _fail, strict=strict or gaps is not None))


def _retained_task_roots(canonical, task_id, read_row, on_error, *, strict):
    """Yield the task's fixed layouts before asking its row for additional placements."""
    from ouroboros.confined_files import physical_path, root_spellings
    from ouroboros.task_custody import child_drive_candidates

    try:
        spellings = root_spellings(canonical)
    except Exception as exc:
        on_error(pathlib.Path(canonical), exc)
        return
    root, seen = spellings[0], set()
    for path in (root / "state" / "headless_tasks" / task_id / "data", root / "task_drives" / task_id):
        seen.add(path)
        try:
            if retained_child_root(canonical, path, task_id, strict=strict):
                yield path
        except Exception as exc:
            if on_error(path, exc):
                return
    row = read_row(root, task_id)
    if row is None:
        return
    for candidate in child_drive_candidates(row):  # configured spelling, matching the retry proof
        path = physical_path(spellings, candidate)
        if path in seen:
            continue
        seen.add(path)
        try:
            if retained_child_root(canonical, path, task_id, strict=strict, _canonical_row=row):
                yield path
        except Exception as exc:
            if on_error(path, exc):
                return


@contextmanager
def _exact_source_locations(root, task_id, *, anchor=None):
    """A refused placement stays unknown only if no admitted exact copy answers this read."""
    unavailable = None
    with ExitStack() as scope:
        def refused(exc):
            nonlocal unavailable
            if unavailable is None:
                scope.enter_context(store.acquisition_budget(0))  # remaining exact-copy probes do not wait again
            if unavailable is None or unavailable.reason == "contention":
                unavailable = exc

        def placement_failure(exc):
            reason = "busy" if exc.reason == "contention" else "unreadable"
            return packs.EvidenceUnavailable(f"evidence_unavailable: retained source placement ({reason}): {exc}",
                                             reason=reason)

        def locations():
            try:
                yield from _source_locations(root, task_id, anchor=anchor, on_refusal=refused)
            except store.StoreBusy as exc:
                if unavailable is None:
                    raise  # authoritative row reads already report a typed refusal to their callers
                refused(exc)
            if unavailable is not None:
                raise placement_failure(unavailable) from unavailable

        try:
            yield locations()
        except (store.StoreBusy, packs.EvidenceUnavailable, packs.SidecarCorrupt) as exc:
            # An unreadable sidecar can carry a busy index fallback as its explicit cause.
            cause = exc.__cause__ if isinstance(exc, packs.SidecarCorrupt) else exc
            if unavailable is not None and unavailable.reason != "contention" and (
                isinstance(exc, store.StoreBusy) and exc.reason == "contention"
                or isinstance(cause, packs.EvidenceUnavailable) and cause.reason == "busy"
            ):
                raise placement_failure(unavailable) from unavailable
            raise


def read_retained_task_source(root, task_id, ref, *, anchor=None, admit_target=None):
    """Resolve retained execution or retry-predecessor bytes with the same verifier."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.saved_state_retirement import retired_message

    tried = []
    with _exact_source_locations(root, task_id, anchor=anchor) as locations:
        for source_root, owner in locations:
            tried.append((source_root, owner))
            try:  # loose or packed at this placement; damage is explicit, absence tries the next one
                return read_actor_source_bytes(source_root, owner, ref, retained=False, anchor=anchor,
                                               admit_target=admit_target)
            except FileNotFoundError:
                continue
    name = pathlib.PurePosixPath(str(ref["path"])).name
    for source_root, owner in tried:  # a retired saved state's record says when and why it went (its work ended or moved on) and where its content is
        note = retired_message(source_root, owner, name)
        if note:
            raise FileNotFoundError(f"actor source unavailable: {note}")
    raise FileNotFoundError(f"actor source unavailable: {ref['path']}")


def _source_locations(root, task_id, *, anchor=None, on_refusal=None):
    """Own sources first, then the reaper's exact, reciprocal retry links; no scan/copy."""
    from ouroboros.confined_files import physical_path, root_spellings
    from ouroboros.task_results import load_task_result, validate_task_id

    root, owner, seen = pathlib.Path(root), validate_task_id(task_id), set()
    start = (load_task_result(root, owner, strict=True) or {}) if anchor is None else None
    canonical = pathlib.Path(anchor if anchor is not None else start.get("budget_drive_root") or root)
    # An anchor stays as configured for its row facts; one physical root is read once.
    spellings = root_spellings(anchor) if anchor is not None else ()
    separate = physical_path(spellings, root) != physical_path(spellings, canonical)
    row = None if separate else start

    def read_row(_root, task):
        nonlocal row
        if row is None:
            row = load_task_result(canonical, task, strict=True) or {}
        return row

    def placement_error(_path, exc):
        if on_refusal is not None and isinstance(exc, store.StoreBusy):
            on_refusal(exc)
        return False  # a different independently proven placement can still hold the exact bytes

    while owner not in seen:
        seen.add(owner)
        if separate:
            yield root, owner
        yield canonical, owner
        for child in _retained_task_roots(canonical, owner, read_row, placement_error, strict=on_refusal is not None):
            yield child, owner
        canonical_row = read_row(canonical, owner)
        predecessor = canonical_row.get("timeout_retry_from")
        if not predecessor or canonical_row.get("original_task_id") != predecessor:
            return
        predecessor = validate_task_id(predecessor)
        row = load_task_result(canonical, predecessor, strict=True) or {}
        if row.get("retry_task_id") != owner:
            return
        owner = predecessor


def retry_lineage_owns(root, task_id, owner) -> bool:
    """Whether ``owner`` is ``task_id`` or one of its predecessors on those same retry links."""
    return any(found == owner for _root, found in _source_locations(root, task_id))


def source_handle_digest(relative) -> str:
    """The sha256 an artifact-relative ``source_handles/<category>/<name>-<sha256>.<ext>`` address names, else ``""``."""
    import re

    rel = pathlib.PurePosixPath(relative)
    match = re.fullmatch(r".+-([0-9a-f]{64})\.[A-Za-z0-9]+", rel.name)
    return match[1] if len(rel.parts) == 3 and rel.parts[0] == "source_handles" and match else ""


def retained_actor_source_read_target(root, task_id, relative, *, target_refused=None, defer_reads=None,
                                      materialize: bool = True):
    """Placement alias, not write authority. With a deferred-read map, resolve using only placement metadata
    and register verification at the exact target instead of opening it; with ``materialize=False``, verify a
    container-held handle where it is, without extracting it. A retired name still explains a miss."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.saved_state_retirement import retired_message
    from ouroboros.task_source_views import verify_virtual_retained_handle

    digest = source_handle_digest(relative)
    if not digest:
        return None
    retired = None
    with _exact_source_locations(root, task_id) as locations:
        for source_root, owner in locations:
            path = task_artifact_dir_path(source_root, owner, create=False) / relative
            target = path.resolve(strict=False)
            if target_refused is not None and target_refused(target):
                return target  # let the file-admission owner publish the refusal; no materialization
            loose = path.exists() or path.is_symlink()
            if defer_reads is not None:
                if loose or packs.has_packed_handle(source_root, owner, relative):
                    defer_reads.setdefault(target, {}).setdefault(
                        digest, partial(_verify_retained_handle, source_root, owner, relative, digest, path,
                                        restore=not loose, exact=target))
                    return target
            elif not loose and not materialize:
                virtual = verify_virtual_retained_handle(source_root, owner, relative, digest, target)
                if virtual is not None:
                    return virtual
            elif loose or packs.materialize_handle(source_root, owner, relative) is not None:
                _verify_retained_handle(source_root, owner, relative, digest, path)
                return path.resolve(strict=True)
            retired = retired or (path if retired_message(source_root, owner, pathlib.PurePosixPath(relative).name) else None)
    return retired


def _verify_retained_handle(root, owner, relative, digest, path, *, restore=False, exact=None):
    from ouroboros.artifacts import read_actor_source_bytes

    if exact is not None and path.resolve(strict=False) != exact:
        raise ValueError("retained source placement changed after admission")
    if restore:
        packs.materialize_handle(root, owner, relative)
    ref = {"kind": "task_source", "root": "artifact_store", "path": relative,
           "size": path.stat().st_size, "sha256": digest}
    read_actor_source_bytes(root, owner, ref, retained=exact is None)
    return {"sha256": digest, "size": ref["size"]}


def manifest_version_ref(root: pathlib.Path, digest: str) -> dict:
    """The exact manifest version uses the existing text CAS, no side index."""
    import re

    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("observability manifest version has no valid sha256")
    return {"path": str(pathlib.Path(root) / "observability" / "blobs" / f"{digest}.txt.gz"),
            "sha256": digest, "kind": "txt", "encoding": "gzip"}


def _check_open():
    from ouroboros.task_custody import fence_publication

    fence_publication()


def memo_epoch() -> str:
    """The body that judged a refusal: a new release looks again at every remembered one."""
    from ouroboros import __version__

    return str(__version__)


def _inventory_manifest(directory, path, task_id):
    """Validate who owns this entry before queuing its closure. Never infer from the folder or coerce ids."""
    from ouroboros import observability as obs
    from ouroboros.confined_files import open_regular_file

    handle, info = open_regular_file(directory, path.name)
    with handle:
        raw = handle.read()
    try:
        manifest = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise InvalidRetainedSource("unreadable call inventory manifest", observed=(path, info)) from exc
    owner, call = (manifest.get("task_id"), manifest.get("call_id")) if isinstance(manifest, dict) else (None, None)
    if not isinstance(owner, str) or not owner or call != path.stem:
        raise InvalidRetainedSource("unproven call inventory identity", observed=(path, info))
    address = obs.call_manifest_path(directory.parents[2], owner, call)
    if address.name != path.name:
        raise InvalidRetainedSource("call inventory identity does not match its address", observed=(path, info))
    if owner != task_id:
        # A sibling identity is legitimate here only if its own physical address is this directory.
        sibling = address.parent
        if sibling == directory or (not sibling.is_symlink() and sibling.exists() and sibling.samefile(directory)):
            return None
        raise InvalidRetainedSource("call inventory identity does not match its address", observed=(path, info))
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "call_id": call}


def _vouches(read, data, node) -> bool:
    """Whether the bytes ``read``'s own read verified also verify ``node``'s claims, so reading it would only repeat
    that check: the same task source, or a blob of the same sha256 and kind at a size its ref allows. One (pack,
    offset) alone is not enough: an empty member starts where the next one does, and a carrier may claim another
    size."""
    if node["kind"] == "source":
        return node["task_id"] == read["task_id"] and all(
            str(node["ref"].get(key)) == str(read["ref"].get(key)) for key in ("root", "path", "sha256", "size"))
    try:
        sha256, kind, size = packs.blob_ref_fields(node["ref"])
    except ValueError:
        return False
    return (sha256, kind) == packs.blob_ref_fields(read["ref"])[:2] and size in (-1, len(data[0]))


class RetentionWalk:
    """One operation's compact, role/owner/destination-bound reference work."""

    def __init__(self, parent, child, state):
        self.parent, self.child, self.state = pathlib.Path(parent), pathlib.Path(child), state
        self.nodes: dict[tuple, dict] = {}
        self.queue = deque()
        self.discovering = False
        self.current_node = None
        # (sha256, kind) whose PARENT bytes this walk decoded and matched; canonical objects are immutable and
        # outlive it (a loose name goes only once a verified pack holds its bytes). Never child bytes, a
        # returned root, an index row or a failed check.
        self.parent_proven: set[tuple[str, str]] = set()
        # An xz stream only reads forward, so packed members decode in ascending (pack, offset): N members cost one
        # pass, not one rewind each. ``sweep`` is the current pass; what is discovered behind it waits for the next.
        self.sweep: list[tuple] = []
        self.next_sweep: list[tuple] = []
        self.swept_to: tuple = ()
        self.after_packed: deque = deque()  # loose blobs in queue order: a view's skeleton follows its packed parts

    def _position(self, node):
        """The ``(pack, offset)`` this node decodes first, ``()`` when a loose copy answers. The parent is asked first:
        a member it packed is decoded by the destination's proof even when the read takes a loose copy beside the
        producer. Only an ordering hint: ``_read_source`` still resolves and verifies. A root that cannot answer now
        (``read_position`` never waits for a catalog) leaves the question to the next one; when none answers, the node
        keeps its queue order."""
        ref, kind = node["ref"], node["kind"]
        for root in dict.fromkeys((self.parent, self.child)):
            try:
                position = (packs.read_position(root, task_id=node["task_id"], rel_path=ref["path"]) if kind == "source"
                            else packs.read_position(root, sha256=ref["sha256"], kind=ref["kind"],
                                                     task_id=node["task_id"]))
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if position is not None:
                return position
        return ()

    @staticmethod
    def _blob_place(root, ref, task=""):
        """Where ``root`` answers for a blob: ``(path, True)`` for its loose copy (else the exact locator inside a
        retained root), a view's skeleton placement or the private call container of ``task`` that holds it (whole
        or as a skeleton), ``(path, False)`` for the address only its packs can answer."""
        from ouroboros import observability as obs, task_source_store as tss

        try:  # this root's loose copy, else the exact locator inside a retained root
            return obs._blob_ref_path(root, ref), True
        except FileNotFoundError:  # nothing loose: a view's skeleton placement, a call container, else a pack member
            placement = packs.shared_placement_path(root, ref["sha256"])
            if ref["kind"] == "json" and placement.is_file():
                return placement, True  # promoted as the placement; its parts travel through the manifest
            if obs._call_task(task):
                container = tss.call_container_path(root, task)
                names = [obs.call_body_name(ref["sha256"], ref["kind"], shared=shared)
                         for shared in dict.fromkeys((False, ref["kind"] == "json"))]
                try:
                    if any(tss.get_source_info(root, task, name, container_path=container) for name in names):
                        return container, True  # promoted as rows of the parent's call container (``_blob``)
                except (OSError, sqlite3.Error, ValueError):
                    pass  # the read below names what this container cannot answer
            return root / "observability" / "blobs" / f"{ref['sha256']}.{ref['kind']}.gz", False

    def _next_node(self):
        """``(node, position)``: manifests and loose sources in queue order, packed members ascending, loose blobs
        last."""
        while self.queue:
            node = self.queue.popleft()
            position = () if node["kind"] == "manifest" else self._position(node)
            if position:
                entry = (position, len(self.nodes), id(node), node)
                if position >= self.swept_to:
                    heapq.heappush(self.sweep, entry)
                else:
                    self.next_sweep.append(entry)
            elif node["kind"] == "blob":
                self.after_packed.append(node)
            else:
                return node, ()
        if not self.sweep and self.next_sweep:
            self.sweep, self.next_sweep, self.swept_to = self.next_sweep, [], ()
            heapq.heapify(self.sweep)
        if self.sweep:
            self.swept_to, _, _, node = heapq.heappop(self.sweep)
            return node, self.swept_to
        return (self.after_packed.popleft(), ()) if self.after_packed else (None, ())

    def reference(self, ref, task_id, carrier="metadata", *, first=False):
        from ouroboros import observability as obs

        _check_open()
        kind = "source" if obs._is_task_source_ref(ref) else "blob" if obs._is_blob_ref(ref) else "manifest"
        if kind == "manifest":
            carrier = "metadata"  # Its verified call_type owns payload provenance.
        key = (str(self.parent), str(self.child), str(task_id), carrier, kind,
               str(ref.get("path")), str(ref.get("sha256")), str(ref.get("call_id")), str(ref.get("size")))
        node = self.nodes.get(key)
        if node is None:
            node = {"ref": dict(ref), "task_id": task_id, "carrier": carrier, "kind": kind,
                    "key": key, "dependencies": set()}
            self.nodes[key] = node
            (self.queue.appendleft if first else self.queue.append)(node)
        if self.current_node is not None:
            self.current_node["dependencies"].add(node["key"])
        if self.discovering or kind == "source":
            # Captured JSON is NEVER a placement projection, and a task_source carrier
            # keeps its own reference: one node per file reads, verifies and copies the
            # bytes, a failure stays a promotion fact, and no carrier receives another
            # carrier's shape or a placeholder.
            return dict(ref)
        return dict(node.get("result", ref))

    def _read_source(self, node):
        from ouroboros import artifacts, observability as obs

        ref, task = node["ref"], node["task_id"]
        kind = node["kind"]
        failures, places = [], []
        # A valid canonical version wins, then the producer's retained version. A blob is read in two phases, each
        # canonical first: every root's loose copy or view skeleton, then the roots only their packs answer for, so
        # bytes beside their producer never wait behind another root's catalog (any copy verifies by its sha256;
        # only the parent's own bytes prove the destination, ``_blob``).
        for root in dict.fromkeys((self.parent, self.child)):
            try:
                if kind == "source":
                    # The byte reader owns identity (kind, root, placement, size, sha256);
                    # a carrier's ``read`` is presentation for the model, never checked here.
                    return artifacts.read_actor_source_bytes(root, task, ref), root
                if kind == "manifest":
                    return obs.read_call_manifest_ref(root, ref, task_id=task, with_raw=True), root
                places.append((root, *self._blob_place(root, ref, task)))
            except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, EOFError, zlib.error) as exc:
                failures.append(exc)
        for root, path, _loose in sorted(places, key=lambda place: not place[2]):
            try:
                # Bytes and placement come from the SAME root, so a corrupt canonical copy is
                # repaired from the child placement instead of being read through it.
                return (packs.blob_bytes(pathlib.Path(*path.parts[:-3]), {**ref, "path": ""}, task_id=task),
                        path), root
            except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, EOFError, zlib.error) as exc:
                failures.append(exc)

        # Across blob roots, a typed placement gap must reach _drain as an owed read.
        waiting = next((error for error in failures if isinstance(error, packs.EvidenceUnavailable)), None)
        transient = (waiting if kind == "blob" else None) or next((error for error in failures if isinstance(error, OSError)
                          and not isinstance(error, (FileNotFoundError, gzip.BadGzipFile))), None)
        if transient is not None:
            raise transient
        raise next((error for error in reversed(failures) if not isinstance(error, FileNotFoundError)), failures[-1])

    def _discover(self, payload, task_id, carrier):
        from ouroboros import observability as obs

        self.discovering = True
        try:
            obs._rewrite_service_payload(payload, self.parent, self.child, task_id, self.state, carrier=carrier)
        finally:
            self.discovering = False

    def _source(self, node, raw):
        from ouroboros import artifacts
        from ouroboros.review_source_closure import promote_source_payload
        from ouroboros.task_custody import PublicationClosed

        ref, task = node["ref"], node["task_id"]
        rel = pathlib.PurePosixPath(ref["path"])
        suffix = f"-{ref['sha256']}."
        if len(rel.parts) != 3 or rel.parts[0] != "source_handles" or suffix not in rel.name:
            raise ValueError("invalid actor source locator")
        source_id, extension = rel.name.rsplit(suffix, 1)
        self.discovering = True
        try:
            preserved = promote_source_payload(raw, source_id=source_id, extension=extension,
                category=rel.parts[1], parent_root=self.parent, child_root=self.child, task_id=task, state=self.state)
        finally:
            self.discovering = False
        if preserved != raw:
            raise ValueError("immutable source retention changed captured bytes")
        _check_open()
        try:
            destination = artifacts.task_artifact_dir_path(self.parent, task) / ref["path"]
            if rel.parts[1] != "context_checkpoints" and not destination.exists():
                directory = artifacts.task_artifact_dir_path(self.child, task)
                source = directory / ref["path"]
                try:
                    # Only the child's own loose file, compared byte for byte, is linked: a pack member or a
                    # retained fallback has no inode to share (the verified bytes are copied below).
                    if (not source.is_symlink() and source.resolve().is_relative_to(directory.resolve())
                            and source.read_bytes() == raw):
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        _check_open()
                        os.link(source, destination)
                except PublicationClosed:
                    raise
                except (OSError, ValueError):
                    pass  # Copy the verified bytes below if no direct immutable file can be linked.
            stored = artifacts.store_actor_source_bytes(self.parent, task, category=rel.parts[1],
                source_id=source_id, data=raw, extension=extension)
        except PublicationClosed:
            raise
        except OSError as exc:
            # Another publisher may have won a Windows create/replace race.
            # Check the actual destination, never the retained-child fallback.
            if rel.parts[1] == "context_checkpoints":
                from ouroboros.task_source_views import verify_parent_source_race
                if not verify_parent_source_race(self.parent, task, ref, raw, write_error=exc):
                    raise
                stored = ref
            else:
                destination = artifacts.task_artifact_dir_path(self.parent, task) / ref["path"]
                if destination.is_symlink() or destination.read_bytes() != raw:
                    raise
                stored = ref
        if stored["sha256"] != ref["sha256"] or stored["path"] != ref["path"]:
            raise ValueError("immutable source retention changed source identity")
        self.state["promoted_source_handle_count"] += 1
        return dict(ref)

    def _blob(self, node, data):
        from ouroboros import observability as obs
        from ouroboros.utils import replace_atomic

        raw, source_path = data
        ref, task, carrier = node["ref"], node["task_id"], node["carrier"]
        if ref["kind"] == "json" and carrier != "response_ref":
            self._discover(json.loads(raw.decode("utf-8")), task, carrier)
        from_container = source_path.suffix == ".sqlite"  # a private call container held it (``_blob_place``)
        target = self.parent / "observability" / "blobs" / (
            f"{ref['sha256']}.{ref['kind']}.gz" if from_container else source_path.name)
        placement = target.name.endswith(packs.SHARED_PLACEMENT_SUFFIX)
        _check_open()
        def parent_whole():  # one reconstruction reads a part its skeleton names twice once
            # A probe never waits: a catalog that cannot answer now proves nothing, so the bytes are carried and
            # read back from the parent.
            with packs.part_cache_scope(), store.acquisition_budget(0):
                whole = packs.blob_bytes(self.parent, {**ref, "path": ""}, task_id=task)
                if carrier == "response_ref" and ref["kind"] == "json":  # the parent's own part, for the views after it
                    packs.remember_part(self.parent, ref["sha256"], whole)
                return whole == raw

        def verified_destination():
            from ouroboros.task_custody import PublicationClosed

            if placement:  # a skeleton verifies only as the whole it splices to, from this parent's parts
                try:
                    return parent_whole()
                except (OSError, sqlite3.Error, ValueError, EOFError, zlib.error):
                    return False
            digest, size = hashlib.sha256(), 0
            try:
                with gzip.open(target, "rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        _check_open()
                        digest.update(chunk)
                        size += len(chunk)
            except PublicationClosed:
                raise
            except (OSError, EOFError, zlib.error):
                try:  # the parent itself may hold these bytes as a pack member (never a child placement)
                    return parent_whole()
                except (OSError, sqlite3.Error, ValueError, EOFError, zlib.error):
                    return False
            return digest.hexdigest() == ref["sha256"] and size == int(ref["size"])

        def held(*, fresh=False):
            """This walk's parent proof, else a decode (always after a write); a packed member read
            again rewinds its xz stream, so a verdict stands until this node writes."""
            if not fresh and (ref["sha256"], ref["kind"]) in self.parent_proven:
                return True
            verified = verified_destination()
            if verified:
                self.parent_proven.add((ref["sha256"], ref["kind"]))
            return verified

        if from_container:  # rows of the parent's call container, never a loose copy unless that container refuses
            from ouroboros import task_source_store as tss

            if source_path.resolve() != tss.call_container_path(self.parent, task).resolve() and not held():
                self._carry_rows(source_path, ref, raw, task)
                if not held(fresh=True):
                    raise OSError("retained blob destination failed verification")
            self.state["promoted_ref_count"] += 1
            return {**ref, "path": str(target), "task_id": task,
                    "compressed_size": target.stat().st_size if target.is_file() else 0}
        if source_path.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            verified = held()
            if placement and not verified and self._carry_parts(packs.read_loose_gzip(source_path), task):
                verified = held(fresh=True)
            if not verified:
                temporary = target.with_name(f".{target.name}.tmp.{uuid.uuid4().hex}")
                try:
                    try:
                        os.link(source_path, temporary)
                    except OSError:
                        if source_path.is_file():
                            shutil.copyfile(source_path, temporary)
                        else:  # the child's copy is a pack member: write the verified bytes as a loose blob
                            with gzip.open(temporary, "wb", compresslevel=1) as stream:
                                stream.write(raw)
                    obs._chmod_private(temporary)
                    _check_open()
                    replace_atomic(temporary, target)
                finally:
                    temporary.unlink(missing_ok=True)
                verified = held(fresh=True)
            if not verified:
                raise OSError("retained blob destination failed verification")
        self.state["promoted_ref_count"] += 1
        canonical = target.with_name(f"{ref['sha256']}.{ref['kind']}.gz") if placement else target
        return {**ref, "path": str(canonical), "compressed_size": target.stat().st_size if target.is_file() else 0}

    def _carry_parts(self, skeleton, task, *, rows=False) -> int:
        """A view's parts into the parent before its skeleton, counting the parts written: loose files, or with
        ``rows`` (a view promoted from a call container, whose refs name the task) rows of the task's call container.
        A call manifest queues them first; a view referenced from anywhere else (a trace, a usage fact) brings them
        here."""
        from ouroboros import observability as obs
        from ouroboros.shared_values import token_digests

        carried = 0
        for digest in token_digests(skeleton):
            if (digest, "json") in self.parent_proven:
                continue
            part = {"sha256": digest, "kind": "json", "encoding": "gzip"}
            try:
                with store.acquisition_budget(0):  # a probe never waits: what it cannot prove now is carried
                    packs.blob_bytes(self.parent, part, expected_kind="json", task_id=task)
                self.parent_proven.add((digest, "json"))
                continue  # the parent already holds it
            except (OSError, sqlite3.Error, ValueError, EOFError, zlib.error):
                pass
            _check_open()
            obs.write_blob_bytes(self.parent, packs.blob_bytes(self.child, part, expected_kind="json", task_id=task),
                                 task_id=task if rows else "")
            self.state["promoted_ref_count"] += 1
            carried += 1  # written, not proven: the skeleton's check reads it back
        return carried

    def _carry_rows(self, container, ref, raw, task):
        """A body the child holds in its private call container into the parent's (``observability._store_bodies``:
        loose files when that container refuses the write); a view held there as a skeleton stays one, after its
        parts."""
        from ouroboros import observability as obs, task_source_store as tss

        name = obs.call_body_name(ref["sha256"], ref["kind"])
        bodies = {name: raw}
        if ref["kind"] == "json" and tss.get_source_info(self.child, task, name, container_path=container) is None:
            shared = obs.call_body_name(ref["sha256"], "json", shared=True)
            skeleton = tss.get_source_bytes(self.child, task, shared, container_path=container)
            if skeleton is not None:
                self._carry_parts(skeleton, task, rows=True)
                bodies = {shared: skeleton}
        _check_open()
        obs._store_bodies(self.parent, task, bodies)

    def _manifest(self, node, data):
        from ouroboros import observability as obs
        from ouroboros.confined_files import open_regular_file

        raw, manifest = data
        ref, task = node["ref"], node["task_id"]
        call = ref["call_id"]
        target = obs.call_manifest_path(self.parent, task, call)
        same_store = (self.parent / "observability").resolve() == (self.child / "observability").resolve()
        if same_store:
            _check_open()
            return {**ref, "path": str(target.resolve())}
        if target.parent.resolve() != obs.call_manifest_directory(self.parent.resolve(), task):
            raise InvalidRetainedSource("linked call inventory destination", target.parent)
        _check_open()
        try:
            handle, info = open_regular_file(target.parent, target.name)
        except FileNotFoundError:
            previous = None
        else:
            with handle:
                previous = handle.read()
            try:
                previous_manifest = json.loads(previous)
            except (ValueError, RecursionError) as exc:
                raise InvalidRetainedSource("unreadable call inventory destination", target,
                                            observed=(target, info)) from exc
            if not isinstance(previous_manifest, dict) or (previous_manifest.get("task_id"),
                    previous_manifest.get("call_id")) != (task, call):
                raise InvalidRetainedSource("different or unproven call owns the destination", target,
                                            observed=(target, info))
        version = obs.write_blob(self.parent, raw.decode("utf-8"), kind="txt")
        if version["sha256"] != ref["sha256"]:
            raise ValueError("retained manifest identity changed")
        call_type = str(manifest.get("call_type") or "")
        carrier = ("call_request" if call_type.endswith("_request") else "call_response"
                   if call_type.endswith(("_response", "_error", "_review_collected")) else "metadata")
        projection = dict(manifest)
        # The parts go to the front: every queued manifest's parts land before any skeleton, which verifies through
        # them, also through the parts only an earlier call's manifest listed (call ids sort in no time order).
        for part in manifest.get("shared_parts") or []:
            if isinstance(part, dict) and part.get("sha256"):
                self.reference({**part, "path": str(self.child / "observability" / "blobs" /
                                                    f"{part['sha256']}.{part.get('kind') or 'json'}.gz")}, task, "response_ref",
                               first=True)
        for name in ("full_payload_ref", "redacted_projection_ref"):
            nested = manifest.get(name)
            if isinstance(nested, dict) and nested:
                self.reference(nested, task, carrier)
                projection[name] = {**nested, "path": str(self.parent / "observability" / "blobs" /
                                                        f"{nested['sha256']}.{nested['kind']}.gz")}
        if pathlib.Path(ref["path"]).resolve() == target.resolve():
            # Native original stays native; same-store retention may not hide a
            # real unaccounted seal behind an imported-projection marker.
            return dict(ref)
        projection["promoted_call_manifest"] = True
        if previous is not None:
            obs.write_blob(self.parent, previous.decode("utf-8"), kind="txt")
            if not previous_manifest.get("promoted_call_manifest"):
                # An imported version must not hide a native seal from the
                # monetary auditor. Its exact version is already held in CAS.
                return {**ref, "path": str(target)}
            if previous_manifest == projection:
                self.state["promoted_ref_count"] += 1
                return {"path": str(target), "call_id": ref["call_id"],
                        "sha256": hashlib.sha256(previous).hexdigest()}
        _check_open()
        try:
            result = obs.write_call_manifest(self.parent, task_id=task, call_id=call, manifest=projection,
                                             create_only=previous is None)
        except obs.CallManifestPublicationUnsupported as exc:
            try:
                target.lstat()
            except FileNotFoundError:
                raise InvalidRetainedSource(str(exc), target, target.parent, observed=(target, None)) from exc
            raise FileExistsError(errno.EEXIST, "call inventory destination appeared during publication", target) from exc
        self.state["promoted_ref_count"] += 1
        return result

    def drain(self):
        with packs.part_cache_scope(packed_only=True):  # bounded: later views reuse the parts the sweep decoded
            self._drain()

    def _owe(self, node, exc):
        """Keep ``node`` owed at its address: a ``pending_refs`` fact (a source's at its child path), an incomplete walk,
        its own ref as the result. A later walk reads it again; only a deterministic refusal is remembered."""
        from ouroboros import observability as obs

        pending_ref = node["ref"]
        if node["kind"] == "source":
            pending_ref = {**pending_ref, "path": str(self.child / "task_results" / "artifacts" /
                                                       node["task_id"] / pending_ref["path"])}
        fact = obs._promotion_fact(pending_ref, f"{type(exc).__name__}: {exc}")
        if isinstance(exc, InvalidRetainedSource):
            fact.update(exc.retry_facts())
        obs._append_promotion_fact(self.state["pending_refs"], fact)
        self.state["status"] = "incomplete"
        node["result"] = dict(node["ref"])
        node["failure"] = "pending"

    def _drain(self):
        from ouroboros import observability as obs
        from ouroboros.task_custody import PublicationClosed

        held = None  # (member, node, data): one member, for the carriers that name it: they sort adjacently
        while self.queue or self.sweep or self.next_sweep or self.after_packed:
            _check_open()  # before each node, as when this loop ran over the queue alone; an empty drain asks nothing
            node, position = self._next_node()  # never None while the loop's condition holds
            member = (node["kind"], position) if position else None
            try:
                if held and held[0] == member and _vouches(held[1], held[2], node):
                    data = held[2]
                else:  # any other claim is checked by its own read, as if no carrier came before it
                    data, _source = self._read_source(node)
                    held = (member, node, data) if member is not None else None
                    if node["kind"] == "blob" and node["carrier"] == "response_ref" and node["ref"]["kind"] == "json":
                        # Under the root that physically held these bytes (``_read_source`` names the root it tried).
                        packs.remember_part(pathlib.Path(*data[1].parts[:-3]), node["ref"]["sha256"], data[0])
            except packs.EvidenceUnavailable as exc:
                self._owe(node, exc)  # where the bytes lie cannot be learned now: never an unavailable source
                continue
            except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, EOFError, zlib.error) as exc:
                if isinstance(exc, sqlite3.Error) and store.busy(exc):
                    self._owe(node, exc)  # a call container held past its timeout: read again later
                    continue
                reason = obs._task_source_failure_reason(exc) if node["kind"] == "source" else obs._promotion_source_error(exc).reason
                obs._append_promotion_fact(self.state["unavailable_refs"],
                    obs._promotion_fact({**node["ref"], "owner_task_id": node["task_id"],
                                         "source_error_type": "zlib.error" if isinstance(exc, zlib.error) else type(exc).__name__}, reason))
                node["result"] = obs._typed_unavailable_ref(node["ref"], reason)
                node["failure"] = "unavailable"
                continue
            try:
                self.current_node = node
                node["result"] = getattr(self, "_" + node["kind"])(node, data)
            except PublicationClosed:
                raise
            except Exception as exc:
                self._owe(node, exc)
            finally:
                self.current_node = None
                del data  # beyond the scope's bounded parts and one adjacent member, no raw/decoded payload cache

    def inventory(self, task_id):
        from ouroboros import observability as obs

        directory = obs.call_manifest_directory(self.child, task_id)
        if self.child.resolve() == self.parent.resolve():
            self.state["call_inventory_preserved"] = True
            return

        def failed(path, exc):
            fact = {"kind": "call_inventory", "path": str(path), "reason": f"{type(exc).__name__}: {exc}"}
            if isinstance(exc, InvalidRetainedSource):
                fact.update(exc.retry_facts())
            obs._append_promotion_fact(self.state["pending_refs"], fact)

        before, after, inventory_ok = None, None, True
        try:
            if directory.resolve() != obs.call_manifest_directory(self.child.resolve(), task_id):
                raise InvalidRetainedSource("linked call inventory source")
            before = obs.call_inventory_mtime(directory)
            paths = sorted(path for path in directory.iterdir() if path.suffix == ".json") if before is not None else ()
        except (OSError, ValueError) as exc:
            failed(directory, exc)
            paths, inventory_ok = (), False
        for path in paths:
            _check_open()
            try:
                ref = _inventory_manifest(directory, path, task_id)
            except (OSError, ValueError) as exc:
                inventory_ok = False
                failed(path, exc)
                continue
            if ref is not None:
                self.reference(ref, task_id)
        self.drain()
        try:
            after = obs.call_inventory_mtime(directory)
        except OSError as exc:
            failed(directory, exc)
            inventory_ok = False
        remaining = [key for key, node in self.nodes.items() if node["kind"] == "manifest"
                     and node["task_id"] == task_id and pathlib.Path(node["ref"]["path"]).parent == directory]
        seen, complete, unavailable = set(), inventory_ok and before == after, False
        while remaining:
            _check_open()
            key = remaining.pop()
            if key in seen:
                continue
            seen.add(key)
            node = self.nodes[key]
            complete = complete and not node.get("failure")
            unavailable = unavailable or node.get("failure") == "unavailable"
            remaining.extend(node["dependencies"])
        self.state["call_inventory_preserved"] = complete
        self.state["call_inventory_mtime_ns"] = after
        if not complete:
            reason = ("call_inventory_changed" if before != after else "call_inventory_unreadable" if not inventory_ok
                      else "call_inventory_unavailable" if unavailable else "call_inventory_pending")
            obs._append_promotion_fact(self.state["pending_refs"],
                {"kind": "history_retention_deferred", "path": str(self.child), "reason": reason})
            self.state["status"] = "incomplete"


@contextmanager
def retention_walk(parent, child, state):
    current = active_walk()
    if current is not None:
        yield current
        return
    from ouroboros import observability as obs

    memo = obs._PROMOTION_MEMO.get()
    key = ("retention_walk", str(parent), str(child), id(state))
    walk = memo.get(key) if memo is not None else None
    if walk is None:
        walk = RetentionWalk(parent, child, state)
        if memo is not None:
            memo[key] = walk
    token = _WALK.set(walk)
    try:
        yield walk
    finally:
        _WALK.reset(token)


def retain_tree(value: Any, parent, child, task_id, state, *, carrier="metadata"):
    from ouroboros import observability as obs

    with retention_walk(parent, child, state) as walk:
        obs._rewrite_child_ref_tree(value, parent, child, task_id, state, carrier=carrier)
        walk.drain()
        return obs._rewrite_child_ref_tree(value, parent, child, task_id, state, carrier=carrier)
