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
import json
import os
import pathlib
import shutil
import sqlite3
import uuid
import zlib
from contextlib import ExitStack, contextmanager, suppress
from functools import partial
from typing import Any

from ouroboros import call_cards, evidence_packs as packs, store
from ouroboros.evidence_part_cache import LegacyWholeRead, PackedPartReplay, PackedReadOrder, may_have_packs
from ouroboros.utils import file_identity

_WALK = contextvars.ContextVar("immutable_source_retention", default=None)
_RECORD_CARRIERS = ("response_ref", "shared_part")
_VERSION_BATCH, _VERSION_BATCH_BYTES = 128, 16 << 20  # card versions one transaction keeps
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
    from ouroboros.confined_files import confined_directory, physical_path, real_directory, root_spellings
    from ouroboros.task_custody import child_layout_owner, recorded_execution_drive
    from ouroboros.task_store import read_document

    try:
        spellings = root_spellings(canonical)  # a configured child keeps its layout checks
        canonical, child = spellings[0], physical_path(spellings, child)
        try:
            parts = child.relative_to(canonical).parts
        except ValueError:
            return False
        if not (owner := child_layout_owner(parts)):
            return False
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
    """Validate who owns this entry before queuing its closure: its ref and bytes. Never infer from the folder or coerce ids."""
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
            return None, b""
        raise InvalidRetainedSource("call inventory identity does not match its address", observed=(path, info))
    return {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "call_id": call}, raw


def _within_observability(root, path, *, strict=True):
    resolved = path.resolve(strict=strict)
    if not resolved.is_relative_to((root / "observability").resolve()):
        raise ValueError("observability ref points outside its drive")
    return resolved


def _spliceable(source):
    """A SQLite splice sees a direct row or taskless bytes, never a scoped sidecar or a nested view row."""
    _, path, skeleton, taskless = source
    return taskless or (path is not None and path.suffix == ".sqlite" and skeleton is None)


def read_taskless_blob(root, child, ref, task, *, part="", whole=None, best_effort=False):
    """Prove legacy reach through a fresh selection; never use a private row or a child-gzip refill."""
    from ouroboros.task_custody import PublicationClosed

    source = []
    try:
        with store.acquisition_budget(0):
            raw = packs.blob_bytes(root, ref, _retention_child=child, _source_out=source, _replay_task=task,
                                   _part=part, _read_whole=whole.reselect if whole else None)
        return raw, source[0]
    except (FileNotFoundError, ValueError, gzip.BadGzipFile, EOFError, zlib.error):
        return None
    except (OSError, sqlite3.Error, store.StoreBusy) as exc:
        if not best_effort or isinstance(exc, PublicationClosed):
            raise
        return None


class RetentionWalk:
    """One operation's compact, role/owner/destination-bound reference work."""

    def __init__(self, parent, child, state):
        self.parent, self.child, self.state = pathlib.Path(parent), pathlib.Path(child), state
        self.nodes: dict[tuple, dict] = {}
        self.discovering = False
        self.current_node = None
        # A verified PARENT read per (digest, kind, lookup scope). Neither a hint nor a child refill proves it.
        self.parent_proven: dict[tuple[str, str, str], tuple[pathlib.Path | None, bool]] = {}
        self.versions: set[tuple[str, str]] = set()  # (digest, task) of the card versions the parent gave back
        self.order = PackedReadOrder()
        self._packed_replay = None  # witnesses, not decoded bytes, survive a second drain of this walk

    @staticmethod
    def _pack_identity(node):
        task, ref = node["task_id"], node["ref"]
        if node["kind"] == "source":
            return {"task_id": task, "rel_path": ref["path"]}
        return {"task_id": task, "sha256": ref["sha256"], "kind": ref["kind"]}

    def _position(self, node, *, _container_hints=None):
        """The ``(pack, offset)`` this node decodes first, ``()`` when a loose copy answers. The parent is asked first:
        a member it packed is decoded by the destination's proof even when the read takes a loose copy beside the
        producer. Only an ordering hint: ``_read_source`` still resolves and verifies. A root that cannot answer now
        (``read_position`` never waits for a catalog) leaves the question to the next one; when none answers, the node
        keeps its queue order."""
        from ouroboros.task_custody import PublicationClosed

        try:
            identity = self._pack_identity(node)
        except (KeyError, TypeError):
            return ()
        for root in dict.fromkeys((self.parent, self.child)):
            try:
                position = packs.read_position(root, **identity, _container_hints=_container_hints)
            except PublicationClosed:
                raise
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if position is not None:
                return position
        return ()

    def reference(self, ref, task_id, carrier="metadata", *, first=False):
        from ouroboros import observability as obs

        _check_open()
        kind = "source" if obs._is_task_source_ref(ref) else "blob" if obs._is_blob_ref(ref) else "manifest"
        if kind == "manifest":
            carrier = "metadata"  # Its verified call_type owns payload provenance.
        key = (str(self.parent), str(self.child), str(task_id), carrier, kind, str(ref.get("path")),
               str(ref.get("sha256")), str(ref.get("call_id")), str(ref.get("size")), str(ref.get("task_id") or ""))
        node = self.nodes.get(key)
        if node is None:
            node = {"ref": dict(ref), "task_id": task_id, "carrier": carrier, "kind": kind,
                    "key": key, "dependencies": set()}
            self.nodes[key] = node
            self.order.enqueue(node, first=first)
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
        from ouroboros.task_custody import PublicationClosed

        ref, task = node["ref"], node["task_id"]
        if node["kind"] == "blob":
            part = "record" if node["carrier"] in _RECORD_CARRIERS else ""
            whole = (LegacyWholeRead(packs.member_bytes)
                     if not ref.get("task_id") or node["carrier"] == "shared_part" else None)
            source = []
            try:
                raw = packs.blob_bytes(self.parent, ref, task_id=task, _retention_child=self.child, _source_out=source,
                                       _part=part, _read_whole=whole.capture if whole else None)
            except FileNotFoundError:
                # Keep invalid-scope as a repair fact for an unanswerable locator. Never read that path here.
                with suppress(FileNotFoundError):
                    obs._blob_ref_path(self.parent, ref)
                raise
            placement, = source
            return (raw, placement[1], placement, whole), placement[0]

        failures = []
        for root in dict.fromkeys((self.parent, self.child)):
            try:
                if node["kind"] == "source":
                    # The byte reader owns identity (kind, root, placement, size, sha256);
                    # a carrier's ``read`` is presentation for the model, never checked here.
                    return artifacts.read_actor_source_bytes(root, task, ref), root
                return obs.read_call_manifest_ref(root, ref, task_id=task, with_raw=True), root
            except PublicationClosed:
                raise
            except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, EOFError, zlib.error) as exc:
                failures.append(exc)

        transient = next((error for error in failures if isinstance(error, OSError)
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

    def _store_child_packed_part(self, task, ref, raw, whole):
        """Keep a task's own pack part private unless a write refusal and fresh taskless proof permit loose."""
        from ouroboros import observability as obs, task_source_store as tss
        from ouroboros.task_custody import PublicationClosed

        bodies = {obs.call_body_name(ref["sha256"], ref["kind"]): raw}
        try:
            return obs._store_bodies(self.parent, task, bodies, container_only=True)
        except (OSError, sqlite3.Error, tss.SourceContainerError) as exc:
            if isinstance(exc, PublicationClosed):
                raise
            _check_open()
            shared = read_taskless_blob(self.child, self.child, {**ref, "path": "", "task_id": ""}, task,
                                        whole=whole, best_effort=True)
            if shared is None or not shared[1][3] or shared[0] != raw:
                raise
            return obs._store_bodies(self.parent, "", bodies)

    def _blob(self, node, data):
        from ouroboros import observability as obs
        from ouroboros.shared_values import token_digests
        from ouroboros.task_custody import PublicationClosed

        raw, _, placement, whole = data
        origin, source, skeleton, taskless = placement
        ref, task, carrier = node["ref"], node["task_id"], node["carrier"]
        digest, kind = ref["sha256"], ref["kind"]
        tag = ref.get("task_id")
        part = "record" if carrier in _RECORD_CARRIERS else ""
        if kind == "json" and not part:
            self._discover(json.loads(raw.decode("utf-8")), task, carrier)
        _check_open()
        legacy_key = (digest, kind, "")
        if not tag and not taskless and legacy_key not in self.parent_proven:
            # Keep the captured scope when an independent legacy placement still answers. Unknown stays owed.
            if legacy := read_taskless_blob(self.parent, self.child, ref, task, whole=whole, part=part):
                raw, placement = legacy
                origin, source, skeleton, taskless = placement
        read_task = "" if not tag and (taskless or legacy_key in self.parent_proven) else task
        key = (digest, kind, read_task)
        if origin == self.parent:
            self._prove_parent(key, placement)
        canonical = self.parent / "observability" / "blobs" / f"{obs.call_body_name(digest, kind)}.gz"
        owner = obs._call_task(read_task)
        # Restore the usual call-body fallback for a matching tag, including direct producer parts. A legacy
        # scoped read or an unspliceable declared part cannot create a new taskless copy on write refusal.
        container_only = not taskless and (not owner or tag != owner
                                           or (carrier == "shared_part" and not _spliceable(placement)))
        in_rows = not taskless and (container_only or source is None or source.suffix == ".sqlite")
        legacy_view = not container_only and source is not None and source.name.endswith(packs.SHARED_PLACEMENT_SUFFIX)
        used_loose = True

        def read_parent(*, probe=False):
            source_out = []
            try:
                with store.acquisition_budget(0):
                    verified = packs.blob_bytes(self.parent, {**ref, "path": ""}, task_id=read_task,
                        _retention_child=self.parent, _source_out=source_out, _replay_task=task, _part=part)
                if verified != raw:
                    raise OSError("retained blob destination failed verification")
            except (OSError, sqlite3.Error, ValueError, EOFError, zlib.error) as exc:
                if not probe or isinstance(exc, PublicationClosed):
                    raise
                return False
            self._prove_parent(key, source_out[0])
            return True

        if key not in self.parent_proven and not read_parent(probe=True):
            if legacy_view:
                skeleton = self._read_loose_skeleton(origin, source, raw, read_task, task)
                if skeleton is None:
                    source, in_rows = None, bool(owner)  # keep the verified whole in its read scope
            carried = skeleton is not None and self._carry_parts(skeleton, read_task, rows=in_rows,
                source_root=origin, replay_task=task, tagged=bool(owner and tag == owner))
            if not (carried and legacy_view and read_parent(probe=True)):
                if in_rows:
                    # A container view stays a skeleton with verified parts unless the loose writer can reuse a whole.
                    _check_open()
                    if (carrier == "shared_part" and container_only and owner and owner == tag
                            and source is None and origin == self.child):
                        _, used_loose, _ = self._store_child_packed_part(read_task, ref, raw, whole)
                    else:
                        views = () if skeleton is None else ((digest, kind, len(raw), frozenset(token_digests(skeleton))),)
                        name = obs.call_body_name(digest, kind, shared=skeleton is not None)
                        _, used_loose, _ = obs._store_bodies(self.parent, read_task,
                            {name: raw if skeleton is None else skeleton}, views=views, container_only=container_only)
                else:
                    target = canonical if skeleton is None else packs.shared_placement_path(self.parent, digest)
                    self._carry_loose(target, source, origin, raw if skeleton is None else skeleton)
                try:
                    read_parent()  # mandatory after writing; never borrow the producer's root here
                except packs.EvidenceCorrupt as exc:
                    if not read_task or packs.evidence_read_contended(exc):
                        raise
                    # An equal SQLite row can preserve a damaged piece. Only an independently readable downgrade
                    # export may be published loose; a private read alone cannot create a shared placement.
                    exported = read_taskless_blob(self.child, self.child, {**ref, "path": "", "task_id": ""}, task)
                    if exported is None or exported[0] != raw or (backup := exported[1][1]) is None:
                        raise
                    backup = None if backup.name.endswith(packs.SHARED_PLACEMENT_SUFFIX) else backup
                    self._carry_loose(canonical, backup, self.child, raw)
                    used_loose = True
                    read_parent()
        self.state["promoted_ref_count"] += 1
        path, _ = self.parent_proven[key]
        compressed_size = path.stat().st_size if used_loose and path is not None and path.suffix == ".gz" else 0
        scoped = in_rows or (path is not None and (path.suffix == ".sqlite" or
                                                  path.name.endswith(packs.SHARED_PLACEMENT_SUFFIX)))
        return {**ref, "path": str(canonical), "compressed_size": compressed_size,
                **({"task_id": read_task} if scoped and owner else {})}

    def _prove_parent(self, key, source, *, refilled=False):
        _, path, _, taskless = source
        spliceable = _spliceable(source)
        if not refilled and (key[2] or taskless):
            self.parent_proven[key] = (path, spliceable)
            if taskless:
                self.parent_proven[(*key[:2], "")] = (path, True)
        return spliceable

    def _read_loose_skeleton(self, root, source, raw, task, replay_task):
        """Check the reopened legacy representation in its own scope before moving any referenced part."""
        from ouroboros.shared_values import splice_chunks
        from ouroboros.task_custody import PublicationClosed

        try:
            _check_open()
            part = packs.shared_part_reader(root, task_id=task, _confine_loose=True, _replay_task=replay_task)
            skeleton = packs.read_loose_gzip(_within_observability(root, source))
            if splice_chunks((skeleton,), part, limit=len(raw)) == raw:
                return skeleton
        except (OSError, sqlite3.Error, ValueError, EOFError, zlib.error) as exc:
            if isinstance(exc, PublicationClosed):
                raise
        return None  # The optional representation failed. Keep the already verified whole.

    def _carry_loose(self, target, source, origin, raw):
        from ouroboros import observability as obs
        from ouroboros.utils import replace_atomic

        _within_observability(self.parent, target.parent, strict=False)
        _check_open()
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.tmp.{uuid.uuid4().hex}")
        try:
            if source is not None:
                source = _within_observability(origin, source)
                try:
                    os.link(source, temporary)
                except OSError:
                    shutil.copyfile(source, temporary)
                offset, exact = 0, memoryview(raw)
                with gzip.open(temporary, "rb") as stream:
                    while chunk := stream.read(1 << 20):
                        _check_open()
                        if chunk != exact[offset:offset + len(chunk)]:
                            raise OSError("retained blob source changed during copy")
                        offset += len(chunk)
                if offset != len(exact):
                    raise OSError("retained blob source changed during copy")
            else:  # An XZ member has no loose inode to link, even if that name already holds corrupt bytes.
                with gzip.open(temporary, "wb", compresslevel=1) as stream:
                    stream.write(raw)
            _check_open()
            obs._chmod_private(temporary)
            replace_atomic(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)

    def _carry_parts(self, skeleton, task, *, rows=False, source_root=None, replay_task=None, tagged=False) -> int:
        """Carry a view's parts before its skeleton, also when no manifest declared them."""
        from ouroboros import observability as obs
        from ouroboros.shared_values import token_digests
        from ouroboros.task_custody import PublicationClosed

        carried = 0
        source_root = self.child if source_root is None else source_root
        for digest in token_digests(skeleton):
            _check_open()
            key = (digest, "json", task)
            proof = self.parent_proven.get(key)
            if (*key[:2], "") in self.parent_proven or proof is not None and (not rows or proof[1]):
                continue
            part = {"sha256": digest, "kind": "json", "encoding": "gzip"}
            source, refilled = [], []
            whole = None
            # A SQLite view cannot splice from an own sidecar. Reach the index first, only retry for an own-only copy.
            for allow_own in ((False, True) if rows else (True,)):
                try:
                    with store.acquisition_budget(0):
                        raw = packs.blob_bytes(self.parent, part, task_id=task, _part="carry", _witness_reused=refilled,
                                               _retention_child=self.parent, _source_out=source, _replay_task=replay_task,
                                               _allow_own=allow_own)
                except PublicationClosed:
                    raise
                except (OSError, sqlite3.Error, ValueError, EOFError, zlib.error, store.StoreBusy):
                    continue
                break
            if not source:
                if tagged and source_root == self.child:
                    whole = LegacyWholeRead(packs.member_bytes)
                raw = packs.blob_bytes(source_root, part, task_id=task, _retention_child=source_root,
                                      _source_out=source, _replay_task=replay_task,
                                      _read_whole=whole.capture if whole else None)
                _, path, _, taskless = source[0]
                private = path is None and not taskless
            else:
                if self._prove_parent(key, source[0], refilled=bool(refilled)) or not rows:
                    continue
                # A nested view is not a direct row. Check independent reach once before copying it privately.
                if source[0][1] is not None and (legacy := read_taskless_blob(
                        self.parent, self.parent, part, replay_task or task, part="record", best_effort=True)):
                    self._prove_parent(key, legacy[1])
                    continue
                private, taskless = True, False
            _check_open()
            if private and whole is not None:
                self._store_child_packed_part(task, part, raw, whole)
            else:
                obs._store_bodies(self.parent, task if rows or not taskless else "", {obs.call_body_name(digest, "json"): raw},
                                  container_only=private)
            self.state["promoted_ref_count"] += 1
            carried += 1  # written, not proven: the skeleton's check reads it back
        return carried

    def _keep_versions(self, task, cards) -> None:
        """Keep each card's exact bytes as a version in the parent's call container of its task (``manifest_version_ref``;
        a loose file where the container refuses), all in one transaction, and read each back from the parent alone: the
        file it came from is replaced next, or goes with its drive."""
        from ouroboros import observability as obs

        fresh = {digest: raw for raw in cards if (digest := hashlib.sha256(raw).hexdigest(), task) not in self.versions}
        obs._store_bodies(self.parent, task, {obs.call_body_name(digest, "txt"): raw for digest, raw in fresh.items()})
        for digest, raw in fresh.items():
            if packs.blob_bytes(self.parent, manifest_version_ref(self.parent, digest), expected_kind="txt", task_id=task) != raw:
                raise ValueError("retained manifest identity changed")
            self.versions.add((digest, task))

    def _prime_versions(self, task, cards) -> None:
        """Many cards' versions in one transaction, ahead of the walk that would commit each alone. One that did not land
        here is written, or owed, at its card's own turn."""
        from ouroboros.task_custody import PublicationClosed

        try:
            self._keep_versions(task, cards)
        except PublicationClosed:
            raise
        except (OSError, sqlite3.Error, ValueError):
            pass

    def _displaced(self, task, target):
        """The card that lies at TARGET in the parent now, a file or moved (its task was folded before this history came),
        and its file's facts; ``None`` for none. Through no link: what lies behind one is not the parent's."""
        from ouroboros import observability as obs, task_source_store as tss
        from ouroboros.confined_files import open_regular_file

        if target.parent.resolve() != obs.call_manifest_directory(self.parent.resolve(), task):
            raise InvalidRetainedSource("linked call inventory destination", target.parent)
        info = None

        def look():
            nonlocal info
            handle, info = open_regular_file(target.parent, target.name)
            with handle:
                return handle.read()

        try:
            return call_cards.read(target, look=look), info
        except FileNotFoundError:
            return None, None
        except packs.EvidenceCorrupt:
            if store.is_sqlite_file(tss.call_container_path(self.parent, task)):
                raise  # the card this one displaces can lie there still: owed, as while the container is busy
            return None, None

    def _manifest(self, node, data):
        from ouroboros import observability as obs

        raw, manifest = data
        ref, task = node["ref"], node["task_id"]
        call = ref["call_id"]
        target = obs.call_manifest_path(self.parent, task, call)
        same_store = (self.parent / "observability").resolve() == (self.child / "observability").resolve()
        if same_store:
            _check_open()
            return {**ref, "path": str(target.resolve())}
        _check_open()
        previous, info = self._displaced(task, target)
        if previous is not None:
            try:
                previous_manifest = json.loads(previous)
            except (ValueError, RecursionError) as exc:
                raise InvalidRetainedSource("unreadable call inventory destination", target,
                                            observed=(target, info)) from exc
            if not isinstance(previous_manifest, dict) or (previous_manifest.get("task_id"),
                    previous_manifest.get("call_id")) != (task, call):
                raise InvalidRetainedSource("different or unproven call owns the destination", target,
                                            observed=(target, info))
        if hashlib.sha256(raw).hexdigest() != ref["sha256"]:
            raise ValueError("retained manifest identity changed")
        self._keep_versions(task, [raw])
        call_type = str(manifest.get("call_type") or "")
        carrier = ("call_request" if call_type.endswith("_request") else "call_response"
                   if call_type.endswith(("_response", "_error", "_review_collected")) else "metadata")
        projection = dict(manifest)
        # The parts go to the front: every queued manifest's parts land before any skeleton, which verifies through
        # them, also through the parts only an earlier call's manifest listed (call ids sort in no time order).
        for part in manifest.get("shared_parts") or []:
            if isinstance(part, dict) and part.get("sha256"):
                self.reference({**part, "path": str(self.child / "observability" / "blobs" /
                                                    f"{part['sha256']}.{part.get('kind') or 'json'}.gz")}, task, "shared_part",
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
            self._keep_versions(task, [previous])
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
        if self._packed_replay is None and self.order.pending:
            _check_open()
            with suppress(OSError):
                if packs.packs_dir(self.parent).is_dir():
                    self._packed_replay = PackedPartReplay(self.parent, self.child)
        if self.order.pending and self.order.swept_to:  # nested splices can move the decoder outside the sweep
            self.order.swept_to = packs.pack_reader_position(self.order.swept_to[0])
        with packs.part_cache_scope(packed_only=True, replay=self._packed_replay):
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
        def hints(loose):
            largest = self.order.largest_demand(packs.packs_dir(self.parent), _check_open)
            task = self._packed_replay.task if self._packed_replay is not None else ""
            proven = {(digest, kind) for digest, kind, owner in self.parent_proven if owner in (task, "")}
            yield from packs.loose_view_part_hints(self.parent, loose, proven,
                                                  demand=largest, identity=self._pack_identity, check_open=_check_open)

        self.order.reading_loose = self.order.hinted = False
        position_of = self._position if any(may_have_packs(packs.packs_dir(root)) for root in {self.parent, self.child}) else None
        while self.order.pending:
            _check_open()
            node, position = self.order.take(position_of, hints)
            if callable(node):
                held = None
                node()  # warm only; no promotion, discovery or failure fact
                continue
            member = (node["kind"], position) if position else None
            try:
                if held and held[0] == member and self.order.same_verified_member(held[1], held[2], node, packs.blob_ref_fields):
                    data = held[2]
                else:  # any other claim is checked by its own read, as if no carrier came before it
                    data, _source = self._read_source(node)
                    held = (member, node, data) if member is not None else None
            except PublicationClosed:
                raise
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
        cards = []
        for path in paths:
            _check_open()
            try:
                ref, raw = _inventory_manifest(directory, path, task_id)
            except (OSError, ValueError) as exc:
                inventory_ok = False
                failed(path, exc)
                continue
            if ref is not None:
                self.reference(ref, task_id)
                cards.append(raw)
                with suppress(OSError, ValueError):  # the card this one displaces; what refuses here is judged at its turn
                    previous, _ = self._displaced(task_id, obs.call_manifest_path(self.parent, task_id, ref["call_id"]))
                    cards += [previous] if previous is not None else []
                if len(cards) >= _VERSION_BATCH or sum(map(len, cards)) >= _VERSION_BATCH_BYTES:
                    self._prime_versions(task_id, cards)
                    cards = []
        self._prime_versions(task_id, cards)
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
    key = ("retention_walk", str(parent), str(child))
    walk = memo.get(key) if memo is not None else None
    if walk is None or walk.state is not state:
        # A changed publication basis creates new facts for the same pair. Don't keep its obsolete graph or
        # pack witnesses alive alongside the new walk in the surrounding copy/retry memo.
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
