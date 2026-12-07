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
from contextlib import contextmanager
from functools import partial
from typing import Any

from ouroboros import evidence_packs as packs, store
from ouroboros.utils import file_identity

_WALK = contextvars.ContextVar("immutable_source_retention", default=None)
# The maintenance job whose row keeps the promotion retry's durable observations (``RetentionMemo``).
MEMO_JOB = "child_ref_promotion"


class InvalidRetainedSource(ValueError):
    """A captured source whose own bytes fail a retention contract: unchanged bytes fail again.

    ``paths`` names the files the verdict also read (an attachment's placement). The
    retry memo watches them beside the source, so only a change reopens the walk;
    transient I/O and store contention keep their own, retryable exceptions.
    """

    def __init__(self, message: str, *paths: Any):
        super().__init__(message)
        self.paths = tuple(str(path) for path in paths if str(path or ""))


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
    from ouroboros.confined_files import physical_path, root_spellings
    from ouroboros.task_custody import child_drive_candidates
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

    try:
        spellings = root_spellings(canonical)
    except Exception as exc:
        _fail(pathlib.Path(canonical), exc)
        return []
    root, found, seen = spellings[0], [], set()
    for path in (root / "state" / "headless_tasks" / task_id / "data", root / "task_drives" / task_id):
        seen.add(path)
        try:
            if retained_child_root(canonical, path, task_id, strict=strict or gaps is not None):
                found.append(path)
        except Exception as exc:
            if _fail(path, exc):
                return found
    try:
        row = read_document(root, task_id) or {}
    except Exception as exc:
        _fail(root, exc)
        return found
    for candidate in child_drive_candidates(row):  # configured spelling, matching the retry proof
        path = physical_path(spellings, candidate)
        if path in seen:
            continue
        seen.add(path)
        try:
            if retained_child_root(canonical, path, task_id, strict=strict or gaps is not None, _canonical_row=row):
                found.append(path)
        except Exception as exc:
            if _fail(path, exc):
                return found
    return found


def read_retained_task_source(root, task_id, ref, *, anchor=None, admit_target=None):
    """Resolve retained execution or retry-predecessor bytes with the same verifier."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.saved_state_retirement import retired_message

    tried = []
    for source_root, owner in _source_locations(root, task_id, anchor=anchor):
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


def _source_locations(root, task_id, *, anchor=None):
    """Own sources first, then the reaper's exact, reciprocal retry links; no scan/copy."""
    from ouroboros.confined_files import physical_path, root_spellings
    from ouroboros.task_results import load_task_result, validate_task_id

    root, owner, seen = pathlib.Path(root), validate_task_id(task_id), set()
    start = (load_task_result(root, owner, strict=True) or {}) if anchor is None else {}
    canonical = pathlib.Path(anchor if anchor is not None else start.get("budget_drive_root") or root)
    # An anchor stays as configured for its row facts; one physical root is read once.
    spellings = root_spellings(anchor) if anchor is not None else ()
    while owner not in seen:
        seen.add(owner)
        if physical_path(spellings, root) != physical_path(spellings, canonical):
            yield root, owner
        yield canonical, owner
        yield from ((child, owner) for child in retained_task_roots(canonical, owner))
        row = load_task_result(canonical, owner, strict=True) or {}
        predecessor = row.get("timeout_retry_from")
        if not predecessor or row.get("original_task_id") != predecessor:
            return
        predecessor = validate_task_id(predecessor)
        previous = load_task_result(canonical, predecessor, strict=True) or {}
        if previous.get("retry_task_id") != owner:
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


def retained_actor_source_read_target(root, task_id, relative, *, target_refused=None, defer_reads=None, materialize: bool = True):
    """Placement alias, not write authority. With a deferred-read map or ``materialize=False``, verify without extracting."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.saved_state_retirement import retired_message
    from ouroboros.task_source_views import verify_virtual_retained_handle

    digest = source_handle_digest(relative)
    if not digest:
        return None
    retired = None
    for source_root, owner in _source_locations(root, task_id):
        path = task_artifact_dir_path(source_root, owner, create=False) / relative
        target = path.resolve(strict=False)
        if target_refused is not None and target_refused(target):
            return target  # let the file-admission owner publish the refusal; no materialization
        loose = path.exists() or path.is_symlink()
        if defer_reads is not None and (loose or packs.has_packed_handle(source_root, owner, relative)):
            defer_reads.setdefault(target, {}).setdefault(
                digest, partial(_verify_retained_handle, source_root, owner, relative, digest, path, restore=not loose, exact=target))
            return target
        if defer_reads is None and not loose and not materialize:
            if (v_target := verify_virtual_retained_handle(source_root, owner, relative, digest, target)) is not None:
                return v_target
        elif defer_reads is None and (loose or packs.materialize_handle(source_root, owner, relative) is not None):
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


def _plain(value):
    return json.loads(json.dumps(value, default=str))


class RetentionMemo:
    """The promotion retry's durable observations, one ``maintenance_jobs`` row of PARENT's store:
    per task the basis a deterministic refusal was observed with (``observed``) and the problem
    fact last logged (``logged``). They confer no completeness or GC authority and hold no
    decoded source bytes; only members of the current promotions set (PRESENT) are kept, and
    nothing is written while nothing changes, so a restart neither forgets nor rewalks them."""

    def __init__(self, parent, present):
        from ouroboros import maintenance_jobs

        self.parent = pathlib.Path(parent)
        self.present = {str(task_id) for task_id in present}
        row = maintenance_jobs.job(self.parent, MEMO_JOB) or {}
        self.observed = {key: value for key, value in (row.get("observed") or {}).items() if isinstance(value, dict)}
        self.logged = dict(row.get("logged") or {})

    def save(self):
        from ouroboros import maintenance_jobs

        maintenance_jobs.record(self.parent, MEMO_JOB,
                                observed={key: value for key, value in self.observed.items() if key in self.present},
                                logged={key: value for key, value in self.logged.items() if key in self.present})


def retention_memo(parent, present) -> RetentionMemo:
    return RetentionMemo(parent, present)


def forget_retention_retry(memo, task_id):
    if memo.observed.pop(str(task_id), None) is not None:
        memo.save()


def _result_facts(parent, child, task_id):
    """The two result rows' write signatures as observations (the role their files' stats played)."""
    from ouroboros.task_store import signature

    facts = []
    for root in (parent, child):
        try:
            facts.append((f"task:{task_id}@{root}", signature(root, task_id) or ("FileNotFoundError",)))
        except Exception as exc:
            facts.append((f"task:{task_id}@{root}", (type(exc).__name__,)))
    return tuple(facts)


def _path_fact(path):
    """Cheap repair evidence includes in-place writes, not only directory changes."""
    try:
        stat = path.lstat()
        return ("empty_wal",) if path.name.endswith("-wal") and stat.st_size == 0 else (*file_identity(stat), stat.st_mode)
    except OSError as exc:
        return ("empty_wal",) if path.name.endswith("-wal") and isinstance(exc, FileNotFoundError) else (type(exc).__name__, exc.errno)


def _unavailable_basis(parent, child, task_id, result):
    """Observe only the task records, inventory and failed exact source candidates.

    The healthy graph is not reread. Repair of any failed candidate reopens the
    real traversal, including blob repair without a manifest-directory change.
    A source whose own bytes fail a retention contract (``invalid_source``) is
    watched with the files its verdict read. Destination/write failures, transient
    reads and contention deliberately have no negative observation.
    """
    import re

    parent, child = pathlib.Path(parent), pathlib.Path(child)
    promotion = result.get("child_ref_promotion") or {}
    unavailable, pending = promotion.get("unavailable_refs") or [], promotion.get("pending_refs") or []
    if not pending:
        return None
    watched = {child / "observability" / "calls" / task_id}
    for row in pending:
        if not isinstance(row, dict):
            return None
        if row.get("kind") == "history_retention_deferred" and row.get("reason") == "call_inventory_unavailable":
            if not unavailable:
                return None
        elif row.get("kind") == "task_artifact" and row.get("failure_kind") == "immutable_identity_mismatch":
            for key in ("source_path", "destination_path", "canonical_path"):
                if not row.get(key) or not pathlib.Path(row[key]).is_absolute():
                    return None
                watched.add(pathlib.Path(row[key]))
            if (not row.get("failed_path") or not row.get("failed_stamp")
                    or _path_fact(pathlib.Path(row["failed_path"]))[:5] != tuple(row["failed_stamp"])):
                return None  # Repair between the failed read and this observation must retry.
        elif row.get("failure_kind") == "invalid_source":
            paths = [row.get("path"), *(row.get("watched_paths") or [])]
            if not all(isinstance(path, str) and pathlib.Path(path).is_absolute() for path in paths):
                return None
            watched.update(pathlib.Path(path) for path in paths)
        elif row.get("kind") == "history_retention_deferred" and row.get("reason") == "call_inventory_pending":
            if not any(isinstance(other, dict) and other.get("failure_kind") == "invalid_source" for other in pending):
                return None  # Pending only behind a remembered deterministic failure.
        else:
            return None  # Transient read/write failures must remain retryable.
    for ref in unavailable:
        if not isinstance(ref, dict) or not ref.get("path"):
            return None  # An unaddressed failure cannot supply repair evidence.
        if (ref.get("reason") == "source_unreadable" and ref.get("source_error_type") not in
                {"BadGzipFile", "EOFError", "JSONDecodeError", "UnicodeDecodeError", "ValueError", "zlib.error"}):
            return None  # Transient read I/O can recover without changing the file.
        owner = str(ref.get("owner_task_id") or task_id)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", owner):
            return None
        digest, kind = str(ref.get("sha256") or ""), str(ref.get("kind") or "")
        if kind == "task_source":
            locator = pathlib.PurePosixPath(str(ref["path"]))
            if locator.is_absolute() or ".." in locator.parts:
                return None
            watched.update(t for r in (parent, child) for t in (r / "task_results" / "artifacts" / owner / str(locator), r / "task_results" / "artifacts" / owner / "source_handles" / "sources.sqlite", r / "task_results" / "artifacts" / owner / "source_handles" / "sources.sqlite-wal"))
        elif re.fullmatch(r"[0-9a-f]{64}", digest) and kind in {"json", "txt", "bin"}:
            watched.update(root / "observability" / "blobs" / f"{digest}.{kind}.gz" for root in (parent, child))
        elif ref.get("call_id") and re.fullmatch(r"[A-Za-z0-9_.-]+", str(ref["call_id"])):
            watched.update(root / "observability" / "calls" / owner / f"{ref['call_id']}.json" for root in (parent, child))
            if re.fullmatch(r"[0-9a-f]{64}", digest):
                watched.update(pathlib.Path(manifest_version_ref(root, digest)["path"]) for root in (parent, child))
        else:
            return None
        original = pathlib.Path(str(ref["path"]))
        if original.is_absolute() and any(original.is_relative_to(root) for root in (parent, child)):
            watched.add(original)  # Never probe an arbitrary outside locator.
    # A repair can rewrite an existing call's refs without changing its directory.
    # Reuse file observations, never the directory timestamp as proof of its contents.
    try:
        for root in (parent, child):
            directory = root / "observability" / "calls" / task_id
            watched.add(directory)
            watched.update(directory.glob("*.json"))
        facts = tuple((str(path), _path_fact(path)) for path in sorted(watched)) + _result_facts(parent, child, task_id)
    except OSError:
        return None
    if any(isinstance(fact[0], str) and fact[0] not in {"FileNotFoundError", "NotADirectoryError", "empty_wal"}
           for _path, fact in facts):
        return None
    return (json.dumps((pending, unavailable), sort_keys=True, default=str), facts)


def unchanged_unavailable_retry(memo, child, task_id) -> bool:
    """True only while the watched files and both result rows are what the remembered
    deterministic refusal was observed with, under the same body; nothing is decoded here.
    A changed file, row, child placement or release retries."""
    entry = memo.observed.get(str(task_id))
    if not entry or entry.get("epoch") != memo_epoch() or entry.get("child") != str(pathlib.Path(child).resolve()):
        return False
    facts = [[path, _path_fact(pathlib.Path(path))] for path, _fact in entry.get("facts") or ()
             if not str(path).startswith("task:")]
    return _plain([*facts, *_result_facts(memo.parent, child, task_id)]) == entry.get("facts")


def remember_unavailable_retry(memo, child, task_id, result):
    """Remember a deterministic refusal by its basis (``_unavailable_basis``), or forget one."""
    from ouroboros.task_store import signature

    basis = _unavailable_basis(memo.parent, child, task_id, result)
    if basis is None:
        forget_retention_retry(memo, task_id)
        return
    memo.observed[str(task_id)] = {
        "child": str(pathlib.Path(child).resolve()), "epoch": memo_epoch(), "facts": _plain(basis[1]),
        "signature": _plain(signature(memo.parent, task_id)), "fact": _retention_fingerprint(task_id, result)}
    memo.save()


def retention_logged(memo, task_id) -> bool:
    """Whether the problem fact of the remembered refusal was logged (a failed append retries)."""
    entry = memo.observed.get(str(task_id)) or {}
    return bool(entry.get("fact")) and memo.logged.get(str(task_id)) == entry.get("fact")


def _retention_fact(task_id, result):
    from ouroboros.history_retention import retention_diagnostics, retention_summary

    return {"type": "history_retention", "task_id": task_id, **retention_summary(result),
            "diagnostics": retention_diagnostics(result),
            **{key: result[key] for key in ("chat_id", "project_id", "parent_task_id", "root_task_id") if key in result}}


def _retention_fingerprint(task_id, result) -> str:
    raw = json.dumps(_retention_fact(task_id, result), ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def log_retention_change(parent, task_id, result, *, memo, stop=None):
    """Append the task's ``history_retention`` problem fact once per distinct fact (durable dedupe)."""
    from ouroboros.task_custody import PublicationClosed, fence_publication, publication_fence
    from ouroboros.utils import append_jsonl, utc_now_iso

    fingerprint = _retention_fingerprint(task_id, result)
    if memo.logged.get(str(task_id)) == fingerprint:
        return
    try:
        with publication_fence(stop):
            fence_publication()
            if append_jsonl(pathlib.Path(parent) / "logs" / "events.jsonl",
                            {"ts": utc_now_iso(), **_retention_fact(task_id, result)}):
                memo.logged[str(task_id)] = fingerprint
                memo.save()
    except PublicationClosed:
        raise
    except OSError:
        pass  # A failed diagnostic append is attempted again; custody stays in the result.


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
    def _blob_place(root, ref):
        """Where ``root`` answers for a blob: ``(path, True)`` for its loose copy (else the exact locator inside a
        retained root) or a view's skeleton placement, ``(path, False)`` for the address only its packs can answer."""
        from ouroboros import observability as obs

        try:  # this root's loose copy, else the exact locator inside a retained root
            return obs._blob_ref_path(root, ref), True
        except FileNotFoundError:  # nothing loose: a view's skeleton placement, else a pack member
            placement = packs.shared_placement_path(root, ref["sha256"])
            if ref["kind"] == "json" and placement.is_file():
                return placement, True  # promoted as the placement; its parts travel through the manifest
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
                places.append((root, *self._blob_place(root, ref)))
            except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, EOFError, zlib.error) as exc:
                failures.append(exc)
        for root, path, _loose in sorted(places, key=lambda place: not place[2]):
            try:
                return (packs.blob_bytes(pathlib.Path(*path.parts[:-3]), {**ref, "path": ""}, task_id=task), path), root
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
        except OSError:
            if rel.parts[1] == "context_checkpoints":
                from ouroboros.task_source_views import verify_parent_source_race
                if not verify_parent_source_race(self.parent, task, ref, raw):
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
        target = self.parent / "observability" / "blobs" / source_path.name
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
                except (OSError, ValueError, EOFError, zlib.error):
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
                except (OSError, ValueError, EOFError, zlib.error):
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

        if source_path.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            verified = held()
            if placement and not verified and self._carry_parts(source_path, task):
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

    def _carry_parts(self, placement_path, task) -> int:
        """A view's parts into the parent before its skeleton placement, counting the parts written. A call
        manifest queues them first; a view referenced from anywhere else (a trace, a usage fact) brings them here."""
        from ouroboros import observability as obs
        from ouroboros.shared_values import token_digests

        carried = 0
        for digest in token_digests(packs.read_loose_gzip(placement_path)):
            if (digest, "json") in self.parent_proven:
                continue
            part = {"sha256": digest, "kind": "json", "encoding": "gzip"}
            try:
                with store.acquisition_budget(0):  # a probe never waits: what it cannot prove now is carried
                    packs.blob_bytes(self.parent, part, expected_kind="json", task_id=task)
                self.parent_proven.add((digest, "json"))
                continue  # the parent already holds it
            except (OSError, ValueError, EOFError, zlib.error):
                pass
            _check_open()
            obs.write_blob_bytes(self.parent, packs.blob_bytes(self.child, part, expected_kind="json", task_id=task))
            self.state["promoted_ref_count"] += 1
            carried += 1  # written, not proven: the skeleton's check reads it back
        return carried

    def _manifest(self, node, data):
        from ouroboros import observability as obs

        raw, manifest = data
        ref, task = node["ref"], node["task_id"]
        target = self.parent / "observability" / "calls" / task / f"{ref['call_id']}.json"
        same_store = (self.parent / "observability").resolve() == (self.child / "observability").resolve()
        if same_store:
            _check_open()
            return {**ref, "path": str(target.resolve())}
        _check_open()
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
        if target.exists():
            previous = target.read_bytes()
            obs.write_blob(self.parent, previous.decode("utf-8"), kind="txt")
            previous_manifest = json.loads(previous)
            if not previous_manifest.get("promoted_call_manifest"):
                # An imported version must not hide a native seal from the
                # monetary auditor. Its exact version is already held in CAS.
                return {**ref, "path": str(target)}
            if previous_manifest == projection:
                self.state["promoted_ref_count"] += 1
                return {"path": str(target), "call_id": ref["call_id"],
                        "sha256": hashlib.sha256(previous).hexdigest()}
        _check_open()
        result = obs.write_call_manifest(self.parent, task_id=task, call_id=ref["call_id"], manifest=projection)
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
            # Deterministic: remembered by basis until a watched file changes.
            fact.update(failure_kind="invalid_source", watched_paths=sorted(set(exc.paths)))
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
            except (OSError, ValueError, TypeError, KeyError, EOFError, zlib.error) as exc:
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

        directory = self.child / "observability" / "calls" / task_id
        if directory.resolve() == (self.parent / "observability" / "calls" / task_id).resolve():
            self.state["call_inventory_preserved"] = True
            return
        before = directory.stat().st_mtime_ns if directory.is_dir() else None
        inventory_ok = True
        if directory.is_dir():
            for path in sorted(directory.glob("*.json")):
                _check_open()
                try:
                    if (path.is_symlink() or path.resolve().parent != directory.resolve()
                            or not path.resolve().is_relative_to((self.child / "observability").resolve())):
                        raise ValueError("physical call inventory source is outside its task store")
                    raw = path.read_bytes()
                except (OSError, ValueError) as exc:
                    inventory_ok = False
                    self.state["status"] = "incomplete"
                    obs._append_promotion_fact(self.state["pending_refs"], {
                        "kind": "call_inventory", "path": str(path), "reason": f"{type(exc).__name__}: {exc}"})
                    continue
                self.reference({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                                "call_id": path.stem}, task_id)
        self.drain()
        after = directory.stat().st_mtime_ns if directory.is_dir() else None
        remaining = [key for key, node in self.nodes.items() if node["kind"] == "manifest"
                     and pathlib.Path(node["ref"]["path"]).parent == directory]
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
        self.state["call_inventory_preserved"], self.state["call_inventory_mtime_ns"] = complete, after
        if not complete:
            reason = ("call_inventory_changed" if before != after else "call_inventory_unreadable" if not inventory_ok
                      else "call_inventory_unavailable" if unavailable else "call_inventory_pending")
            obs._append_promotion_fact(self.state["pending_refs"],
                {"kind": "history_retention_deferred", "path": str(self.child), "reason": reason})
            self.state["status"] = "incomplete"


@contextmanager
def retention_walk(parent, child, state):
    if (current := active_walk()) is not None:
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
