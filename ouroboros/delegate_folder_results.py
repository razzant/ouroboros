"""The results of an evidence-only investigation's folder copy: what comes home, what each gap is, which files become
the task's own and when the engine's copy may go.

A No-folder room's investigation works in a private copy of the folder its host prepared
(``delegate_directory.prepare_directory_execution``). Nothing applies its edits, so each file it creates or changes is
one of its results. After the run, its capture (``delegate_directory.capture_directory_result``) keeps those bytes;
from a remote engine's host only the results come home (``RemoteReturn``). Every file that does not come home is a
gap with its outcome:

- ``withheld``: it holds this installation's settings (``SecretScan``), so it is never kept here; final;
- ``kept_by_rule``: an env, cache, junk or dotenv name the patch rules leave on the host (``exclude_reason_by_name``,
  as a Git return's ``kept_by_rule``); final;
- ``unavailable``: the engine no longer holds it (HTTP 410); final;
- ``unreturned``: the engine holds it and it did not come (over the session's allowance, refused, unverifiable): a
  named debt in the host copy's record (``remote_returns.record_unreturned``) that keeps the engine's copy until the
  owner lets it go (``remote_returns.release``).

A listing that does not come home (refused, or holding this installation's settings, which is never kept here) names
no file: none of the copy's files or their bytes are known here, so the one debt is the copy's whole unlisted rest
(``remote_returns.UNLISTED``), never one file, and the owner's Let them go lets every file of that copy go with it
(a local copy's capture stays ``partial``: ``settled_gaps``). A later capture whose listing comes home settles it,
leaving only the files that capture still owes, and gives the remote session's card its receipt of what came home,
beside what still waits (``RemoteReturn.settle``); one whose listing the engine no longer holds (HTTP 410) ends every
debt of the copy, as nothing of it can come home any more.

The captured results then become the task's files once (``publish_results``), each under a name bound to its bytes
that no other file has and no file tool changes, at the one seam inline and background captures both pass before the
discard (``retain_investigation_evidence``), which goes ahead only when no debt waits (``before_discard``). After the
owner's Let them go, the reconcile sweep's ordinary collection discards the copy (``remote_retirement.disposal_owed``),
reading the published capture without hashing its files again (``published_capture``). A capture copy the owner
frees in Storage before its publication, whenever that Free settles, even while its bytes come home again
(``RemoteReturn._place``), is neither read nor placed again nor published (``released_copy``, ``_released``); a Free
of it still moving or uncertain holds the pass. Nothing here recaptures, changes the terminal record or runs a model
again.
"""

from __future__ import annotations

import errno
import json
import os
import posixpath
import shutil
import stat
import time
from hashlib import sha256

from ouroboros import delegate_custody as custody
from ouroboros.platform_file_rename import LinkRefused
from ouroboros.platform_file_rename import publish_exclusive as _link  # the task's one fresh-name placement
from ouroboros.workspace_patch_rules import environment_roots, exclude_reason_by_name

# A capture's publication receipt, bound to the digest of its workspace_patch.json; a manifest's name, so Storage
# never frees it (``payload_release.protected``)
PUBLISHED = "published-manifest.json"
WITHHELD, KEPT_BY_RULE, UNAVAILABLE, UNRETURNED = "withheld", "kept_by_rule", "unavailable", "unreturned"
_FINAL = frozenset({WITHHELD, KEPT_BY_RULE, UNAVAILABLE})  # a gap's outcome that ends its path's debt with the host
_FREED = "released by the owner in Storage"  # why a result whose capture copy the owner freed is not published
LISTING = "engine-files-manifest.json"  # a capture's kept listing, and its gap's path (``capture_directory_result``)
# This computer's disk or quota found full as a read was written here, as this platform names it (``errno_name``).
_FULL_HERE = frozenset(errno.errorcode[code] for code in (errno.ENOSPC, getattr(errno, "EDQUOT", None))
                       if code in errno.errorcode)
_REASONS = {"remote_result_over_budget": "over this session's 1 GiB",
            "artifact_integrity_error": "its bytes differ from the run's listing",
            "remote_listing_too_long": "the run's listing is over its 8 MiB allowance",
            "installation_settings": "the run's listing holds this installation's settings",
            "let_go": "the owner let it go on its host"}


def folder_evidence(entry) -> bool:
    """An evidence-only investigation's copy of the folder its host prepared (``prepare_directory_execution``): what
    it makes are its results, which nothing applies."""
    from ouroboros.delegate_registration_policy import evidence_only

    ref = entry.resource_ref or {}
    return evidence_only(entry) and ref.get("strategy") == "copy" and bool(ref.get("source_root"))


def remote_source(entry) -> str:
    """Where such a copy staged on a remote engine's host was its engine's source (``remote_directory``:
    ``<remote_root>/<invocation>/work``); "" for any other run."""
    from ouroboros.execution_domain import is_remote_ref
    from ouroboros.remote_workspace import run_folder

    ref = entry.engine_ref or {}
    if not is_remote_ref(ref) or (entry.resource_ref or {}).get("strategy") != "copy":
        return ""
    return posixpath.normpath(f"{run_folder(str(ref.get('remote_root') or ''), entry.invocation_id)}/work")


def hidden(path) -> bool:
    """A name below a dot folder, or a dotfile (``.review-evidence/`` among them): the run's record, never a result."""
    return any(part.startswith(".") for part in str(path or "").split("/"))


def _retryable(exc):
    """``exc`` as a failure the next collection generation may retry (``failure_retry``: transient)."""
    if not isinstance(exc, OSError):
        exc.problem = {**(getattr(exc, "problem", None) or {}), "retryable": True}
    return exc


def _no_room(what):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_returns import NO_ROOM

    return _retryable(ClaudexorUnavailable("mac_free_space_floor", f"{what} waits: {NO_ROOM}."))


def _code(exc):
    from ouroboros.remote_returns import errno_name

    return str(getattr(exc, "code", "") or errno_name(exc))


class RemoteReturn:
    """One capture's way home for a remote folder copy (``delegate_directory._fetch_manifest_files``). Only what a
    file the run created, or whose content it changed, ends with comes home: an unchanged file, a mode alone and every
    preimage are this computer's own staged inputs, which the kept listing names by digest and size. Each path is
    classified before any bytes are reused for it (``kept``). The files a reader opens come before the run's hidden
    record, the smallest first, within one session's allowance and this Mac's floor (``ReturnBudget``), so a small
    report never waits behind a large file. Bytes an earlier try of this capture verified are reused, never read
    again. Every other file is a gap with its outcome (module docstring); a failure that may pass by itself (the engine
    unreachable or busy, this Mac short of room) raises retryable instead: the capture stays owed and the next
    collection generation asks again from what this one verified, with this Mac's free space measured anew."""

    def __init__(self, cap_dir, budget, source="", task=None, invocation=""):
        self.cap_dir, self.budget, self.source, self.debts, self.fresh = cap_dir, budget, source, [], False
        self.task, self.releases = task, None  # ``(drive, task_id)``; its release state, read once a pass needs it
        self.invocation, self.gone = invocation, None  # the session; what its owner let go, read once a pass asks
        self.environments = frozenset()  # the listing's own environment folders (``rows``)

    @classmethod
    def of(cls, entry, cap_dir, drive):
        """The way home of ``entry``'s capture when its bytes cross from another host (``remote_source``); ``None``
        for any other run."""
        from ouroboros.remote_returns import ReturnBudget

        if not (source := remote_source(entry)):
            return None
        cap_dir.mkdir(parents=True, exist_ok=True)
        return cls(cap_dir, ReturnBudget(cap_dir), source, (drive, entry.task_id), entry.invocation_id)

    def listing(self, name, download):
        """The run's listing, read under its own cap (``download``), or the gap that names the copy's rest: a listing
        that did not come home, or one holding this installation's settings, names no file. Once the owner let that
        rest go (``_let_go``), it is not asked for again. Retryable raises."""
        from ouroboros.gateways.claudexor import ClaudexorUnavailable
        from ouroboros.remote_returns import UNLISTED

        if self._let_go(UNLISTED):
            return self.unlisted("let_go")
        try:
            raw = download(budget=self.budget, check_manifest=lambda _path: None)
        except (ClaudexorUnavailable, OSError) as exc:
            return self.failed(name, 0, exc, listing=True)
        return self.unlisted("installation_settings") if raw.get("reason") == "installation_settings" else raw

    def rows(self, entries):
        """The entries whose bytes come home, with their places in the listing: a file the run created or whose
        content (digest and size) it changed, an unknown preimage counted as changed."""
        def stands(row):
            return isinstance(row.get("after"), dict) and row["after"].get("kind") == "file"

        # Markers still there: a run may have emptied an old environment and left its report in that folder.
        self.environments = environment_roots(
            row["path"] for row in entries if stands(row) and isinstance(row.get("path"), str))

        def order(item):
            size = item[1]["after"].get("sizeBytes")
            return hidden(item[1].get("path")), size if type(size) is int else 0, item[0]

        def made(row):
            before, after = row.get("before"), row.get("after")
            return stands(row) and not (
                isinstance(before, dict) and before.get("kind") == "file"
                and (before.get("sha256"), before.get("sizeBytes")) == (after.get("sha256"), after.get("sizeBytes")))

        return sorted(((index, row) for index, row in enumerate(entries) if made(row)), key=order)

    def kept(self, path, state):
        """The gap of ``path`` when the patch rules leave it on the host, else None."""
        if not (reason := exclude_reason_by_name(path, self.environments)):
            return None
        size = state.get("sizeBytes") if type(state.get("sizeBytes")) is int else 0
        return {"reason": KEPT_BY_RULE, "note": reason, "size": size, "outcome": KEPT_BY_RULE}

    def fetch(self, path, dest, state, download):
        """The verified record of ``path``'s bytes at ``dest`` (``download`` reads them), or its gap. Bytes an earlier
        try of this capture kept at ``dest`` that the owner freed in Storage since are never read again: their record
        stands as that try verified it, and the result is not published (``publish_results``, as a saved capture's
        freed copy). A Free of them still moving or uncertain raises and the capture stays owed (``_released``). One
        that lands while they come home again is decided where they would be placed (``_place``). A file the owner
        let go on its host since an earlier try named it (``_let_go``) is not read, nor placed when that Let them go
        lands while it is read: its gap says so."""
        from functools import partial

        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        size = state.get("sizeBytes") if type(state.get("sizeBytes")) is int else 0
        if (kept := self._verified(dest, state, size)) is not None:
            return kept
        if self._freed(dest):
            return {"kind": "workspace_file_output", "name": dest.name, "path": str(dest), "size": size,
                    "sha256": str(state.get("sha256") or "").removeprefix("sha256:"), "immutable": True}
        if self._let_go(path):
            return self._owed(path, size, "let_go")
        if not self.budget.fits_session(size):
            return self._owed(path, size, "remote_result_over_budget")
        if size > self.budget.room(copies=1):
            raise _no_room(f"Returning {path}")
        try:  # a file holding installation settings comes back as its gap (``settled_gaps``)
            return download(place=partial(self._place, path=path))
        except _LetGo:
            return self._owed(path, size, "let_go")
        except (ClaudexorUnavailable, OSError) as exc:
            return self.failed(path, size, exc)

    def failed(self, path, size, exc, *, listing=False):
        """A read that stopped: retryable (raised), gone from the engine (HTTP 410), or a named debt with its code and
        HTTP status. A disk or quota here found full as the bytes were written (``ENOSPC``, ``EDQUOT``, no HTTP status)
        is this Mac short of room, as below its floor. The listing's own debt is the copy's unlisted rest
        (``UNLISTED``): no file of it was named."""
        from ouroboros.delegate_capture_attempt import failure_retry

        code, status = _code(exc), getattr(exc, "status_code", 0) or 0
        if status == 410:
            return {"reason": "gone_from_engine", "status": 410, "size": size, "outcome": UNAVAILABLE}
        if code in _FULL_HERE and not status:
            raise _no_room(f"Returning {path}") from exc
        if code == "mac_free_space_floor" or failure_retry(exc) == "transient":
            raise _retryable(exc)
        return self.unlisted(code, status) if listing else self._owed(path, size, code, status)

    def unlisted(self, code, status=0):
        """The listing itself did not come home (``code``): no file of the copy is named, so its whole unlisted rest
        (``UNLISTED``) is the one debt, its own installation settings included."""
        from ouroboros.remote_returns import UNLISTED

        return self._owed(UNLISTED, None, code, status)

    def _owed(self, path, size, code, status=0):
        from ouroboros.remote_returns import owed

        why = _REASONS.get(code) or f"not returned ({code}{f', HTTP {status}' if status else ''})"
        self.debts.append(owed(path, size, why))
        return {"reason": code, **({"status": status} if status else {}), "size": size, "outcome": UNRETURNED}

    def _verified(self, dest, state, size):
        from ouroboros.artifacts import stream_artifact_file

        if dest.is_symlink() or not dest.is_file():
            return None
        try:
            measured = stream_artifact_file(dest, expected={
                "size": size, "sha256": str(state.get("sha256") or "").removeprefix("sha256:")})
        except OSError:
            return None  # not this capture's verified bytes: read again over them
        self.budget.spend(measured["size"])
        return {"kind": "workspace_file_output", "name": dest.name, "path": str(dest), **measured, "immutable": True}

    def _place(self, temporary, dest, path) -> bool:
        """Put ``dest``'s verified bytes (``temporary``) at ``dest`` unless the owner freed that address in Storage
        while they were read: decided under the task's publication lock, as the owner's Keep and Free take it
        (``publication_lock``), with the task's release state read anew, and held for that decision and the rename
        only, never for a read. False when freed: nothing is placed, and the record stands as a freed copy's. A Free
        of it still moving or uncertain raises (``_released``): nothing is placed and the capture stays owed. The
        owner's Let them go of ``path`` is read anew under the session's own lock, which their press takes
        (``remote_returns.release``): one that landed first places nothing (``_LetGo``), a later one finds it here."""
        from ouroboros.payload_release_state import publication_lock
        from ouroboros.remote_returns import _held

        with publication_lock(self.cap_dir.parents[1]) as locked:
            if not locked:
                raise OSError(errno.EBUSY, "the task's files are busy (Keep or Free)")
            self.releases = _releases(*self.task)  # the rest of this pass reads it too
            if self._freed(dest):
                return False
            with _held(self.invocation):
                if self._let_go(path, fresh=True):
                    raise _LetGo(path)
                temporary.replace(dest)
        self.fresh = True  # bytes this pass brought, not an earlier try's
        return True

    def _let_go(self, path, fresh=False) -> bool:
        """Whether the owner let ``path`` go on its host (``remote_returns.release``: it, a folder above it, or the
        copy's unlisted rest), as this session's record says at this pass's first ask, or now (``fresh``). A record
        that cannot be read raises: the capture stays owed, as its debts' record (``record_unreturned``) does."""
        from ouroboros.remote_returns import _let_go, _recorded

        if fresh or self.gone is None:
            self.gone = _recorded(self.invocation)[1] or []
        return _let_go(path, self.gone)

    def _freed(self, dest) -> bool:
        """Whether the owner freed ``dest``, a file of this capture's folder, in Storage (``_released``), as the task's
        release state this pass last read says (at its first file, then anew at each placement: ``_place``)."""
        if self.releases is None:
            self.releases = _releases(*self.task)
        rel = dest.relative_to(self.cap_dir.parents[1]).as_posix()  # <store>/delegated_runs/<capture>/<file>
        return _released(lambda: self.releases.require_available(self.releases.address(rel)))

    def settle(self, invocation_id, returned, state="returned", final=()):
        """Record this capture's debts with the host copy (``record_unreturned``): ``returned`` is None while the run's
        listing did not come home, else the records of the files that did, which settle what an earlier try named of
        them, the copy's unlisted rest (``UNLISTED``) too. Each ``final`` gap whose outcome ends its path here (gone
        from the engine, withheld, kept by rule; ``_FINAL``) settles that path too, never counted or timed as come
        home; a listing itself gone from the engine (no listing, its own gap final) ends every path an earlier try
        named, the unlisted rest among them: none can come home any more. A return whose listing came home first gives
        the remote session's card its receipt (``remote_returns.record_full_return``: its ``state``, the files that
        came home and, only when this pass read bytes, their delivery now), before any debt it settles ends and
        whatever still waits on the host, as a staged Git copy's return does; over a record of what waits that cannot
        be read, none. A record that cannot be written raises: the capture then stays owed."""
        from ouroboros.remote_returns import UNLISTED, record_full_return, record_unreturned, unreturned

        earlier = unreturned(invocation_id)  # an unreadable record is one entry, settled by no name
        if returned is None:
            gone = any(gap.get("outcome") in _FINAL for gap in final)
            done = [UNLISTED, *(str(item.get("path")) for item in earlier if item.get("path"))] if gone else []
        else:
            done = [UNLISTED, *(row["source_path"] for row in returned),
                    *(gap["path"] for gap in final if gap.get("outcome") in _FINAL)]
        if returned is not None and all(item.get("path") for item in earlier):
            evidence = sum(hidden(row["source_path"]) for row in returned)
            record_full_return(self.cap_dir, "", invocation_id, {
                "state": state, "changed_files": len(returned) - evidence,
                "evidence": {"files": evidence, **({"delivered_at": time.time()} if self.fresh else {})}})
        if self.debts or earlier:
            record_unreturned(invocation_id, self.debts, settled=done)


class _LetGo(Exception):
    """The owner let a file go on its host while it was read (``RemoteReturn._place``): nothing is placed."""


def settled_gaps(entry, gaps, *, listing=False):
    """A folder copy's capture is ``ready`` once each gap has its outcome (a file holding installation settings is
    ``withheld``); another run's gaps, or one without an outcome, keep it ``partial``. A ``listing`` holding those
    settings is no file withheld: it names none of the copy's files, so a local copy's keeps it ``partial``, as a
    remote copy's is the unlisted rest it owes (``RemoteReturn.listing``)."""
    if not folder_evidence(entry):
        return ("partial" if gaps else "ready"), gaps
    marked = [{**gap, "outcome": WITHHELD} if gap.get("reason") == "installation_settings" and "outcome" not in gap
              and not listing else gap for gap in gaps]
    return ("ready" if all(gap.get("outcome") for gap in marked) else "partial"), marked


def _receipt(cap_dir):
    try:
        document = json.loads((cap_dir / PUBLISHED).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return document if isinstance(document, dict) and isinstance(document.get("files"), list) else {}


def _selected(saved):
    """The captured files the run created or changed (an ``after`` record with no equal ``before`` of its path), and
    the hidden or rule-named ones among them, which stay in the capture."""
    outputs = [row for row in saved.get("file_outputs") or () if isinstance(row, dict) and row.get("side")]
    environments = environment_roots(row["source_path"] for row in outputs if row["side"] == "after")
    before = {row["source_path"]: (row["sha256"], row["size"]) for row in outputs if row["side"] == "before"}
    chosen, kept = [], []
    for row in outputs:
        path = row["source_path"]
        if row["side"] != "after" or before.get(path) == (row["sha256"], row["size"]):
            continue
        if why := ("hidden path" if hidden(path) else exclude_reason_by_name(path, environments)):
            kept.append({"source_path": path, "outcome": "not_published", "reason": why})
        else:
            chosen.append(row)
    return chosen, kept


RESULT_KIND = "delegated_result_file"  # a returned result's registration: the bytes Files and a Continue read


def _names(path, digest):
    """The names a result may take in its task's files, in order, each bound to its content: its basename with its
    content digest's first 12 hex digits, then with the whole digest (``immutable_artifact_name``, the name an
    immutable copy takes), then the digest alone with the basename's suffix when that is plain ASCII, last digest
    first, as no immutable copy of any file is named. A writer's file, host record, folder export or other result
    seldom has one of them, and one that has keeps it (``_claim``). A name this computer cannot spell, or one the store
    serves as a chat image (``resolve_chat_media_path``), is never offered."""
    import re
    from pathlib import PurePosixPath

    from ouroboros.artifacts import _CHAT_MEDIA_NAME_RE, immutable_artifact_name
    from ouroboros.confined_files import native_name

    source = PurePosixPath(PurePosixPath(path).name)
    suffix = source.suffix if re.fullmatch(r"\.[A-Za-z0-9]{1,16}", source.suffix) else ""
    tried = [immutable_artifact_name(source, digest[:12]), immutable_artifact_name(source, digest),
             f"result-{digest}{suffix}", f"{digest}-result{suffix}"]
    return [name for name in dict.fromkeys(tried) if native_name(name) and not _CHAT_MEDIA_NAME_RE.fullmatch(name)]


def _space(where) -> int:
    try:
        return shutil.disk_usage(where).free
    except OSError:
        return 0


def _free(where) -> int:
    """What this Mac may still take above its floor (``MAC_FREE_FLOOR``): the room of bytes another host sent."""
    from ouroboros.remote_returns import MAC_FREE_FLOOR

    return _space(where) - MAC_FREE_FLOOR


def _stage(cap_dir, store, chosen, releases, known, checked, room):
    """Each chosen file's bytes beside its future name, verified, once for the files of the same bytes and basename
    (their names are the same): a clone where the volume makes one, else a copy ``room`` admits (a remote copy's
    bytes keep this Mac's floor, ``_free``; a local copy's need only fit), else the publication waits (retryable). A
    file one of whose names holds its bytes for it already, or whose very bytes the owner released under one
    (``_holds``), needs none and its capture copy is not read: an earlier pass placed it, and ``_claim`` finds it
    there. A capture copy to read is a task file like any other, asked of the task's release state (``releases``): one
    the owner released from Storage is no longer published (the second list), and a release of it still moving or
    uncertain holds the publication."""
    from pathlib import PurePosixPath

    from ouroboros.artifact_storage import clone_file, sparse_file_sink, temporary_sibling
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.task_custody import fence_publication

    staged, gone, made = [], [], {}
    try:
        for row in chosen:
            fence_publication()
            key = (row["sha256"], row["size"], PurePosixPath(row["source_path"]).name)
            if key in made:  # the same bytes under the same names: one answer, and one temporary, serves both
                staged.append((row, made[key]))
                continue
            if _holds(store, known, releases, row, checked):
                staged.append((row, made.setdefault(key, None)))
                continue
            source = cap_dir / row["name"]
            rel = source.relative_to(store).as_posix()
            if _released(lambda: releases.require_available(releases.address(rel))):
                gone.append(_freed(row))
                continue
            temporary = made[key] = temporary_sibling(store / "result")
            staged.append((row, temporary))
            expected = {"size": row["size"], "sha256": row["sha256"]}
            if clone_file(source, temporary):
                stream_artifact_file(temporary, expected=expected)
                continue
            if row["size"] > room(store):
                raise _no_room(f"Publishing {row['source_path']}")
            with temporary.open("xb") as sink, sparse_file_sink(sink) as output:
                stream_artifact_file(source, output, expected=expected)
    except BaseException:
        _unstage(staged)
        raise
    return staged, gone


def _released(lookup) -> bool:
    """Whether ``lookup``, one capture copy's release lookup (``payload_release_state``), finds the owner's settled
    Free of it; a Free of it still moving or uncertain raises (``ReleaseUnavailable``) and holds the caller."""
    from ouroboros.payload_release_state import ReleaseUnavailable

    try:
        lookup()
    except ReleaseUnavailable as exc:
        if exc.reason != "artifact_released":
            raise
        return True
    return False


def _freed(row):
    return {"source_path": row["source_path"], "outcome": "not_published", "reason": _FREED}


def released_copy(drive, entry, path, releases=None) -> bool:
    """Whether the owner freed ``path``, a file of a folder copy's saved capture whose results are not yet published,
    in Storage since the capture: a later pass then neither verifies nor reads it (``publish_results`` names its
    result not published, with that reason) and asks the engine for nothing again. A Free of it still moving or
    uncertain raises, so the pass waits for that Free's accounting. False for any other run, whose every capture file
    is verified (an apply-capable copy's above all). ``releases``: the pass's one read of them (``release_view``)."""
    from ouroboros.payload_release_state import require_file_available

    return folder_evidence(entry) and _released(lambda: require_file_available(path, anchor=drive, state=releases))


def release_view(drive, entry):
    """One read of the owner's releases for a pass over a folder copy's saved capture (``released_copy``), else None:
    a Free that lands after it fails that pass's read of the freed file, and the next pass reads it as released."""
    return _releases(drive, entry.task_id) if folder_evidence(entry) else None


def _unstage(staged, done=True):
    """Remove each staged temporary. After a pass that stopped (``done`` false), one linked to a name the pass placed
    stays beside it as that placement's proof for the next pass (``_staged_links``); the sweep of stale temporaries
    ends it should none come."""
    for _row, temporary in staged:
        try:
            if temporary is not None and (done or temporary.lstat().st_nlink < 2):
                temporary.unlink()
        except FileNotFoundError:
            continue  # a row of the same bytes shared it, or its exclusive rename made it the name


def _proven(proofs):
    """Remove the staged links an earlier stopped pass left beside names this pass registered (``_staged_links``),
    once that registration is written: each name is its file's one link again, as Free and a result's review read it.
    Before it, a link is the only proof the next pass has that the name is the publication's own."""
    for link in (link for links in proofs for link in links):
        try:
            os.unlink(link)
        except OSError:
            pass  # it waits for the sweep of stale temporaries


def _known(store):
    """The store's registrations by name (``_ARTIFACT_MANIFEST``)."""
    from ouroboros.artifacts import _ARTIFACT_MANIFEST
    from ouroboros.utils import read_json_dict

    known = (read_json_dict(store / _ARTIFACT_MANIFEST) or {}).get("artifacts")
    return known if isinstance(known, dict) else {}


def _spelled(store, known, name, digest):
    """The registration ``name`` is: its own, else one of these bytes whose entry the task's folder equates with it
    (letter case or composition on this volume: the same device and inode), else None."""
    if name in known:
        return name
    try:
        info = (store / name).lstat()
    except (OSError, ValueError):
        return None
    for key, row in known.items():
        try:
            if isinstance(row, dict) and row.get("sha256") == digest and os.path.samestat(info, (store / key).lstat()):
                return str(key)
        except (OSError, ValueError):
            continue
    return None


def _keeps(row, digest, size) -> bool:
    """Whether a registration is a returned result of these very bytes: the run's own immutable copy of them is none."""
    return (row.get("kind"), bool(row.get("immutable")), row.get("sha256"), row.get("size")) == (
        RESULT_KIND, True, digest, size)


def _held_by(target, digest, size, checked):
    """``None`` when no entry has the name, else whether it is a regular file with these very bytes, read once a pass
    (``checked``: what it verified, by the file's device, inode, size and modification time)."""
    from ouroboros.artifacts import stream_artifact_file

    try:
        info = target.lstat()
    except FileNotFoundError:
        return None  # a name this volume cannot spell raises its own error: ``_claim`` tries the next
    identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    if not stat.S_ISREG(info.st_mode) or info.st_size != size:
        return False
    if checked.get(identity) == digest:
        return True
    try:
        found = stream_artifact_file(target)["sha256"] == digest
    except OSError:
        return False
    if found:
        checked[identity] = digest
    return found


def _staged_links(store, target):
    """The staged links a stopped pass of this publication left to ``target`` (each ``.result.tmp.*`` temporary at the
    store's root on its device and inode, ``_stage``, each read by its own ``lstat``: a listing's entry carries no inode
    on Windows): the one proof that an entry no registration names is the publication's own placement, as equal bytes
    are none. [] where there is none, or the store cannot be read now."""
    from ouroboros.temp_sweep import is_atomic_temp

    try:
        info = target.lstat()
        if info.st_nlink < 2:
            return []
        with os.scandir(store) as items:
            return [item.path for item in items if item.name.startswith(".result.tmp.") and is_atomic_temp(item.name)
                    and os.path.samestat(os.lstat(item.path), info)]
    except OSError:
        return []


def _holds(store, known, releases, row, checked) -> bool:
    """Whether one of ``row``'s names holds its bytes for it already (registered as its result, or an earlier pass's own
    placement that stopped before its registration: ``_staged_links``), or the owner released these very bytes under
    one: its capture copy is then neither read nor asked about (a Free of that copy since unpublishes nothing).
    ``_claim`` decides."""
    digest, size = row["sha256"], row["size"]
    for name in _names(row["source_path"], digest):
        try:
            receipt = releases.released.get(releases.address(name))
            if receipt is not None:
                if (receipt.get("sha256"), receipt.get("bytes")) == (digest, size):
                    return True
                continue
            spelling = _spelled(store, known, name, digest)
            kept = known.get(spelling) if spelling else None
            target = store / (spelling or name)
            if (_keeps(kept, digest, size) if kept is not None else _staged_links(store, target)) and _held_by(
                    target, digest, size, checked):
                return True
        except (OSError, UnicodeError):
            continue  # ``_claim`` decides that name under the lock
    return False


def _claim(store, known, releases, row, temporary, placed, checked):
    """The name ``row``'s bytes take in the store, decided under the task's publication lock in ``_names``' order.
    The owner's release of these very bytes under one is kept (they are not published again), and a Free of a name
    still moving, one whose outcome is uncertain and an unproven spelling of a released name hold the publication, as
    for every publisher (``payload_release_state.released_publication_row``). A name registered for a returned result
    of these very bytes holds them again under its registered spelling, which the folder may equate with the one tried
    (``_spelled``): an issued name never moves. One registered for anything else, the run's own copy of these bytes
    too, is passed over, as is an entry no registration names: a writer's file is its own. Only an earlier pass's own
    placement that stopped before its registration, proven by the staged link it left beside it
    (``_staged_links``), is registered by this pass; that link goes only once the registration is written
    (``_proven``), so a pass whose registration fails again leaves the proof for the next. Else the bytes take the
    first name no entry has here, at once and atomically (``_link``), never writing over an entry a writer made there
    first; a name this
    volume cannot spell (too long, bytes it refuses) is passed over too. ``temporary`` is None when a name held these
    bytes as the pass began (``_stage``); a row of the same bytes that took a name with it (``placed``) leaves it that
    name. Where no name took them and this volume refused a link and an exclusive rename as unsupported, or the link
    with EPERM where the exclusive rename is unavailable (``LinkRefused``), they are not published: their verified
    bytes stay in the capture, and their row says why (``code`` ``no_exclusive_placement``). A row no registration
    names yet is ``new``: it is registered."""
    from ouroboros.payload_release_state import ReleaseUnavailable

    digest, size, path = row["sha256"], row["size"], row["source_path"]
    base, unplaced = {"source_path": path, "sha256": digest, "size": size}, ""
    for name in _names(path, digest):
        address = releases.address(name)  # an uncertain release or an unproven alias of a released name raises
        if address in releases.pending:
            raise ReleaseUnavailable("payload_release_pending")
        receipt = releases.released.get(address)
        if receipt is not None:
            if (receipt.get("sha256"), receipt.get("bytes")) == (digest, size):
                return {**base, "outcome": "released", "name": address}
            continue  # the owner released other bytes under that name: these take a name of their own
        if placed.get(name) == (digest, size):  # a row of these very bytes took it in this pass
            return {**base, "outcome": "published", "name": name, "path": str(store / name)}
        try:
            spelling = _spelled(store, known, name, digest)
            kept = known.get(spelling) if spelling else None
            if kept is not None and not _keeps(kept, digest, size):
                continue  # registered for other bytes, or as a file of the run's own
            target = store / (spelling or name)
            held = _held_by(target, digest, size, checked)
            links = _staged_links(store, target) if held else []
            if held and (kept is not None or links):  # its links go once the registration is written (``_proven``)
                placed[target.name] = (digest, size)
                return {**base, "outcome": "published", "name": target.name, "path": str(target),
                        **({} if kept is not None else {"new": True}), **({"links": links} if links else {})}
            if held is not None or temporary is None or not os.path.lexists(temporary):
                continue  # a file has the name, or a row of these bytes placed them
            if not (unplaced := _link(temporary, target)):
                placed[target.name] = (digest, size)
                return {**base, "outcome": "published", "name": target.name, "path": str(target), "new": True}
        except FileExistsError:
            continue  # an entry took the name a moment ago: its writer keeps it
        except LinkRefused as exc:  # nothing placed, and no leave to write over the name
            unplaced = exc.strerror
        except (OSError, UnicodeError) as exc:
            if isinstance(exc, OSError) and exc.errno not in _UNSPELLABLE:
                raise
    if unplaced and temporary is not None and os.path.lexists(temporary):
        return {**base, "outcome": "not_published", "code": "no_exclusive_placement",
                "reason": f"the task's files' volume makes {unplaced}, so no name was taken without writing over one; "
                          "the verified bytes stay at their capture address"}
    if temporary is None or not os.path.lexists(temporary):  # the next pass stages them again
        raise OSError(errno.EAGAIN, f"{path} is no longer where this pass found it")
    raise OSError(errno.EEXIST, f"no free name in the task's files for {path}")


_UNSPELLABLE = {errno.ENAMETOOLONG, errno.EILSEQ, errno.EINVAL}  # a name this volume refuses, never a busy or full one


def _releases(drive, task_id):
    from ouroboros.payload_release_state import read_release_state

    try:
        return read_release_state(drive, task_id)
    except ValueError as exc:
        raise OSError(errno.EAGAIN, "the task's release record could not be read") from exc


def returned_files(drive, task_id, own):
    """The files helpers returned to this task, as its canonical store (on ``drive``) registers them (``RESULT_KIND``),
    each row at its own address there: what the stored row of a forked run, whose drive (``own``) holds none of them,
    says of them (``agent_task_pipeline._store_task_result``). [] on the canonical drive, whose own listing has them.
    Only these registrations are read, as the result review reads them (``result_material._load_artifact_rows``:
    confined to that store, each entry a name of its own there): no other file of that store, and no file of the same
    name in the run's own. A store that registers none has none; a list that cannot be read, or an entry it refuses,
    is one named gap row (``unavailable``, its reasons in ``errors``), never an empty answer. One the owner freed, or a
    Free holds, says so as Files does (``payload_release_state.overlay``); any other's bytes are verified now and say
    what that listing says of them, changed ones failed; one that is gone has no status, so every reader of its row
    finds it missing (``outcomes.artifact_bundle_from_result``). Never raises for a store it cannot read."""
    from pathlib import Path

    from ouroboros.artifacts import merge_artifact_records, stream_artifact_file, task_artifact_dir_path
    from ouroboros.payload_release_state import overlay
    from ouroboros.result_material import _load_artifact_rows
    from ouroboros.task_store import read_document

    if Path(drive).resolve(strict=False) == Path(own).resolve(strict=False):
        return []
    try:
        store, issues = task_artifact_dir_path(drive, task_id), []
    except ValueError:  # no task's name: no store registers a file for it
        return []
    rows = [{**registration, "name": name, "path": str(store / name)}
            for _row, name, registration in _load_artifact_rows(drive, task_id, issues, only=RESULT_KIND)[1]]
    try:
        if rows:  # one back for each, in their order: the owner's other releases, after them, are no helper's files
            rows = overlay(drive, read_document(drive, task_id), rows, task_id)[:len(rows)]
    except Exception:  # unread just now: what is registered is a named gap, never a vouched file
        rows = [{**row, "release_unavailable": True} for row in rows]
    for index, row in enumerate(rows):
        if not {"released", "release_pending", "release_unavailable"} & set(row):
            try:
                now = {"path": row["path"], **stream_artifact_file(row["path"])}
                rows[index] = merge_artifact_records([row], [now])[0]
            except OSError:
                row.pop("status", None)
    gap = {"kind": RESULT_KIND, "name": "files returned by helpers", "status": "unavailable", "errors": issues}
    return [*rows, gap] if issues else rows


def returned_file_block(store, name) -> str:
    """Why a write may not change ``name``, an entry of ``store``, a task's store, in any runtime mode (a tool's
    ``artifact_store`` write: ``artifacts.artifact_store_path_block_reason``; a forked run's copy-back:
    ``returned_file_home``): a helper's file is there (``RESULT_KIND``, by its registered name or an entry the folder
    equates with it), whose bytes Files offers and a Continue selects, exact as the result is, whatever a mode permits.
    A changed version takes a name of its own. "" for any other name, or while the store's registrations are unread."""
    try:
        keys = [str(key) for key, row in _known(store).items()
                if isinstance(row, dict) and row.get("kind") == RESULT_KIND]
        held = name in keys or bool(keys) and os.path.lexists(store / name) and any(
            os.path.lexists(store / key) and os.path.samestat((store / name).lstat(), (store / key).lstat())
            for key in keys)
    except (OSError, ValueError):
        return ""
    return (f"{name} is a helper's returned file: Files and a Continue read these very bytes at this name, so it is "
            "neither changed nor removed here; write a changed version under a new name (the owner frees this one in "
            "Storage)") if held else ""


def returned_file_home(store, dest, source, row, releases):
    """Where a forked run's own file ``source`` comes home when ``dest``, its place in the canonical ``store``, has the
    name of a helper's returned file (``returned_file_block``), as ``(destination, what to copy there)``; None for any
    other name. The returned file itself while it holds these very bytes (nothing to copy), else beside it under the
    name the settlement of the run's drive looks for and gives too (``task_custody._collision``), as ``free_beside``
    gives it: the two bring home one file, the owner's Free of it stands and no file there is written over. A returned
    file the owner freed (``releases``) stays released, and an editable file of other bytes still comes home beside it.
    None, too, where another rule answers: the release itself (``released_publication_row``) for a Free still moving,
    the very bytes the owner freed and an immutable ``row`` at a freed name, and the copy-back for an immutable one
    whose place holds a file."""
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.task_custody import _collision

    address = releases.address(dest.relative_to(store).as_posix())
    receipt = releases.released.get(address)
    if (address in releases.pending or row.get("immutable") and (receipt is not None or dest.exists())
            or releases.collision(source, releases.store / address, row) or not returned_file_block(store, address)):
        return None
    own = stream_artifact_file(source)
    if receipt is not None and (receipt.get("sha256"), receipt.get("bytes")) == (own["sha256"], own["size"]):
        return None
    if dest.exists() and stream_artifact_file(dest) == own:
        return dest, dest
    return free_beside(_collision(dest, own["sha256"]), source, own=own)


def free_beside(beside, source, expected=None, own=None):
    """A copy-back's name ``beside`` a file of the task's store (a helper's returned file: ``returned_file_home``; an
    immutable copy's canonical file holding other bytes: ``headless._copy_child_artifacts_to_parent``), as
    ``(destination, what to copy there)``: ``(beside, source)`` while no entry has that name, which the copy then takes
    only while still free (``copy_artifact_file(exclusive=True)``); ``(beside, beside)`` while a file there holds the
    very bytes of ``source`` (``own``, else measured now, against ``expected`` where given). Any other entry there
    stays as it is (``FileExistsError``), as ``_claim`` never writes over a name and the settlement of the run's drive
    keeps a drive whose file meets one (``task_custody._child_store_plan``: ``artifact_identity_conflict``)."""
    from ouroboros.artifacts import stream_artifact_file

    own = own or stream_artifact_file(source, expected=expected)
    if not os.path.lexists(beside):
        return beside, source
    if beside.is_file() and not beside.is_symlink() and stream_artifact_file(beside) == own:
        return beside, beside
    raise FileExistsError(errno.EEXIST, "another file has the name these bytes would take beside", str(beside))


def publish_results(drive, entry):
    """Each file the copy created or changed as an ordinary result file of its task: the root files its card's Files
    row offers (``collect_task_artifact_records``), each selectable again for a Continue. Once per capture: the
    receipt (``PUBLISHED``, bound to the saved capture's digest) answers every later pass without reading the store.
    A result's name is bound to its bytes (``_names``) and is one no file has in the task's store; once issued it never
    moves, and its file is the publication's alone: no tool's ``artifact_store`` write, in any mode, other publisher
    or copy-back changes or replaces it (``returned_file_block``), so a changed version takes a name of its own, and
    a file someone else wrote is never taken for the result, whatever its bytes. This canonical store is its one
    home: a forked run's own store gets no copy, so a file there is that run's ordinary one, whatever its name or
    bytes, and what reviews and records that run's result reads this registration
    (``result_material.produced_material``, ``returned_files``). The bytes are the capture's, verified as they are
    cloned or copied before the task's publication lock is taken; under it, in one short transaction, as the owner's
    Keep and Free take it (``publication_lock``), each takes its name at once and atomically, never writing over a
    name (``_claim``), and one registration writes the store's manifest for all of them. The release state that
    transaction reads also answers for each capture copy staged before it: bytes staged from a copy whose Free
    settled since are dropped, never published, and a Free of one still moving or uncertain holds the publication. A
    pass that stops after placing a name leaves it unregistered beside its staged link, which stays until a pass
    registers that very file (``_staged_links``, ``_proven``), however many stop before it.
    A hidden path (``.review-evidence/`` among them) and a name the patch rules leave out stay in the capture only,
    each with its reason, as does a result this volume could give no name without writing over one (``_claim``),
    whose row also names its store-relative ``capture`` address. Each published or capture-kept result's row names its
    exact bytes for every reader, on whichever drive it works (``read``: the absolute address in this canonical store,
    as ``delegate_collection.capture_readers`` gives another reader the capture's files): a relative name would open
    the reader's own execution store, where another file may have it. [] for any other run."""
    from pathlib import Path

    from ouroboros.artifacts import ARTIFACT_STATUS_READY, _register_task_artifact_records, task_artifact_dir_path
    from ouroboros.payload_release_state import publication_lock
    from ouroboros.utils import atomic_write_json

    if not folder_evidence(entry):
        return []
    cap_dir = custody.delegated_capture_dir(drive, entry.task_id, entry.run_id)
    raw = (cap_dir / "workspace_patch.json").read_bytes()
    digest = sha256(raw).hexdigest()
    receipt = _receipt(cap_dir)
    if receipt.get("capture_sha256") == digest:
        return receipt["files"]
    chosen, rows = _selected(json.loads(raw.decode("utf-8")))
    if chosen:
        store, checked = task_artifact_dir_path(drive, entry.task_id, create=True), {}
        staged, gone = _stage(cap_dir, store, chosen, _releases(drive, entry.task_id), _known(store), checked,
                              _free if remote_source(entry) else _space)
        captured, done = {item["source_path"]: str(cap_dir / item["name"]) for item in chosen}, False
        try:
            with publication_lock(store) as locked:
                if not locked:
                    raise OSError(errno.EBUSY, "the task's files are busy (Keep or Free)")
                releases, known, kept, taken = _releases(drive, entry.task_id), _known(store), [], {}
                for row, temporary in staged:  # the copy each was staged from, asked of this same state
                    rel = (cap_dir / row["name"]).relative_to(store).as_posix()
                    if temporary is not None and _released(lambda: releases.require_available(releases.address(rel))):
                        gone.append(_freed(row))
                    else:
                        kept.append((row, temporary))
                try:
                    claimed = [_claim(store, known, releases, row, temporary, taken, checked)
                               for row, temporary in kept]
                    listed = {row["name"]: row for row in reversed(claimed)  # one row a name: the file that placed it
                              if row.pop("new", False)}.values()
                    proofs = [row.pop("links", ()) for row in claimed]
                    _register_task_artifact_records(store, [  # one manifest write for every name this pass placed
                        {"kind": RESULT_KIND, "name": row["name"], "path": row["path"], "size": row["size"],
                         "sha256": row["sha256"], "status": ARTIFACT_STATUS_READY, "errors": [], "immutable": True,
                         "source_path": captured[row["source_path"]]} for row in listed])
                    _proven(proofs)
                    done = True
                finally:
                    _unstage(staged, done)  # under the lock its names were taken in
        finally:
            _unstage(staged, done)
        for row in claimed:
            placed = row.pop("path", None)
            if row["outcome"] == "not_published":  # placed nowhere: its verified bytes stay readable in the capture
                placed = captured[row["source_path"]]
                row["capture"] = Path(placed).relative_to(store).as_posix()
            if placed:
                row["read"] = {"root": "artifact_store", "path": str(placed)}
        rows = [*claimed, *gone, *rows]
    atomic_write_json(cap_dir / PUBLISHED, {"schema_version": 1, "capture_sha256": digest, "files": rows},
                      trailing_newline=True)
    return rows


def published_capture(entry, cap_dir, raw) -> bool:
    """Whether ``raw``, a folder copy's saved capture, is the one its results were published from (``PUBLISHED``):
    those results are task files now, verified as they were placed, so a later pass over the capture (a discard still
    owed, the sweep after Let them go) reads it without hashing its files again. An apply-capable run has no receipt
    and is verified every time (``delegate_directory.capture_directory_result``)."""
    return folder_evidence(entry) and _receipt(cap_dir).get("capture_sha256") == sha256(raw).hexdigest()


def published_ref(entry, cap_dir) -> dict:
    """Where every later reader of a folder copy's capture finds what became of its results (``PUBLISHED``: each
    result's task file name, or why it has none), once that receipt is its saved capture's; {} before. A wait after
    the copy was disposed reads the capture alone, so this is how it still finds a result's task file name."""
    if not folder_evidence(entry):
        return {}
    try:
        raw = (cap_dir / "workspace_patch.json").read_bytes()
    except OSError:
        return {}
    return {"published_artifact": str(cap_dir / PUBLISHED), "published_read": {
        "root": "artifact_store", "path": f"delegated_runs/{cap_dir.name}/{PUBLISHED}"}} if published_capture(
        entry, cap_dir, raw) else {}


def before_discard(drive, entry):
    """Publish the copy's results (``publish_results``) and say what still holds its engine copy: ``(published,
    note)``, the note "" when nothing does. A file that waits on the host is never asked for again here: the owner's
    Let them go settles it (``remote_returns.release``), after which the reconcile sweep's ordinary collection
    discards the copy (``remote_retirement.disposal_owed``). A listing that did not come home is no file of the copy:
    its debt (``UNLISTED``) names all of the copy's files as unknown, and once nothing waits the card's last receipt
    says only how its return ended (``_unlisted``)."""
    from ouroboros.remote_returns import UNLISTED, unreturned

    published = publish_results(drive, entry)
    remote = folder_evidence(entry) and bool(remote_source(entry))
    waiting = unreturned(entry.invocation_id) if remote else []
    if not waiting:
        if remote:
            _unlisted(drive, entry)
        return published, ""
    files = [item for item in waiting if item.get("path") not in ("", UNLISTED)]
    said = [f"{len(files)} of the run's files did not come home and wait on its host ("
            + ", ".join(str(item.get("path")) for item in files[:20]) + (" and more" if len(files) > 20 else "") + ")"
            ] if files else []
    said += [f"the run's listing did not come home ({item.get('reason')}), so none of its files is known here and "
             "all of them wait on its host" for item in waiting if item.get("path") in ("", UNLISTED)]
    return published, (f"Investigation evidence: {'; '.join(said)}. Each gap in the capture says why. Its engine copy "
                       "is kept until the owner lets them go (the remote session's Let them go); the next reconcile "
                       "pass then discards it. Nothing was applied.")


def _unlisted(drive, entry):
    """Give a remote copy whose listing never came home, now that nothing of it waits, its card's last receipt
    (``remote_returns.RETURNED_MANIFEST``): ``state`` ``unlisted``, why its return ended (``outcome``: ``released``
    when the owner let its files go, ``unavailable`` when its engine no longer held the listing, ``ended`` when the
    run ended without success and made none, ``capture_directory_result``'s absent work product) and neither a count
    nor a delivery time, as none of its files is known here and none came. A listing that came home, a success with
    no work product (its receipt says ``no_changes``) or a receipt an earlier try gave (its counts and times) stays as
    it is; a record that cannot be read or written raises."""
    from ouroboros.remote_returns import _held, _write_return_manifest, kept_outputs

    cap_dir = custody.delegated_capture_dir(drive, entry.task_id, entry.run_id)
    saved = json.loads((cap_dir / "workspace_patch.json").read_text(encoding="utf-8"))
    if saved.get("work_product") == "absent":
        ends = [] if saved.get("no_changes") else ["ended"]
    else:
        ends = [] if "engine_manifest" in saved else [gap.get("outcome") for gap in saved.get("gaps") or ()
                                                      if isinstance(gap, dict) and gap.get("path") == LISTING]
    if not ends:
        return
    with _held(entry.invocation_id):
        declared = kept_outputs(cap_dir)
        if declared.get("receipt") is None:
            receipt = {"state": "unlisted", "outcome": ends[0] if ends[0] in (UNAVAILABLE, "ended") else "released",
                       "changed_files": None, "evidence_files": None, "at": None}
            _write_return_manifest(cap_dir, {**declared, "folder": declared["folder"] or "", "receipt": receipt,
                                             "receipted_outputs": len(declared["files"])})


def waiting_let_go(drive, entry) -> bool:
    """Whether this folder copy's capture named debts with its host copy that the owner has since let go (none waits
    now): its discard, held only by them, is due (``remote_retirement.disposal_owed``). Read here alone; an
    unreadable fact says no."""
    from ouroboros.remote_returns import unreturned

    try:
        if not folder_evidence(entry) or not remote_source(entry) or unreturned(entry.invocation_id):
            return False
        cap_dir = custody.delegated_capture_dir(drive, entry.task_id, entry.run_id)
        saved = json.loads((cap_dir / "workspace_patch.json").read_text(encoding="utf-8"))
        return any(isinstance(gap, dict) and gap.get("outcome") == UNRETURNED for gap in saved.get("gaps") or ())
    except Exception:
        return False
