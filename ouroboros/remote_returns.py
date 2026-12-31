"""What comes home from a remote session's host copy beyond its patch, before that copy may be removed.

The patch (``remote_workspace.mirror_result``) carries what Git tracks. Git-ignored outputs of the whole copy (its Git
root, the tree the patch and a local capture read), and in a starting folder's copy the names its project ignores,
come back by the rules the local patch uses (``workspace_patch_rules``): a credential-shaped name, an environment or
cache folder and the other junk rules stay on the host, named, and hold nothing; every other ignored regular file up
to ``IGNORED_FILE_MAX`` (5 MiB) comes back under its name into the folder its caller keeps it in: a delegated run's
capture (``RETURNED_DIRNAME``, named with its digest in ``RETURNED_MANIFEST`` before its debt ends: ``keep_manifest``,
or by its next return when both that row and the debt went unwritten, one named like this computer's scratch only by
the ``placing`` row written before it was placed), where its readers find it, since a Git copy's ignored file reaches
no one. ``.review-evidence/`` files come back up to ``EVIDENCE_FILE_MAX`` (50 MiB) each (``place_evidence``).

The host's words are checked, never taken, inside the contract of one trusted environment and a terminal session at
rest. Every step enters the copy through real folders from the binding's root. The listing uses the collector's
own Git over the staged baseline, never the session's index or configuration (``remote_collector``).
A name is sent to the host, walked or written only
when it is a plain relative path on this computer (``plain_relative``); a listed folder is walked without following a
link; a file is read only while no link is on its way. What arrives must be a regular file of the listed size under a
name that was asked for, or the stream is refused whole; members are read one at a time (``scan_stream``) and a file
is placed only while the session's budget still fits it, written beside its place (a ``.tmp`` the local capture never
carries) and renamed over it. Two promised entries this computer's folders would not keep apart (``same_name_here``)
both wait, so neither is placed over the other, and no file is placed before every name is proven on the real folder
(``patch_name_error``): if they are not, each ignored output waits by name and the evidence refuses whole. Nothing is
extracted from a stream. A host's tar reaches only a ``tarfile`` of PEP 706's generation, which reads its headers; on
an older Python (``tar_reader_missing``: CPython 3.10.11 among them) the host frames the same entries instead
(``stream_producer``): one header per entry from its own ``ls`` metadata (type, permissions, size, name), a regular
file's bytes read once right after it, then an end mark (``scan_frames``); a regular file of several names comes
without its bytes and waits by each name, as frames cannot tell which name a tar would carry. A stream is read whole
only up to its end (a tar's two zero blocks, the frames' mark). Both give the same records but for such a file, and a
receipt knows evidence by what it held (``_identity``), so each check, limit, debt, the manifest and its dates stay
one path whichever envelope came.

One session brings back at most ``TOTAL_MAX``, counted in the bytes that stayed here, and never what would leave this
Mac with less than ``MAC_FREE_FLOOR`` free (``ReturnBudget``). A file that waits only for that room says ``NO_ROOM``:
the rest of the result comes home without it, and the reconcile sweep brings it into the run's capture once there is
room in what its whole return left of the allowance (``note_spent``, ``bring_waiting_home``), with no new model run;
the run's evidence short of room keeps its capture owed instead, until a later try brings it. Every host stream is cut
on the host one byte past what
may come (``bounded``) and kept by ``CappedSink``, which never raises into the transport: too large, no room and a
local write failure are their own typed facts with their own retry class (``retry_for``), never an unreachable host.

Every name that arrived whole and was not brought back verified is a debt recorded here
(``state/remote_holds/<invocation>.json``, changed only under its lock: ``_held``), whichever step stopped, a stream
cut right after it included; what a stopped step never read whole waits as its folder (``stopped``: ``./`` for the
copy's listing, the evidence folder unless the host proved it absent). Each is ``{path, bytes, reason}``, ``bytes``
the listed size or ``None`` when unknown. An ordinary output waiting for room also records its retry eligibility.
The host copy then stays (``hold``) until that very file comes back verified
(a folder's own debt: until it is read whole), or the owner lets them go (``release``: what the record holds then
becomes its ``released``, and no later return records those names again, a folder or ``./`` covering what lies in it;
with nothing waiting a release changes nothing); a later listing that no longer names it proves nothing. A record that
cannot be read holds too and is never rewritten: a return with a name to record or settle in it stops before its
patch (``record_unreturned``). A file the rules keep on the host is a decision, not a debt, and holds nothing.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import os
import pathlib
import re
import shlex
import shutil
import stat
import tarfile
import tempfile
import time
import unicodedata
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Set, Tuple

from ouroboros.remote_collector import (_CLASSIFY, _COLLECT_REASONS, _FRAMES, _VERIFY, _WALK, BASELINE_GONE_EXIT,
                                        COLLECTOR_FAILED_EXIT, COPY_MOVED_EXIT, _collect_entries, bounded,
                                        collector_git, host_way)
from ouroboros.workspace_patch_rules import environment_roots, exclude_reason_by_name

IGNORED_FILE_MAX = 5 * 1024 * 1024
EVIDENCE_FILE_MAX = 50 * 1024 * 1024
TOTAL_MAX = 1024 * 1024 * 1024
MAC_FREE_FLOOR = 10 * 1024 * 1024 * 1024  # the owner's 10 GB rule for this Mac's disk
LISTING_MAX = 8 * 1024 * 1024  # the names one host listing, walk or stream may bring here
UNLISTED = "./"  # the debt of a copy's ignored outputs while no listing has named them whole
NO_ROOM = "no room on this computer"  # why a file waits only for room here (``ReturnBudget.short``)
TAR_READER_MISSING = "tar_data_filter_unavailable"  # this Python's tarfile predates PEP 706 (``tar_reader_missing``)
RETURNED_DIRNAME, RETURNED_MANIFEST = "returned", "returned.json"  # a delegated run's kept outputs, in its capture
_LOCALE = "LC_ALL=C; LANGUAGE=C; export LC_ALL LANGUAGE; "
_PERMISSION = frozenset({"EACCES", "EPERM", "EROFS"})


def evidence_too_large(member: Any) -> bool:
    return bool(getattr(member, "isfile", lambda: False)()) and int(getattr(member, "size", 0)) > EVIDENCE_FILE_MAX


def errno_name(exc: Exception) -> str:
    return errno.errorcode.get(getattr(exc, "errno", None) or 0, type(exc).__name__)


def retry_for(state: str, code: str = "") -> str:
    """The capture's retry class for a way home that stopped at ``state``: ``transient`` when the same input may
    succeed later (the host did not answer, this Mac's disk is short, a local write failed), ``changed_input`` when
    something must change first (the session's budget, a refused or conflicting result, a permission)."""
    if state in ("unreachable", "no_room_here"):
        return "transient"
    if state in ("local_write_failed", "holds_unrecorded"):
        return "changed_input" if code in _PERMISSION else "transient"
    return "changed_input"


def owed(path: str, size: Optional[int], reason: str) -> Dict[str, Any]:
    """One debt: ``bytes`` is a known size (0 is known empty) or ``None`` when no size is known."""
    return {"path": path, "bytes": None if size is None else max(0, int(size)), "reason": reason}


def plain_relative(rel: str) -> List[str]:
    """The parts of a host's name when it is one plain relative path on this computer (``[]`` otherwise): this
    platform's own rules (``confined_files.relative_parts``: ``/`` only, no empty, ``.`` or ``..`` part; on Windows no
    drive, stream, device name, wildcard or trailing dot or space), and no part that is ``.git`` or its short name."""
    from ouroboros.confined_files import relative_parts

    parts = relative_parts(rel)
    return [] if any(part.lower() == ".git" or re.fullmatch(r"git~\d+", part.lower()) for part in parts) else parts


_SAME_NAME = "another entry the host named has the same name here"


def _name_here(name: str) -> str:
    """``name`` as this computer's ordinary folders compare names, nothing probed: as it is on Linux, letter case aside
    on Windows, letter case and Unicode composition aside on macOS (canonical caseless matching)."""
    from ouroboros.confined_files import IS_WINDOWS
    from ouroboros.platform_layer import IS_MACOS

    if IS_MACOS:
        return unicodedata.normalize("NFD", unicodedata.normalize("NFD", name).casefold())
    return name.casefold() if IS_WINDOWS else name


def same_name_here(names: Iterable[Tuple[str, bool]]) -> Set[str]:
    """Of ``names`` (``(name, is_folder)``, ``/``-separated), those this computer's folders would not keep apart
    (``_name_here``): an entry that is not a folder and another entry under one name (every name's way is folders),
    and every name below it; neither may be placed over the other. The names alone are compared, sorted once with
    each name right below its folder (``\\0`` joins the parts): nothing on the disk is read."""
    rows = sorted((_name_here("\0".join(pathlib.PurePosixPath(name).parts)), folder, name) for name, folder in names)
    found: Set[str] = set()
    shared: Optional[str] = None  # a name taken twice here: it and every name below it are found
    below = ""
    for index, (key, folder, name) in enumerate(rows):
        if shared is not None and (key == shared or key.startswith(below)):
            found.add(name)
            continue
        after = rows[index + 1][0] if index + 1 < len(rows) else None
        if not folder and after is not None and (after == key or after.startswith(key + "\0")):
            shared, below = key, key + "\0"
            found.add(name)
    return found


class ReturnBudget:
    """One session's way home: evidence, ignored outputs and the result patch share ``TOTAL_MAX`` of what actually
    stayed here (``spend``). A stream may take at most half of what is free above ``MAC_FREE_FLOOR`` (``room``: it is
    unpacked or applied beside itself before its archive goes); a file is placed only while it ``fits``. An unreadable
    disk leaves no room."""

    def __init__(self, where: pathlib.Path) -> None:
        self.where, self.spent = pathlib.Path(where), 0

    def _free(self, where: Optional[pathlib.Path] = None) -> int:
        try:
            return shutil.disk_usage(where or self.where).free - MAC_FREE_FLOOR
        except OSError:
            return 0

    def room(self, *, copies: int = 2) -> int:
        return max(0, min(TOTAL_MAX - self.spent, self._free() // copies))

    def fits_session(self, size: int) -> bool:
        return self.spent + size <= TOTAL_MAX

    def fits(self, size: int, *, where: Optional[pathlib.Path] = None) -> bool:
        return self.fits_session(size) and size <= self._free(where)

    def short(self, *, size: Optional[int] = None) -> Tuple[str, str, str]:
        """Name the short limit for a known write, or for the default two-copy stream allowance."""
        if (not self.fits_session(size) if size is not None else TOTAL_MAX - self.spent <= self._free() // 2):
            return "over_budget", "remote_result_over_budget", "over this session's 1 GiB"
        return "no_room_here", "mac_free_space_floor", NO_ROOM

    def spend(self, size: int) -> None:
        self.spent += max(0, int(size))


class CappedSink:
    """A host stream kept in ``sink`` up to ``limit`` bytes. It never raises into the transport (a raising sink stops
    the read, not the command, which would then wait on its full pipe until its timeout): one byte more sets ``over``,
    a local write failure ``error`` (its errno name), and nothing more is kept after either."""

    def __init__(self, sink: Any, limit: int) -> None:
        self.sink, self.limit, self.written, self.over, self.error = sink, max(0, int(limit)), 0, False, ""

    def write(self, chunk: bytes) -> int:
        fits = max(0, self.limit - self.written)
        self.written += len(chunk)
        self.over = self.over or self.written > self.limit
        if fits and not self.error:
            try:
                self.sink.write(bytes(chunk[:fits]))
            except OSError as exc:
                self.error = errno_name(exc)
        return len(chunk)


_PATCH_HEADER = 17  # sixteen decimal digits, LF; never part of the kept patch


class PatchSink(CappedSink):
    """Strip the collector's fixed-size logical-byte header while continuing to stream the patch."""

    def __init__(self, sink: Any, limit: int) -> None:
        super().__init__(sink, limit)
        self.header = bytearray()
        self.postimage_bytes: Optional[int] = None

    def write(self, chunk: bytes) -> int:
        take = min(len(chunk), _PATCH_HEADER - len(self.header))
        if take:
            self.header.extend(chunk[:take])
            if re.fullmatch(rb'\d{16}\n', self.header):
                self.postimage_bytes = int(self.header[:-1])
        if self.postimage_bytes is not None and take < len(chunk):
            super().write(chunk[take:])
        return len(chunk)


class ArtifactSink(CappedSink):
    """Stop an HTTP read at the first unkeepable chunk; unlike SSH, the HTTP stream may unwind."""

    def __init__(self, sink: Any, budget: ReturnBudget, *, listing: bool = False) -> None:
        room = budget.room(copies=1)
        super().__init__(sink, min(room, LISTING_MAX) if listing else room)
        self.budget, self.listing = budget, listing

    def write(self, chunk: bytes) -> int:
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        count = super().write(chunk)
        if self.error:
            raise ClaudexorUnavailable(self.error, 'The run artifact could not be written here.')
        if self.over:
            if self.listing and self.limit == LISTING_MAX:
                raise ClaudexorUnavailable('remote_listing_too_long', 'The run manifest exceeds the listing allowance.')
            _state, code, reason = self.budget.short(size=self.written)
            raise ClaudexorUnavailable(code, f'The run artifact does not fit ({reason}).')
        return count


def list_unrepresentable(host, way, baseline, exclude, settings):
    """Named debts from the same staging rules as the patch. Complete NUL records survive a cut."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    sink = CappedSink(io.BytesIO(), LISTING_MAX)
    what = 'Listing unrepresentable outputs'
    try:
        answer = host_step(host, host_way(*way) + collector_git(baseline, settings) + _collect_entries(exclude)
                           + bounded('cat "$g/unret"', LISTING_MAX), sink, what)
        facts = host_failure(answer, what) if answer.code else {'state': 'listed'}
    except ClaudexorUnavailable as exc:
        facts = {'state': 'unreachable', 'code': exc.code, 'note': str(exc)}
    raw = sink.sink.getvalue()
    records = raw.split(b'\0')
    malformed = bool(records[-1])
    debts = {}
    for record in records[:-1]:
        kind, sep, name = record.partition(b'\t')
        if not sep or not name or kind not in _COLLECT_REASONS:
            malformed = True
        else:
            path = os.fsdecode(name)
            debts.setdefault(path, owed(path, None, _COLLECT_REASONS[kind]))
    if sink.over or (malformed and facts['state'] == 'listed'):
        facts = {'state': 'unlisted', 'code': 'remote_listing_incomplete', 'note': 'The output list was not read whole.'}
    digest = hashlib.sha1(b'blob %d\0' % len(raw) + raw).hexdigest() if facts['state'] == 'listed' else ''
    return {**facts, 'unreturned': list(debts.values()), 'unrep_oid': digest}


def list_added(host: Mapping[str, Any], way: Tuple[str, List[str]], baseline: str, exclude: str,
               settings: Iterable[str]) -> Dict[str, Any]:
    """Read candidate names, not contents. The patch reads a selected subset only if this exact list still holds."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    sink, what = CappedSink(io.BytesIO(), LISTING_MAX), "Listing the run's result names"
    try:
        answer = host_step(host, host_way(*way) + collector_git(baseline, settings) + _collect_entries(exclude)
                           + bounded('cat "$g/add"', LISTING_MAX), sink, what)
        facts = host_failure(answer, what) if answer.code else {"state": "listed"}
    except ClaudexorUnavailable as exc:
        facts = {"state": "unreachable", "code": exc.code, "note": str(exc)}
    raw = sink.sink.getvalue()
    if facts["state"] == "listed" and (sink.over or raw[-1:] not in (b"", b"\0")):
        facts = {"state": "unlisted", "code": "remote_listing_incomplete", "note": "The result names were not read whole."}
    return {**facts, "names": [os.fsdecode(name) for name in raw.split(b"\0")[:-1]],
            "add_oid": hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()}


def host_failure(answer: Any, what: str) -> Dict[str, Any]:
    """The typed fact of a host step that did not end 0 (``remote_engines.ssh_failure`` for any other code)."""
    from ouroboros.remote_engines import ssh_failure

    code = int(getattr(answer, "code", 0) or 0)
    if code == COPY_MOVED_EXIT:
        return {"state": "refused", "code": "remote_copy_moved", "note": f"{what}: the host copy is not in the folder "
                "its binding staged (missing, or a link on its way); nothing was read from it."}
    if code == BASELINE_GONE_EXIT:
        return {"state": "staged_copy_unproven", "code": "remote_baseline_missing", "note": f"{what}: the store of "
                "the staged baseline is not beside the host copy, so its work cannot be compared with it."}
    if code == COLLECTOR_FAILED_EXIT:
        return {"state": "refused", "code": "remote_collector_failed", "note": f"{what}: the server answered, but its "
                "collector could not read the complete result. The copy stays there."}
    failure = ssh_failure(code, bytes(getattr(answer, "stderr", b"") or b""), what)
    return {"state": "unreachable", "code": failure.code, "note": str(failure)}


def host_step(host: Mapping[str, Any], script: str, sink: Any, what: str, feed: Any = None) -> Any:
    """One bounded SSH step whose whole stdout goes to ``sink``; its exit code is read by the caller, after the
    sink's own facts (a stream cut on the host also ends with a failed producer)."""
    from ouroboros.remote_engines import run_ssh
    from ouroboros.runtime_limits import REMOTE_ENGINE_TRANSFER_SEC

    return run_ssh(host, _LOCALE + script, timeout_sec=REMOTE_ENGINE_TRANSFER_SEC, sink=sink,
                   feed=feed, check=False, what=f"{what} on {host['connection']}")


def _under(path: str, roots: Iterable[str]) -> bool:
    return any(path.rstrip("/") == root or path.startswith(root + "/") for root in roots)


def list_ignored(host: Mapping[str, Any], way: Tuple[str, List[str]], baseline: str,
                 held: Iterable[str] = ()) -> Dict[str, Any]:
    """The host copy's Git-ignored entries relative to its Git root (an ignored folder as one ``dir/`` entry), as the
    collector's own Git lists them, without those under ``held`` (the run's evidence and reviewer views, which come
    back or stay by their own rules): ``{"state": "listed", "entries"}``. Every other state keeps the ``entries`` that
    arrived whole before it (a name cut short is dropped), and what follows them is unknown, never none: a folder Git
    could not open or more names than ``LISTING_MAX`` is ``unlisted``, a failed or unanswered step its own state."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    what = "Listing the run's outputs"
    sink = CappedSink(io.BytesIO(), LISTING_MAX)
    script = (host_way(*way) + collector_git(baseline)
              + bounded("cg ls-files -z --others --ignored --exclude-standard --directory", LISTING_MAX))
    try:
        answer = host_step(host, script, sink, what)
    except ClaudexorUnavailable as exc:
        facts: Dict[str, Any] = {"state": "unreachable", "code": exc.code, "note": str(exc)}
    else:
        warned = any(line.startswith(b"warning: could not open directory ") for line in answer.stderr.splitlines())
        facts = ({"state": "unlisted", "note": "The host copy could not be fully listed: "
                  + answer.stderr.decode("utf-8", "replace").strip()[-600:]} if warned else
                 {"state": "unlisted", "code": "remote_listing_too_long", "note": "The host copy holds more ignored "
                  f"entries than one listing of {LISTING_MAX} bytes names, so its outputs are unknown."} if sink.over
                 else host_failure(answer, what) if answer.code else {"state": "listed"})
    held = [root.rstrip("/") for root in held if root]
    names = [raw.decode("utf-8", "surrogateescape") for raw in sink.sink.getvalue().split(b"\0")[:-1] if raw]
    return {**facts, "entries": [name for name in names if not _under(name, held)]}


def promised(entries: Iterable[str], held: Iterable[str] = ()) -> Dict[str, List[Any]]:
    """The listed entries split by the local patch's rules: ``kept_by_rule`` (decisions), ``eligible`` (owed here)
    and ``unplain`` (debts at once: a name that is not a plain path here is never sent back to the host)."""
    held = [root.rstrip("/") for root in held if root]
    out: Dict[str, List[Any]] = {"kept_by_rule": [], "eligible": [], "unplain": []}
    for entry in entries:
        if _under(entry, held):
            continue
        if reason := exclude_reason_by_name(entry):
            out["kept_by_rule"].append({"path": entry, "reason": reason})
        elif not plain_relative(entry.rstrip("/")):
            out["unplain"].append(owed(entry, None, "its name is not a plain path here"))
        else:
            out["eligible"].append(entry)
    return out


def not_returned(entries: Iterable[str], held: Iterable[str], reason: str) -> Dict[str, Any]:
    """The ignored side of a way home that stopped before it: every eligible entry named a debt with ``reason``."""
    split = promised(entries, held)
    return {"state": "returned", "returned": [], "settled": [], "kept_by_rule": split["kept_by_rule"],
            "unreturned": [*split["unplain"], *(owed(entry, None, reason) for entry in split["eligible"])]}


# --- the walk of the listed folders and the files' way home ------------------------------------------------------

# The host's walk (``_WALK`` over ``_CLASSIFY``), its verification (``_VERIFY``) and frames (``_FRAMES``) are
# ``remote_collector``'s plan; this side reads the records they write.
_KIND_REASONS = {"l": "a link: none is made here", "g": "a nested repository: not copied back",
                 "o": "not a regular file", "u": "unreadable on the host", "m": "gone from the host since it was listed"}
_ENTRY_REASONS = {"X": "could not be listed whole on the host", "Y": "a link is on its way on the host",
                  "cut": f"too many files to list here (over {LISTING_MAX} bytes of names)",
                  "unwalked": "not walked by the host"}


def _walk(host: Mapping[str, Any], way: Tuple[str, List[str]], entries: List[str]) -> Dict[str, Any]:
    """The host's walk of ``entries``: ``{"state": "listed", "items": [(kind, bytes, path)], "partial": {entry:
    reason}}``. An entry is walked whole only when its own header came, nothing stopped its walk and, for an entry
    that is not a folder, a record named the entry itself; any other entry is ``partial``, the end marker or not. A
    walk that failed takes its own state and keeps the records that came whole (``items``); every folder, and every
    entry no record named, is then ``partial``."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    what = "Sizing the run's ignored outputs"
    sink = CappedSink(io.BytesIO(), LISTING_MAX)
    names = b"".join(entry.rstrip("/").encode("utf-8", "surrogateescape") + b"\0" for entry in entries)
    script = (host_way(*way) + f"C={shlex.quote(_CLASSIFY)}; L={shlex.quote(_WALK)}; export C L; "
              + bounded("xargs -0 sh -c \"$L\" sh && printf 'Z\\t0\\t\\0'", LISTING_MAX))
    try:
        answer = host_step(host, script, sink, what, feed=lambda stdin: stdin.write(names))
        # a walk cut here ends by SIGPIPE; any other failure is the host's
        failure = host_failure(answer, what) if answer.code and not sink.over else {}
    except ClaudexorUnavailable as exc:
        failure = {"state": "unreachable", "code": exc.code, "note": str(exc)}
    items: List[Tuple[str, int, str]] = []
    partial: Dict[str, str] = {}
    keys = {entry.rstrip("/"): entry for entry in entries}
    current, named, finished = None, {}, False  # named: entry -> whether a record named the entry itself
    for raw in sink.sink.getvalue().split(b"\0")[:-1]:  # what follows the last NUL is a record cut short
        kind, _, rest = raw.decode("utf-8", "surrogateescape").partition("\t")
        size, _, path = rest.partition("\t")
        if kind == "E" and keys.get(path) is not None and keys[path] not in named:
            current = keys[path]
            named[current] = False
        elif kind == "Z":
            finished = True
        elif current is None:
            break
        elif kind in ("X", "Y"):
            partial[current] = _ENTRY_REASONS[kind]
        elif kind in ("f", *_KIND_REASONS) and _under(path, [current.rstrip("/")]) and (kind != "f" or size.isdigit()):
            items.append((kind, int(size) if kind == "f" else 0, path))
            named[current] = named[current] or path == current.rstrip("/")
        else:
            partial[current] = _ENTRY_REASONS["X"]  # a record that is not this entry's: the walk is not believed
    short = (f"not listed on the host ({failure['code']})" if failure else
             _ENTRY_REASONS["cut" if sink.over else "unwalked"])
    if not finished and current is not None:
        partial.setdefault(current, short)
    for entry in entries:
        if not (entry in named and (named[entry] or (entry.endswith("/") and not failure))):
            partial.setdefault(entry, short)
    return {**(failure or {"state": "listed"}), "items": items, "partial": partial}


def local_path_problem(top: pathlib.Path, rel: str) -> str:
    """Why the host's name ``rel`` may not be written under ``top`` ("" when it may): it must be a plain relative path
    here (``plain_relative``), every existing entry on its way a real folder and the file itself absent or a regular
    file. No link is followed or replaced: a Windows reparse point (a junction, a mount point) is neither, whatever
    its mode says."""
    parts = plain_relative(rel)
    if not parts:
        return "its name is not a plain path here"
    current = pathlib.Path(top)
    for index, part in enumerate(parts):
        current = current / part
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            return ""  # the rest of the way is made here
        except OSError as exc:
            return f"{_UNREAD_WAY} ({errno_name(exc)})"
        redirected = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        if index == len(parts) - 1 and (redirected or not stat.S_ISREG(info.st_mode)):
            return "the local copy has a link, folder or other entry in its place"
        if index < len(parts) - 1 and (redirected or not stat.S_ISDIR(info.st_mode)):
            return "the local copy has a link or a file on its way"
    return ""


_STREAM_END = 20480  # what one tar stream takes beyond its files' allowances: its end and its blocking


def _allowance(path: str, size: int) -> int:
    """What one file may take in the host's stream: in a tar its bytes, its header and padding, and a long name's
    records; a frame (``_FRAMES``) takes less, so one allowance bounds either."""
    return size + 3 * 512 + 2 * ((len(path.encode("utf-8", "surrogateescape")) + 3 + 511) // 512) * 512


def tar_reader_missing() -> bool:
    """Whether this Python's ``tarfile`` predates PEP 706 (no ``tarfile.data_filter``: CPython 3.10 before 3.10.12 and
    3.11 before 3.11.4; every 3.12 has it), the floor below which no host tar is asked for or read here: the host
    frames the same entries instead (``stream_producer``). That attribute is all it tests, and nothing here applies
    the filter: ``scan_tar`` reads headers only, and each file's bytes are copied by offset."""
    return not hasattr(tarfile, "data_filter")


def stream_producer(folder: str = "") -> Tuple[str, str]:
    """Host side: ``(setup, producer)`` of one stream, of ``folder`` whole or else of the ``./``-rooted names on its
    input (``_VERIFY``'s): a tar where this Python's ``tarfile`` may read it (``COPYFILE_DISABLE``: a macOS host's tar
    would add AppleDouble ``._`` entries; GNU tar ignores it), else the same entries framed (``_FRAMES``,
    ``scan_frames``) and, only once every one of them was, its end mark, as ``_walk`` ends; the frame script is set
    before the ``bounded`` step as ``_walk`` sets its own."""
    if not tar_reader_missing():
        return "", f"COPYFILE_DISABLE=1 tar -cf - {folder}" if folder else "COPYFILE_DISABLE=1 tar --null -T - -cf -"
    walk = f"{{ find ./{folder} -print0 || printf 'unfinished\\0'; }} | " if folder else ""
    return f"F={shlex.quote(_FRAMES)}; export F; ", f"{walk}xargs -0 sh -c \"$F\" sh && printf 'Z\\t0\\t\\0'"


def scan_tar(archive: pathlib.Path) -> Tuple[List[tuple], str]:
    """The members of a host stream, read one at a time with no member list kept: ``(name, kind, bytes, mode,
    offset, link)`` each, kind ``f`` (a regular file's bytes at ``offset``), ``h`` (a hard link), ``d``, ``l`` (a
    symbolic link) or ``o`` (anything else, a sparse file included: its logical bytes are never authorized by the
    stream's size); and why the read stopped short ("" when every member was read): ``names`` past ``LISTING_MAX``
    (the rest unread), else the ``tarfile.TarError`` that ended it, or ``unfinished`` when its two zero end blocks are
    not where its members end (``tarfile`` reads a stream cut at a header as ended); below the tar floor
    (``tar_reader_missing``) the archive is never opened: no member, and ``TAR_READER_MISSING``. Each member listed
    had its header read whole; its bytes are for a stream read whole only."""
    if tar_reader_missing():  # no byte of a host stream reaches a tarfile older than PEP 706
        return [], TAR_READER_MISSING
    records: List[tuple] = []
    names = 0
    try:
        with tarfile.open(archive, mode="r:") as bundle:
            while (member := bundle.next()) is not None:
                bundle.members.clear()  # nothing here looks a member up again: memory stays one member's
                names += len(member.name) + len(member.linkname)
                if names > LISTING_MAX:
                    return records, "names"
                kind = ("f" if member.isreg() and not member.issparse() else "h" if member.islnk() else
                        "d" if member.isdir() else "l" if member.issym() else "o")
                records.append((member.name, kind, int(member.size), int(member.mode), int(member.offset_data),
                                member.linkname))
            ended = bundle.offset  # where the block that ended the read starts
    except tarfile.TarError as exc:
        return records, type(exc).__name__
    with open(archive, "rb") as data:
        data.seek(ended)
        return records, "" if data.read(1024) == bytes(1024) else "unfinished"


_FRAME = re.compile(rb"(.)(.{9})\t(0|[1-9][0-9]{0,15})\t\./(.+)", re.DOTALL)  # one header, its NUL left off
_PERMISSIONS = re.compile(r"[-r][-w][-xsS][-r][-w][-xsS][-r][-w][-xtT]")


def _ls_mode(shown: str) -> Optional[int]:
    """The mode ``ls -l`` shows as ``rwxrwxrwx`` (``s``, ``S``, ``t`` and ``T`` included); ``None`` for anything else."""
    if not _PERMISSIONS.fullmatch(shown):
        return None
    return (sum(0o400 >> index for index, char in enumerate(shown) if char in "rwxst")
            | 0o4000 * (shown[2] in "sS") | 0o2000 * (shown[5] in "sS") | 0o1000 * (shown[8] in "tT"))


def scan_frames(archive: pathlib.Path) -> Tuple[List[tuple], str]:
    """A framed host stream (``_FRAMES``) read into the records ``scan_tar`` gives, and ``n`` for a regular file of
    several names framed without its bytes (``h``), each name without the ``./`` it starts with and each mode as ``ls``
    showed it: only headers are read, each byte of one looked at once, and a file's bytes stay at ``offset``. The read
    is whole only at the end mark, with nothing after it. Before that, what ``_FRAMES`` does not write (a header of
    another shape, a size on what is not a file, a file's permissions ``ls`` would not show, a file cut short) ends it
    as ``frame`` (a file cut short after a whole header still keeps its record, as in a tar); a stream ending without
    its end mark is ``unfinished``, names past ``LISTING_MAX`` are ``names``, and the rest is unread."""
    records: List[tuple] = []
    names = 0
    with open(archive, "rb") as data:
        end = os.fstat(data.fileno()).st_size
        while True:
            start, pieces, taken = data.tell(), [], 0
            while (cut := (piece := data.read(4096)).find(b"\0")) < 0:  # up to the header's NUL: no name holds one
                taken += len(piece)
                if not piece or taken > LISTING_MAX - names + 64:
                    return records, "unfinished" if not piece else "names"
                pieces.append(piece)
            head = b"".join([*pieces, piece[:cut]])
            data.seek(start + len(head) + 1)
            if head == b"Z\t0\t":  # written once every entry was
                return records, "" if data.tell() == end else "frame"
            frame = _FRAME.fullmatch(head)
            kind = {b"-": "f", b"h": "n", b"d": "d", b"l": "l"}.get(frame[1], "o") if frame else ""
            mode = _ls_mode(frame[2].decode("latin-1")) if frame else None
            if frame is None or (kind != "f" and frame[3] != b"0") or (kind == "f" and mode is None):
                return records, "frame"
            name, size, offset = frame[4].decode("utf-8", "surrogateescape"), int(frame[3]), data.tell()
            names += len(name)
            if names > LISTING_MAX:
                return records, "names"
            records.append((name, kind, size, mode or 0, offset, ""))  # its header is whole: named, as a tar names it
            if offset + size > end:  # its bytes were cut short: never placed, the read is not whole
                return records, "frame"
            data.seek(offset + size)


def scan_stream(archive: pathlib.Path) -> Tuple[List[tuple], str]:
    """A host stream's members, read in the envelope ``stream_producer`` asked this Python's host for."""
    return scan_frames(archive) if tar_reader_missing() else scan_tar(archive)


def _place(top: pathlib.Path, rel: str, source: Any, size: int, mode: int, keep: Optional[pathlib.Path] = None) -> str:
    """Write ``size`` bytes of ``source`` to ``top/rel`` through a ``.tmp`` beside it, renamed over the place; ""
    when placed, else why not (a local failure raises, as does a file new to the capture ``keep`` over an entry)."""
    if problem := local_path_problem(top, rel):
        return problem
    target = pathlib.Path(top) / rel
    if keep and os.path.lexists(target):  # what an earlier return left here is never written over
        raise FileExistsError(errno.EEXIST, "an entry is already here", str(target))
    target.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(prefix=f".{target.name[:80]}.", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(handle, "wb") as out:
            left = size
            while left > 0 and (chunk := source.read(min(left, 1024 * 1024))):
                out.write(chunk)
                left -= len(chunk)
        if left:
            os.unlink(temporary)
            return "not read whole from the host"
        os.chmod(temporary, (mode & 0o755) | 0o600)
        if keep and _like_scratch(rel):  # never listed (``_placed_here``): named ``placing`` first, as just written
            declared, row = kept_outputs(keep), {"path": rel, "bytes": size, "sha256": file_digest(temporary)}
            _write_return_manifest(keep, {**declared, "placing": [*declared.get("placing", []), row]})
        os.replace(temporary, target)
    except BaseException:
        pathlib.Path(temporary).unlink(missing_ok=True)
        raise
    return ""


def _place_all(archive: pathlib.Path, top: pathlib.Path, files: List[tuple], budget: ReturnBudget,
               out: Dict[str, Any], *, date_evidence: bool = False, keep: Iterable[str] = ()) -> Optional[Exception]:
    """Place ``files`` (``(name, bytes, mode, offset)``) from ``archive`` under ``top`` while the budget fits each,
    appending to ``out``'s ``returned``/``settled`` or its ``unreturned`` debts; a local failure stops it and is
    returned, every file not placed then named a debt; one of ``keep`` is never written over what is there."""
    done = 0
    try:
        with open(archive, "rb") as data:
            for name, size, mode, offset in files:
                if not budget.fits(size, where=top):
                    out["unreturned"].append(owed(name, size, budget.short(size=size)[2]))
                else:
                    # evidence already here with these very bytes (a replay into the private copy) is no new delivery
                    fresh = date_evidence and _new_evidence_bytes(archive, top, name, size, mode, offset)
                    data.seek(offset)
                    if why := _place(top, name, data, size, mode, archive.parent if name in keep else None):
                        out["unreturned"].append(owed(name, size, why))
                    else:
                        out["returned"].append(name)
                        out["settled"].append(name)
                        budget.spend(size)
                        if fresh:
                            out["delivered_at"] = time.time()
                done += 1
    except (OSError, ValueError) as exc:  # ValueError: the manifest that names a file first could not be read
        out["unreturned"] += [owed(name, size, f"not written here ({errno_name(exc)})") for name, size, *_ in files[done:]]
        return exc
    return None


def _new_evidence_bytes(archive: pathlib.Path, top: pathlib.Path, name: str, size: int, mode: int, offset: int) -> bool:
    """Compare only a file the evidence producer is already placing; an unreadable prior version proves no time."""
    if local_path_problem(top, name):
        return False
    target = top / name
    try:
        info = target.lstat()
    except FileNotFoundError:
        return True
    except OSError:
        return False
    try:
        return info.st_size != size or file_digest(target) != file_digest(archive, (size, mode, offset))
    except OSError:
        return False


def stopped(out: Dict[str, Any], chosen: Mapping[str, int], failure: Mapping[str, Any], why: str,
            rest: Iterable[str] = ()) -> Dict[str, Any]:
    """The one way a step that stopped keeps what it knew: every name in ``chosen`` not placed (its listed size), then
    every folder of ``rest`` it never read whole (unsized), is a debt (``why``) beside those ``out`` names already,
    none named twice; nothing more is read. The step takes ``failure``'s state."""
    here = {*out["returned"], *(item["path"] for item in out["unreturned"])}
    for path, size in [*chosen.items(), *((path, None) for path in rest)]:
        if path not in here:
            out["unreturned"].append(owed(path, size, why))
            here.add(path)
    return {**out, **{key: failure[key] for key in ("state", "code", "note", "path", "room") if key in failure}}


_NOT_DECLARED, _UNPROVEN = "the host's file is not the version its capture declared", "another entry here has its name"
_SEVERAL_NAMES = "a hard link on the host: not copied back"  # each name of a file of several (``n``, a tar's ``h``)
_UNREAD_WAY = "the local copy could not be read on its way"  # ``local_path_problem``'s: a read failed
_UNPROVABLE = "has names this copy's volume could not be proven to keep apart"  # ``patch_name_error``'s: a read failed
_PROBES = ".ouroboros-names-"  # the folder ``_probe_siblings`` probes in and removes: what one holds is its scratch


def _kept_here(top: pathlib.Path, path: str, row: Optional[Mapping[str, Any]] = None, strict: bool = False) -> Any:
    """``top/path``'s row (bytes, sha256, mode) when a regular file of that very name is there on the real folder, no
    link on its way, as ``row`` declares it when given, else ``None``; with ``strict`` ``False`` instead while its
    metadata, way or exact name is not read (no proof it is gone). Its bytes unread raise. Only returns read it."""
    try:
        info, problem = os.lstat(target := pathlib.Path(top) / path), ""
    except OSError as exc:  # nothing there by that name, or a file on its way: none; any other failure: not read
        return False if strict and not isinstance(exc, (FileNotFoundError, NotADirectoryError)) else None
    if not stat.S_ISREG(info.st_mode) or (row is not None and info.st_size != row.get("bytes")) or (
            problem := local_path_problem(top, path) or patch_name_error(top, [path], must_exist=True)):
        return False if strict and problem.startswith((_UNREAD_WAY, _UNPROVABLE)) else None
    here = {"path": path, "bytes": info.st_size, "sha256": file_digest(target), "mode": stat.S_IMODE(info.st_mode)}
    return here if row is None or here["sha256"] == row.get("sha256") else None


def _like_scratch(path: str) -> bool:  # below a name probe's folder, or on macOS an AppleDouble ``._`` one
    from ouroboros.platform_layer import IS_MACOS
    return f"/{_PROBES}" in "/" + path.rpartition("/")[0] or IS_MACOS and path.rpartition("/")[2].startswith("._")


def _placed_here(top: pathlib.Path) -> List[str]:
    """The regular files below ``top`` by ``/`` names, through real folders alone (``top`` one, or none is found;
    no link or reparse point is entered) past what is named as this computer's scratch (``_like_scratch``; a stopped
    ``_place``'s ``.tmp`` is junk by the patch rules). A folder not listed raises its ``OSError``; no file is read."""
    found, folders = [], [""]
    while folders:
        rel = folders.pop()
        try:
            info = os.lstat(pathlib.Path(top) / rel)
        except FileNotFoundError:
            continue  # nothing was placed there
        if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            continue
        with os.scandir(pathlib.Path(top) / rel) as listing:
            for entry in listing:
                if entry.is_dir(follow_symlinks=False) and not _like_scratch(f"{rel}{entry.name}/"):
                    folders.append(f"{rel}{entry.name}/")
                elif entry.is_file(follow_symlinks=False) and not _like_scratch(rel + entry.name):
                    found.append(rel + entry.name)
    return found


def _identity(archive: pathlib.Path, records: Iterable[tuple]) -> str:
    """What a host stream held, whichever envelope brought it (a tar or frames of the same entries differ byte for
    byte; a file of several names, which each records otherwise, aside): each member's kind, size, mode and name and a
    regular file's own bytes, in name order."""
    digest = hashlib.sha256()
    for name, kind, size, mode, offset, _link in sorted(records, key=lambda row: row[:2]):
        body = file_digest(archive, (size, mode, offset)) if kind == "f" else ""
        digest.update(f"{kind}\t{size}\t{mode & 0o7777:o}\t{body}\t{name}\0".encode("utf-8", "surrogateescape"))
    return digest.hexdigest()


def return_ignored(host: Mapping[str, Any], way: Tuple[str, List[str]], top: pathlib.Path, capture_dir: pathlib.Path,
                   entries: List[str], budget: ReturnBudget, held: Iterable[str] = (),
                   kept: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Bring the eligible ignored outputs of the host copy (``entries`` from ``list_ignored``, ``way`` into its Git
    root) into ``top``: a delegated run's capture ``RETURNED_DIRNAME``, or a reviewer seat's own copy. ``kept`` maps
    files its caller already keeps (a capture's ``kept_outputs``) to their declared rows: one there as declared ends its
    own debt unasked; one gone or changed there is asked for again and placed only as that declared version; one an
    earlier return placed there without a row is ``adopted`` as it is, as if declared (``keep_manifest`` names it), and
    so is never written over, whether the host names it or not: its row and its debt may both have gone unwritten, so
    ``top``'s own files are listed too (``_placed_here``), and what cannot be listed or proven again leaves the return
    ``local_write_failed``. One stream brings the chosen files, a tar or below the tar floor their frames
    (``stream_producer``). ``{"state": "returned"|"unreachable"|"refused"|"local_write_failed"|"staged_copy_unproven",
    "returned", "kept_by_rule", "unreturned", "settled", "adopted"}``: ``returned`` is what came back verified, also
    when a later step failed; ``unreturned`` names every listed name not brought back, whichever step stopped, and
    every file a stopped walk had named whole (nothing is read after it), names this computer would not keep apart
    among them (``same_name_here``, never asked for); ``settled`` is what this return proves of an earlier debt (a file
    now here verified, a folder walked whole: a walk alone never settles a file). One named like this computer's scratch
    is taken, or proven again, only by its ``placing`` row; one no row proves waits, never asked for or written over."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    split = promised(entries, held)
    out: Dict[str, Any] = {"state": "returned", "returned": [], "kept_by_rule": split["kept_by_rule"],
                           "unreturned": list(split["unplain"]), "settled": [], "adopted": {}}
    eligible, held = split["eligible"], [root.rstrip("/") for root in held if root]
    walked = _walk(host, way, eligible) if eligible else {"state": "listed", "items": [], "partial": {}}
    environments = environment_roots(path for kind, _size, path in walked["items"] if kind == "f")
    out["unreturned"] += [owed(entry, None, why) for entry, why in walked["partial"].items()]
    out["settled"] += [entry for entry in eligible if entry.endswith("/") and entry not in walked["partial"]]
    chosen: Dict[str, int] = {}
    items: List[Tuple[str, int, str]] = []
    kept, adopt = dict(kept or {}), kept is not None  # a seat's copy keeps no manifest: nothing there is adopted
    named, declared = {row[2] for row in walked["items"]}, {_name_here(path) for path in kept}
    try:  # what an earlier return placed here that neither a row nor the host names is found here, the host unasked
        placing = {row["path"]: row for row in kept_outputs(capture_dir).get("placing", [])} if adopt else {}
        here = promised([path for path in (dict.fromkeys([*_placed_here(top), *placing]) if adopt else ())
                         if path not in named and _name_here(path) not in declared], held)["eligible"]
    except (OSError, ValueError) as exc:  # not all listed or read: none of it is taken for absent; a later try lists it
        here, placing = [], {}
        out.update(state="local_write_failed", code=errno_name(exc), note=f"what {top} holds could not all be listed")
    for kind, size, path in sorted([*walked["items"], *(("f", None, path) for path in here)], key=lambda row: row[2]):
        if _under(path, held):
            continue
        try:  # what is here already: declared, or placed by an earlier return that wrote no row
            found = (_kept_here(top, path, kept.get(path) or placing.get(path), path in placing) if path in kept
                     or adopt and not exclude_reason_by_name(path, environments)
                     and (path in placing or not _like_scratch(path)) else None)
        except OSError as exc:  # its bytes here could not be read: never written over, and a later try asks again
            out.update(state="local_write_failed", code=errno_name(exc))
            out["unreturned"].append(owed(path, size if kind == "f" else None, f"unreadable here ({errno_name(exc)})"))
            continue
        if found:  # the same bytes there, or those an earlier return placed: it settles, never asked again
            out["settled"].append(path)
            if path not in kept:  # ``adopted``: its row waits for ``keep_manifest``, its bytes counted once
                out["adopted"][path] = kept[path] = found
                budget.spend(found["bytes"])
        elif path in kept and (kind != "f" or size != kept[path].get("bytes")):  # never over its declared version
            out["unreturned"].append(owed(path, size if kind == "f" else None, _NOT_DECLARED))
        elif reason := exclude_reason_by_name(path, environments):
            out["kept_by_rule"].append({"path": path, "reason": reason})
        elif path in named and found is not False:  # one its ``placing`` row names, unread here, is not asked for
            items.append((kind, size, path))
        elif path not in placing or found is False:  # listed here or named by its row, and not proven again: not whole
            out.update(state="local_write_failed", code="returned_output_unproven",
                       note=f"{path[:200]} was listed here but could not be proven again as it was")
    out["unreturned"] = [item for item in out["unreturned"] if item["path"] not in out["adopted"]]  # here: owed no more
    total, room = _STREAM_END, budget.room()  # the archive's end and blocking, then each file's allowance
    held_here = [_name_here(root) for root in held]  # another spelling of the run's evidence lands in it here
    twins = same_name_here((path, False) for *_rest, path in items) | {
        path for *_rest, path in items if _under(_name_here(path), held_here)}  # each owed once, unsized, never asked
    out["unreturned"] += [owed(path, None, _SAME_NAME) for path in dict.fromkeys(row[2] for row in items)
                          if path in twins]
    for kind, size, path in items:
        if path in twins:
            continue
        why = (_KIND_REASONS[kind] if kind != "f" else local_path_problem(top, path)
               or (_UNPROVEN if adopt and path not in kept and _like_scratch(path) and os.path.lexists(top / path) else "")
               or ("larger than 5 MiB" if size > IGNORED_FILE_MAX else "")
               or (budget.short()[2] if total + _allowance(path, size) > room else ""))
        if why:
            out["unreturned"].append(owed(path, size if kind == "f" else None, why))
        else:
            chosen[path] = size
            total += _allowance(path, size)
    if walked["state"] != "listed":  # nothing is read after a walk that stopped: what it named whole waits, sized
        return stopped(out, chosen, walked, f"not read from the host ({walked.get('code') or walked['state']})")
    if not chosen:
        return out
    what = "Reading the run's ignored outputs"
    archive = capture_dir / f".remote_ignored.{os.getpid()}.tar"
    names = b"".join(path.encode("utf-8", "surrogateescape") + b"\0" for path in chosen)
    setup, producer = stream_producer()
    script = (host_way(*way) + f"V={shlex.quote(_VERIFY)}; export V; " + setup
              + bounded("xargs -0 sh -c \"$V\" sh | " + producer, total))
    try:
        capture_dir.mkdir(parents=True, exist_ok=True)
        with open(archive, "wb") as sink_file:
            sink = CappedSink(sink_file, total)
            answer = host_step(host, script, sink, what, feed=lambda stdin: stdin.write(names))
        if sink.error:
            return stopped(out, chosen, {"state": "local_write_failed", "code": sink.error},
                           f"not written here ({sink.error})")
        if sink.over:
            return stopped(out, chosen, {"state": "refused", "code": "ignored_stream_over_listing", "note": "The host "
                           "sent more than the listed files hold."}, "changed on the host after it was listed")
        if answer.code:
            failure = host_failure(answer, what)
            return stopped(out, chosen, failure, f"not read from the host ({failure['code']})")
        return _verify_and_place(out, archive, top, chosen, budget, kept if adopt else None)
    except ClaudexorUnavailable as exc:
        return stopped(out, chosen, {"state": "unreachable", "code": exc.code, "note": str(exc)},
                       f"not read from the host ({exc.code})")
    except OSError as exc:
        return stopped(out, chosen, {"state": "local_write_failed", "code": errno_name(exc), "note": str(exc)[:300]},
                       f"not written here ({errno_name(exc)})")
    finally:
        archive.unlink(missing_ok=True)


def _verify_and_place(out: Dict[str, Any], archive: pathlib.Path, top: pathlib.Path, chosen: Mapping[str, int],
                      budget: ReturnBudget, kept: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Every member must be a file asked for, once (a hard link to one already in the stream counts as its copy, one
    framed under several names waits by name); anything else refuses the stream whole before a file moves. Then each
    asked file is placed, or named a debt; one its caller declared (``kept``) is placed only as that declared version,
    never another, and a capture's other one (``kept`` given) never over what is already there."""
    fresh, kept = (set() if kept is None else set(chosen) - set(kept)), kept or {}
    records, short = scan_stream(archive)
    if short == "names":  # more names than were asked for can hold
        return stopped(out, chosen, {"state": "refused", "code": "ignored_member_unexpected"},
                       "the host's stream held what was not asked for")
    if short:
        return stopped(out, chosen, {"state": "refused", "code": "ignored_stream_unreadable", "note": short},
                       "not read whole from the host")
    sources: Dict[str, Optional[tuple]] = {}  # each name asked for -> (bytes, mode, offset) of the regular member
    for name, kind, size, mode, offset, link in records:  # holding it, None for one framed under several names
        name, target = name.removeprefix("./"), sources.get(link.removeprefix("./"))
        if name in sources or name not in chosen or not (kind in ("f", "n") or (kind == "h" and target)):
            return stopped(out, chosen, {"state": "refused", "code": "ignored_member_unexpected", "path": name[:300]},
                           "the host's stream held what was not asked for")
        sources[name] = (size, mode, offset) if kind == "f" else None if kind == "n" else target
    files = []
    for path, size in chosen.items():
        source = sources.get(path)
        if source is None:
            out["unreturned"].append(owed(path, size, _SEVERAL_NAMES if path in sources else "not read from the host: "
                                          "it changed, became unreadable or a link came on its way"))
        elif source[0] != size:
            out["unreturned"].append(owed(path, size, "changed on the host while it was read"))
        elif path in kept and file_digest(archive, source) != kept[path].get("sha256"):
            out["unreturned"].append(owed(path, size, _NOT_DECLARED))
        else:
            files.append((path, size, source[1], source[2]))
    if files:  # every name proven on the real folder before any file is placed; else none is, each waits by name
        top.mkdir(parents=True, exist_ok=True)
        if problem := patch_name_error(top, [row[0] for row in files]):
            out["unreturned"] += [owed(row[0], row[1], f"not placed: its folder here {problem[:200]}") for row in files]
            files = []
    if failure := _place_all(archive, top, files, budget, out, keep=fresh):
        return {**out, "state": "local_write_failed", "code": errno_name(failure), "note": str(failure)[:300]}
    return out


def file_return_receipt(facts: Mapping[str, Any]) -> Dict[str, Any]:
    """Project a completed return into the card's three separate file counts."""
    evidence = facts.get("evidence") if isinstance(facts.get("evidence"), Mapping) else {}
    return {"state": str(facts.get("state") or ""), "changed_files": facts.get("changed_files"),
            "ignored": facts.get("ignored_retained", len(facts.get("ignored_returned") or [])),
            "evidence_files": int(evidence.get("files") or 0), "at": time.time()}


def merge_return_receipt(record: dict, receipt: Mapping[str, Any], *, refresh_count: bool) -> bool:
    """Merge the card's full receipt or a late count update under the permission writer's lock.

    A count-only update cannot establish a receipt. A repeat that applies no new patch and gives the same
    displayed totals does not retime the last return; a late file's own timestamp remains authoritative.
    """
    previous = record.get("returned")
    if refresh_count and not isinstance(previous, dict):
        return False
    updated = {**(previous if refresh_count else {}), **receipt}
    if (not refresh_count and receipt.get("state") in ("already_applied", "no_changes")
            and isinstance(previous, dict) and "at" in previous
            and all(previous.get(key) == updated.get(key) for key in ("changed_files", "ignored", "evidence_files"))):
        updated["at"] = previous["at"]
    if updated == previous:
        return False
    record["returned"] = updated
    return True


def kept_outputs(capture_dir: pathlib.Path) -> Dict[str, Any]:
    """What a capture already keeps of its run's ignored outputs, as its ``RETURNED_MANIFEST`` declares them:
    ``{"folder", "files": {path: row}}``, ``folder`` ``None`` while it keeps none, and any ``placing`` rows (none kept
    yet: ``_place``). A manifest that exists but cannot be read raises (its ``OSError``, or ``ValueError`` when it is
    no such record), so what it declares is never read down to less, nor written over."""
    path = pathlib.Path(capture_dir) / RETURNED_MANIFEST
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"folder": None, "files": {}}
    rows, pending = (record.get("files"), record.get("placing", [])) if isinstance(record, dict) else (None, None)
    if not isinstance(rows, list) or not isinstance(pending, list) or not isinstance(
            record.get("folder", 0), str if rows else (str, type(None))) or not all(  # null until a file is kept
            isinstance(row, dict) and isinstance(row.get("path"), str) and plain_relative(row["path"])
            and isinstance(row.get("bytes"), int) and isinstance(row.get("sha256"), str) for row in [*rows, *pending]):
        raise ValueError(f"{path} is not a record of the outputs kept there")
    if "receipt" in record and not isinstance(record["receipt"], dict):
        raise ValueError(f"{path} has no readable full return receipt")
    return {**record, "files": {row["path"]: dict(row) for row in rows}}


def _write_return_manifest(base: pathlib.Path, declared: Mapping[str, Any]) -> None:
    from ouroboros.utils import atomic_write_json

    files, placing = declared["files"], declared.get("placing")  # a pending row ends once its file has its own row
    atomic_write_json(base / RETURNED_MANIFEST, {**declared, "files": [files[key] for key in sorted(files)], **(
        {} if placing is None else {"placing": [row for row in placing if row["path"] not in files]})})


def _return_time(value: Any) -> Optional[float]:
    return value if type(value) in (int, float) and 0 < value < float("inf") else None


def card_return_receipt(capture_dir: pathlib.Path, legacy: Any = None) -> Optional[dict]:
    """Project one capture's delivery receipt, not a verification time. Legacy complete receipts still read."""
    try:
        declared = kept_outputs(capture_dir)
    except (OSError, ValueError):
        return None
    complete = declared.get("receipt") or (legacy if isinstance(legacy, Mapping) else None)
    files = declared["files"]
    outputs_at = _return_time(declared.get("outputs_at"))
    if complete is None and not files:
        return None
    known = dict(complete) if complete else {"state": "outputs_returned", "changed_files": None, "evidence_files": None}
    counted = len(files) if declared["folder"] is not None else known.get("ignored")
    full_at = _return_time(known.get("at"))
    if "receipted_outputs" in declared:
        # A complete receipt may intentionally say unknown even when an earlier ordinary file is dated.
        # Only a later output (recorded before its debt clears) can then establish the last delivery.
        at = outputs_at if counted != declared["receipted_outputs"] else full_at
    else:  # legacy manifests/permissions did not record the output count beside the full receipt
        if not declared.get("receipt") and counted != known.get("ignored"):
            full_at = None
        at = max((value for value in (full_at, outputs_at) if value), default=None)
    return {**known, "ignored": counted, "at": at}


def record_full_return(capture_dir: pathlib.Path, folder: str, invocation: str, facts: Mapping[str, Any]) -> None:
    """Complete the capture's card receipt, without re-timing an unchanged result or an already-applied patch."""
    with _held(invocation):
        declared = kept_outputs(capture_dir)
        receipt = file_return_receipt(facts)
        receipt.pop("ignored")  # the file declarations, not this snapshot, own the output count
        earlier = declared.get("receipt") or {}
        evidence = facts.get("evidence") or {}
        digest, identity, outputs = evidence.get("sha256"), evidence.get("identity"), len(declared["files"])
        # the same evidence by what it held, whichever envelope brought it; a receipt from before identities were
        # kept by its stream's own digest, which only the envelope that wrote it gives again
        same = (declared["evidence_identity"] == identity if "evidence_identity" in declared
                else declared.get("evidence_sha256", digest) == digest)
        outputs_at = _return_time(declared.get("outputs_at"))
        earlier_outputs = declared.get("receipted_outputs", outputs)
        if receipt["state"] != "applied":
            at = _return_time(evidence.get("delivered_at"))
            if facts.get("new_ignored_outputs"):
                at = outputs_at  # ordinary outputs are placed after evidence
            elif at is None:
                if not receipt["changed_files"] and not receipt["evidence_files"]:
                    at = outputs_at
                elif earlier and same and all(
                        earlier.get(key) == receipt[key] for key in ("changed_files", "evidence_files")):
                    at = outputs_at if earlier_outputs != outputs else _return_time(earlier.get("at"))
            receipt["at"] = at
        updated = {**declared, "folder": folder if declared["folder"] is None else declared["folder"],
                   "receipt": receipt, "receipted_outputs": outputs, "evidence_sha256": digest,
                   "evidence_identity": identity, **({"placing": []} if declared.get("placing") else {})}  # all ended
        if updated != declared:
            _write_return_manifest(capture_dir, updated)


def keep_manifest(capture_dir: pathlib.Path, back: Dict[str, Any], folder: str, invocation_id: str) -> Dict[str, Any]:
    """``back`` once the capture's ``RETURNED_MANIFEST`` names each file it returned into ``RETURNED_DIRNAME`` (its
    bytes, sha256 and mode as they are there now) and each it ``adopted`` there, beside every row the manifest already
    declares, which stays as it is: the manifest is read again under the session's lock (``_held``), and its
    ``folder`` (where the host copy's Git root sits in the local copy) is the one it first named. It is written before
    any of their debts ends, and dated (``outputs_at``) only by a file newly returned: when an adopted one came is not
    known. A manifest that cannot be read is never written over: then, as when it cannot be written, each such file
    stays a debt and this return stops (``local_write_failed``)."""
    if not back["returned"] and not back.get("adopted"):
        return back
    base = pathlib.Path(capture_dir)
    try:
        made = dict(back.get("adopted") or {})
        for name in back["returned"]:
            info = os.lstat(base / RETURNED_DIRNAME / name)
            made[name] = {"path": name, "bytes": info.st_size, "sha256": file_digest(base / RETURNED_DIRNAME / name),
                          "mode": stat.S_IMODE(info.st_mode)}
        with _held(invocation_id):
            declared = kept_outputs(base)
            if made.keys() - declared["files"].keys():
                _write_return_manifest(base, {**declared, "files": {**made, **declared["files"]},
                    "folder": folder if declared["folder"] is None else declared["folder"],
                    "outputs_at": time.time() if set(back["returned"]) - declared["files"].keys() else None})
    except (OSError, ValueError) as exc:
        code = errno_name(exc) if isinstance(exc, OSError) else "returned_manifest_unreadable"
        return stopped({**back, "returned": [], "settled": [name for name in back["settled"] if name.endswith("/")]},
                       dict.fromkeys([*back["returned"], *(back.get("adopted") or ())]),
                       {"state": "local_write_failed", "code": code}, f"not recorded here ({code})")
    return back


def retained_output_count(capture_dir: pathlib.Path, settled: Iterable[str]) -> Optional[int]:
    """Count declared outputs whose bytes are here; reuse this return's checks and read only the other declarations."""
    try:  # a manifest, or a declared file here, that cannot be read leaves the count unknown
        rows, verified, top = kept_outputs(capture_dir)["files"], set(settled), capture_dir / RETURNED_DIRNAME
        return sum(name in verified or _kept_here(top, name, row) is not None for name, row in rows.items())
    except (OSError, ValueError):
        return None


_SHOWN = 20  # the kept outputs a capture block names one by one; its manifest names them all


def returned_outputs(capture_dir: pathlib.Path, read_prefix: str, invocation_id: str = "") -> Dict[str, Any]:
    """What a capture block says of its run's kept ignored outputs (``{}`` while it keeps none and none waits for room
    here): ``returned_outputs`` with their ``count`` and up to ``_SHOWN`` ``files`` as the manifest declares them, each
    with the artifact-store path its readers open (``read``, under ``read_prefix``) and its ``artifact``; the
    manifest's own ``manifest_read``; and ``waiting_for_room``, those still on the host only for room here, which the
    reconcile sweep brings into this capture. A manifest that cannot be read is said so (``unreadable``), never none."""
    waiting = len(waiting_for_room(invocation_id)) if invocation_id else 0
    try:
        declared: Optional[Dict[str, Any]] = kept_outputs(capture_dir)
    except (OSError, ValueError):
        declared = None
    if declared is not None and not declared["files"] and not waiting:
        return {}
    base = pathlib.Path(capture_dir)
    shown: Dict[str, Any] = {"waiting_for_room": waiting,
                             "note": "The run's Git-ignored outputs, kept in its capture: read each by its read path."}
    if declared is None or declared["folder"] is not None:
        shown.update(manifest_read={"root": "artifact_store", "path": f"{read_prefix}/{RETURNED_MANIFEST}"},
                     manifest_artifact=str(base / RETURNED_MANIFEST))
    if declared is None:
        return {"returned_outputs": {**shown, "unreadable": True}}
    rows = [declared["files"][key] for key in sorted(declared["files"])]
    shown.update(count=len(rows), folder=declared["folder"], files=[
        {"path": row["path"], "bytes": row["bytes"], "sha256": row["sha256"],
         "read": {"root": "artifact_store", "path": f"{read_prefix}/{RETURNED_DIRNAME}/{row['path']}"},
         "artifact": str(base / RETURNED_DIRNAME / row["path"])} for row in rows[:_SHOWN]])
    return {"returned_outputs": shown}


def place_evidence(archive: pathlib.Path, local: pathlib.Path, folder: str, budget: ReturnBudget,
                   stopped_by: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The run's evidence stream placed under ``local``: its regular files of a plain name up to ``EVIDENCE_FILE_MAX``
    are placed; links, other entries, larger files, names not plain here and entries this computer would not keep
    apart (``same_name_here``, the folder itself one; each such name once, unsized) are ``gaps``. What did not come
    back is ``unreturned`` (gaps included), what did ``returned`` (``files`` of them, ``bytes`` theirs). A member
    outside ``folder``, a stream that cannot be read on, or a local entry on any file's way refuses the whole return
    before anything moves (``evidence_member_outside``, ``evidence_stream_unreadable``, ``evidence_local_conflict``),
    and every name read whole before it still waits (``stopped``), as under ``stopped_by``, the fact of a step that
    stopped after its stream began (nothing is placed then). ``whole``: every member was read, so the folder's
    own debt ends; else the folder itself waits too, unsized (also past ``LISTING_MAX`` bytes of names). ``identity``
    is what the stream held, whichever envelope brought it (``_identity``), the fact a later receipt is compared by."""
    records, short = scan_stream(archive)
    out: Dict[str, Any] = {"returned": [], "settled": [], "unreturned": []}
    files: List[tuple] = []
    refusal: Dict[str, Any] = dict(stopped_by or {})  # a stopped step's own fact: no refusal word replaces it
    for index, (name, *_rest) in enumerate(records):
        parts = pathlib.PurePosixPath(name).parts
        if not parts or parts[0] != folder or ".." in parts:  # not the run's evidence: never named, nothing after it
            refusal = refusal or {"state": "refused", "code": "evidence_member_outside", "path": name[:300]}
            records = records[:index]
            break
    twins = same_name_here([(folder, True), *((name, kind == "d") for name, kind, *_rest in records)])
    out["unreturned"] += [owed(name, None, _SAME_NAME) for name in dict.fromkeys(
        name for name, kind, *_rest in records if kind != "d") if name in twins]
    for name, kind, size, mode, offset, _link in records:
        if kind == "d" or name in twins:
            continue
        if kind == "f" and size > EVIDENCE_FILE_MAX:
            out["unreturned"].append(owed(name, size, "larger than 50 MiB"))
        elif kind != "f":
            out["unreturned"].append(owed(name, None, "evidence_symlink" if kind == "l" else _SEVERAL_NAMES
                                          if kind in ("h", "n") else "unsupported_entry_type"))
        elif not plain_relative(name):
            out["unreturned"].append(owed(name, size, "its name is not a plain path here"))
        else:
            files.append((name, size, mode, offset))
    whole = not refusal and not short
    if short == "names":
        out["unreturned"].append(owed(folder + "/", None, f"more entries than one return names (over {LISTING_MAX} "
                                      "bytes)"))
    elif short and not refusal:
        refusal = {"state": "refused", "code": "evidence_stream_unreadable", "note": short}
    for name, *_rest in [] if refusal else files:  # nothing moves while any local entry on the way is not as it must be
        if local_path_problem(local, name):
            refusal = {"state": "refused", "code": "evidence_local_conflict",
                       "path": (pathlib.Path(local) / name).as_posix()}
            break
    if not refusal and files and (problem := patch_name_error(local, [row[0] for row in files])):
        refusal = {"state": "refused", "code": "evidence_local_conflict", "note": problem[:300]}
    facts = {**({"gaps": list(out["unreturned"])} if out["unreturned"] else {}), "whole": whole}
    if refusal:
        why = "not read from the host" if stopped_by else "not brought back: the return was refused"
        return {**stopped(out, {name: size for name, size, *_ in files}, refusal, f"{why} ({refusal['code']})",
                          [] if whole else [folder + "/"]), "files": 0, "bytes": 0, **facts}
    facts["identity"] = _identity(archive, records)
    failure = _place_all(archive, local, files, budget, out, date_evidence=True)
    placed = set(out["returned"])
    facts.update(files=len(placed), returned=out["returned"], unreturned=out["unreturned"],
                 bytes=sum(size for name, size, *_ in files if name in placed))
    if "delivered_at" in out:
        facts["delivered_at"] = out["delivered_at"]
    if failure:
        return {"state": "local_write_failed", "code": errno_name(failure), **facts}
    return {"state": "returned", **facts}


def bound_copy(binding: Any, local: pathlib.Path, top: Optional[pathlib.Path]) -> pathlib.Path:
    """The local folder the staged copy represents, from the producer's recorded root and lexical components.
    A subfolder investigation's checking basis stays here. Only an explicitly bound whole copy travels whole.
    Both staging and return use this rule; neither an enclosing Git root nor an unknown provenance grants it."""
    from ouroboros.confined_files import confined_directory
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    fact = binding if isinstance(binding, dict) else {}
    root, parts, kind = pathlib.Path(str(fact.get("copy_root") or "")), fact.get("folder"), fact.get("provenance")
    if (kind not in ("copy", "start_folder") or not fact.get("snapshot_id") or not root.is_absolute()
            or root.is_symlink() or not isinstance(parts, list) or (kind == "start_folder" and not parts)):
        raise ClaudexorUnavailable("remote_snapshot_mismatch", "This start did not name its prepared copy.")
    try:
        with confined_directory(root, parts):
            pass
    except (OSError, TypeError, ValueError) as exc:
        raise ClaudexorUnavailable("remote_snapshot_mismatch",
                                   "The starting folder is not a real directory in this copy.") from exc
    if top is None or root.resolve() != top or root.joinpath(*parts).resolve() != local:
        raise ClaudexorUnavailable("remote_snapshot_mismatch",
                                   "This run's working folder does not belong to its prepared copy.")
    return local if kind == "start_folder" else top


def file_digest(path: pathlib.Path, member: Optional[tuple] = None) -> str:
    """The sha256 of a file, or of one stream ``member``'s bytes in it (``(bytes, mode, offset)``; empty when they are
    cut short), read in pieces."""
    digest, left = hashlib.sha256(), -1 if member is None else member[0]  # -1: on to the file's end
    with open(path, "rb") as source:
        source.seek(0 if member is None else member[2])
        while left and (chunk := source.read(1024 * 1024 if left < 0 else min(left, 1024 * 1024))):
            digest.update(chunk)
            left -= len(chunk) if left > 0 else 0
    return "" if left > 0 else digest.hexdigest()


def patch_facts(path: pathlib.Path) -> Tuple[str, int, int]:
    """``(sha256, bytes, changed files)`` of a result patch, read in pieces: a file is each line that starts with
    ``diff --git ``."""
    marker = b"diff --git "
    digest, size, count, carry = hashlib.sha256(), 0, 0, b"\n"
    with open(path, "rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
            view = carry + chunk
            count += view.count(b"\n" + marker)
            carry = view[-len(marker):]  # a whole marker never fits in it, so none counts twice
    return digest.hexdigest(), size, count


_FILE_HEADS = re.compile(rb"\n(diff --git |deleted file mode |rename from |copy from )")


def patch_deletions(path: pathlib.Path) -> Optional[List[bool]]:
    """Whether each file of a result patch, in its order, is deleted by it (``deleted file mode`` in its header), read
    in pieces as ``patch_facts`` reads it; ``None`` when one is renamed or copied, which the collector's patch never
    does (``--no-renames``: a moved file is a deletion and a creation, a changed type both of one path). Only the start
    of a line is read: no line of a hunk or of binary data starts with these words."""
    files: List[bool] = []
    carry = b"\n"
    with open(path, "rb") as source:
        while chunk := source.read(1024 * 1024):
            view = carry + chunk
            for head in _FILE_HEADS.finditer(view):
                if head.end() <= len(carry):
                    continue  # read whole with the piece before
                if head.group(1) == b"diff --git ":
                    files.append(False)
                elif head.group(1) == b"deleted file mode " and files:
                    files[-1] = True
                else:
                    return None
            carry = view[-18:]  # one byte short of the longest head, so no head is read twice
    return files


def _fold_candidates(children: List[str]) -> List[str]:
    by_lower: Dict[str, List[str]] = {}
    for name in children:
        by_lower.setdefault(name.lower(), []).append(name)
    return ([name for group in by_lower.values() if len(group) > 1 for name in group]
            if all(name.isascii() and "~" not in name for name in children) else
            children if len(children) > 1 else [])


def _probe_siblings(probe_dir: pathlib.Path, candidates: Iterable[str]) -> str:
    """Create ``candidates`` with ``O_CREAT | O_EXCL`` in a private temporary folder under ``probe_dir``; return the
    first component spelling that collided, or ``""`` when every spelling stayed apart."""
    from ouroboros.confined_files import native_name

    items = list(candidates)
    if not all(native_name(name) for name in items):
        raise OSError(errno.EINVAL, "not a native entry name")
    with tempfile.TemporaryDirectory(prefix=_PROBES, dir=probe_dir) as made:
        folder = pathlib.Path(made)
        for name in items:
            try:
                os.close(os.open(folder / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except FileExistsError:
                return name
    return ""


def patch_name_error(top: pathlib.Path, names: Iterable[str], *, must_exist: bool = False,
                     verify_after: Optional[List[str]] = None) -> str:
    """Why a result patch's paths may not stay apart on ``top``'s volume ("" when they do): every component passes
    ``confined_files.native_name`` before any path join and is checked against existing differently-spelled entries
    under ``top`` (coexisting exact spellings need no probe or write); remaining candidate components are probed under
    the deepest existing real folder and recorded in ``verify_after`` for exact coexistence checks (``must_exist``)."""
    from ouroboros.confined_files import native_name

    root, unprovable = pathlib.Path(top), _UNPROVABLE
    entries_cache: Dict[Tuple[str, ...], Set[str]] = {}
    real_dirs: Dict[Tuple[str, ...], pathlib.Path] = {(): root}
    children_by_parent: Dict[Tuple[str, ...], List[str]] = {}
    first_path: Dict[Tuple[Tuple[str, ...], str], str] = {}
    for rel in dict.fromkeys(name for name in names if name):
        parts = tuple(rel.split("/"))
        if not all(native_name(part) for part in parts):
            return f"names {rel[:200]!r}"
        cur: Optional[pathlib.Path] = root
        for index, part in enumerate(parts):
            parent = parts[:index]
            if (parent, part) not in first_path:
                children_by_parent.setdefault(parent, []).append(part)
                first_path[(parent, part)] = rel
            if cur is None:
                if must_exist:
                    return f"did not keep exact entry {rel[:200]!r} on disk"
                continue
            if index < len(parts) - 1 and (known := real_dirs.get(parts[:index + 1])) is not None:
                cur = known
                continue
            nxt = cur / part
            try:
                info = os.lstat(nxt)
            except FileNotFoundError:
                if must_exist:
                    return f"did not keep exact entry {rel[:200]!r} on disk"
                cur = None
                continue
            except OSError:
                return unprovable
            if (entries := entries_cache.get(parent)) is None:
                try:
                    entries = entries_cache.setdefault(parent, set(os.listdir(cur)))
                except OSError:
                    return unprovable
            if part not in entries:
                shown = f"{rel[:200]!r}" if rel == part else f"{rel[:200]!r} ({part[:120]!r})"
                return f"names {shown}, which this copy's volume keeps as one entry with an existing path"
            redirected = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            cur = nxt if index < len(parts) - 1 and stat.S_ISDIR(info.st_mode) and not redirected else None
            if cur is not None:
                real_dirs[parts[:index + 1]] = cur
    if must_exist:
        return ""
    for parent, children in children_by_parent.items():
        candidates = _fold_candidates(children)
        present = entries_cache.get(parent) if parent in real_dirs else None
        if len(candidates) < 2 or (present is not None and set(candidates) <= present):
            continue
        if verify_after is not None:
            verify_after.extend("/".join((*parent, name)) for name in candidates)
        probe_dir = next((real_dirs[parent[:d]] for d in range(len(parent), 0, -1) if parent[:d] in real_dirs), root)
        try:
            hit = _probe_siblings(probe_dir, candidates)
        except OSError:
            return unprovable
        if hit:
            rel = first_path[(parent, hit)]
            shown = f"{rel[:200]!r}" if rel == hit else f"{rel[:200]!r} ({hit[:120]!r})"
            return f"names {shown}, which this copy's volume keeps as one entry"
    return ""


# --- the host copy waits for what did not come back -----------------------------------------------------------------

def _hold_path(invocation_id: str, root: Any = None) -> pathlib.Path:
    from ouroboros import config

    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(invocation_id))[:120]
    return pathlib.Path(root if root is not None else config.DATA_DIR) / "state" / "remote_holds" / f"{safe}.json"


_UNREAD = "the record of the files still there could not be read"


class UnreadableHold(OSError):
    """A session's debt record that exists but is not a list of file records (``errno_name``: ``UnreadableHold``)."""


@contextlib.contextmanager
def _held(invocation_id: str, root: Any = None) -> Iterator[None]:
    """The lock under which this session's record, and its capture's ``RETURNED_MANIFEST``, are read and changed, so a
    return and the owner's release never write over what the other has not read; ``OSError`` when it is not had."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    lock = _hold_path(invocation_id, root).with_suffix(".lock")
    handle = acquire_exclusive_file_lock(lock, timeout_sec=5.0, owner_aware_stale=True)
    if handle is None:
        raise OSError(errno.EBUSY, "the record of the files still on the host is in use")
    try:
        yield
    finally:
        release_exclusive_file_lock(lock, handle)


def _recorded(invocation_id: str, root: Any = None) -> Tuple[List[dict], Optional[List[dict]], Optional[dict]]:
    """The files recorded as waiting ([] when none are), those the owner let go (``None`` before any ``release``) and
    the spend the session's whole return confirmed (``note_spent``; ``None`` while none is, or it is no such spend).
    A record that exists but cannot be read raises its own ``OSError``, or ``UnreadableHold`` when it is not JSON or
    either list holds anything but file records: a record is never read down to fewer debts or decisions than it
    holds."""
    path = _hold_path(invocation_id, root)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [], None, None
    except ValueError as exc:  # not UTF-8 text, or not JSON
        raise UnreadableHold(_UNREAD) from exc
    lists = [record.get(key, [] if key == "released" else None) if isinstance(record, dict) else None
             for key in ("files", "released")]
    if not all(isinstance(rows, list) and all(isinstance(item, dict) and isinstance(item.get("path"), str)
                                              for item in rows) for rows in lists):
        raise UnreadableHold(_UNREAD)
    spent = record.get("spent")
    spent = spent if isinstance(spent, dict) and all(
        type(spent.get(key)) is int and spent[key] >= 0 for key in ("bytes", "kept")) else None
    return ([dict(item) for item in lists[0]], [dict(item) for item in lists[1]] if "released" in record else None,
            spent)


def _let_go(path: str, gone: Iterable[Mapping[str, Any]]) -> bool:
    """Whether the owner let ``path`` go already: their ``release`` named it, a folder above it, or the copy's whole
    unlisted rest (``UNLISTED``)."""
    return any(str(row["path"]) in (path, UNLISTED)
               or (str(row["path"]).endswith("/") and path.startswith(str(row["path"]))) for row in gone)


def record_unreturned(invocation_id: str, files: List[Mapping[str, Any]], root: Any = None, *,
                      settled: Iterable[str] = ()) -> None:
    """Join ``files`` to what of this session waits on the host. An earlier entry ends only when this return
    ``settled`` it: a fresh listing without it proves nothing. A name the owner already let go (``release``) is not
    recorded again and their decision stays in the record; every other name is, and holds. A record that cannot be
    read is never rewritten (it keeps holding): while this return has a name to record or settle, the read's
    ``OSError`` (``UnreadableHold`` for what is not a list of file records) is raised, as the lock's or a write's is,
    so the caller keeps the capture owed with the names it knows and goes no further."""
    from ouroboros.utils import atomic_write_json

    done = {str(path) for path in settled}
    if not files and not done:
        return  # nothing to record or settle: the record stays as it is
    with _held(invocation_id, root):
        earlier, gone, spent = _recorded(invocation_id, root)
        waiting = {str(item.get("path") or ""): item for item in earlier if str(item.get("path") or "") not in done}
        waiting.update({str(item["path"]): dict(item) for item in files if not _let_go(str(item["path"]), gone or ())})
        path = _hold_path(invocation_id, root)
        if not waiting and gone is None:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, {"invocation_id": str(invocation_id), "files": [waiting[key] for key in sorted(waiting)],
                                 **({"released": gone} if gone is not None else {}),
                                 **({"spent": spent} if spent is not None else {})})


def unreturned(invocation_id: str, root: Any = None) -> List[dict]:
    """The files waiting on the host for this session; an unreadable record is one entry saying so (it holds)."""
    try:
        return _recorded(invocation_id, root)[0]
    except OSError:
        return [owed("", None, _UNREAD)]


def hold(invocation_id: str, root: Any = None) -> str:
    """``files_not_returned`` while a file of this session waits on the host (or its record is unreadable); "" else."""
    return "files_not_returned" if unreturned(invocation_id, root) else ""


def release(invocation_id: str, root: Any = None) -> int:
    """The owner's Let them go for this session: every row its record holds at this moment, read under the lock (a
    file, a folder not read whole, the copy's unlisted rest), becomes the record's ``released``, so no later return
    records those names again (``record_unreturned``); a second press adds what was recorded since, and with nothing
    waiting it changes nothing, so no name not yet recorded is let go. Returns how many rows it let go, never how many
    files are gone: nothing is removed on the host here, and the copy goes only when the reconcile sweep retires it
    once nothing else holds it (``REMOTE_COPY_RETIRED``). A record that cannot be read may hold earlier decisions, so
    it is never written over or removed: its ``UnreadableHold`` is raised, as a busy lock's or a failed write's
    ``OSError`` is, and nothing is let go."""
    from ouroboros.utils import atomic_write_json

    with _held(invocation_id, root):
        waiting, gone, spent = _recorded(invocation_id, root)
        if waiting:
            atomic_write_json(_hold_path(invocation_id, root), {
                "invocation_id": str(invocation_id), "files": [], "released": [*(gone or []), *waiting],
                **({"spent": spent} if spent is not None else {})})
        return len(waiting)


def note_spent(invocation_id: str, spent: int, capture_dir: pathlib.Path, root: Any = None) -> None:
    """Confirm, once a run's whole result came home, what this session's return spent on this Mac (``spent``) and
    what its capture then kept of the ignored outputs, in the record of what still waits (nothing waits: nothing to
    note): a later return of what waited for room starts its allowance there (``_capture_budget``). With nothing
    waiting only for room there is nothing to note; else a record or manifest that cannot be read, or a lock or write
    that fails, raises (``OSError``, ``ValueError``), so the caller keeps the capture owed and asks again, never
    finishing it with what waits for room unaccounted."""
    from ouroboros.utils import atomic_write_json

    with _held(invocation_id, root):
        files, gone, _earlier = _recorded(invocation_id, root)
        if waiting_for_room(invocation_id, root, files):
            kept = sum(int(row["bytes"]) for row in kept_outputs(capture_dir)["files"].values())
            atomic_write_json(_hold_path(invocation_id, root), {
                "invocation_id": str(invocation_id), "files": files,
                **({"released": gone} if gone is not None else {}), "spent": {"bytes": int(spent), "kept": kept}})


def ignored_output_debts(back: Mapping[str, Any]) -> List[dict]:
    """Record which room debts passed the ordinary output selection, never the parallel evidence return."""
    return [{**item, "retry_ignored_output": True} if item.get("reason") == NO_ROOM else item
            for item in back["unreturned"]]


def waiting_for_room(invocation_id: str, root: Any = None, rows: Optional[List[dict]] = None) -> List[dict]:
    """Ordinary output debts waiting only for local room; unknown legacy ownership stays conservative."""
    rows = [item for item in (unreturned(invocation_id, root) if rows is None else rows) if item.get("reason") == NO_ROOM
            and isinstance(item.get("bytes"), int) and not str(item.get("path") or "/").endswith("/")]
    if not rows:
        return rows
    from ouroboros.delegate_start_instructions import EVIDENCE_DIRNAME
    from ouroboros.review_checking import _IGNORED_EVIDENCE_DIRS

    views = {EVIDENCE_DIRNAME, *_IGNORED_EVIDENCE_DIRS}
    return [item for item in rows if item.get("retry_ignored_output") is True
            or not views & set(str(item["path"]).split("/"))]


def _capture_budget(drive_root: Any, row: Any) -> Tuple[pathlib.Path, Dict[str, Any], Optional[ReturnBudget]]:
    """A captured run's capture folder, what it keeps (``kept_outputs``) and its session's budget: the spend its whole
    return confirmed (``note_spent``) and what the capture kept since, each counted once. No budget (``None``) while
    no spend is confirmed: the one allowance is never widened from what is not known."""
    from ouroboros import delegate_custody as custody

    cap = custody.delegated_capture_dir(drive_root, row.task_id, custody.capture_key(row))
    declared, spent = kept_outputs(cap), _recorded(str(row.invocation_id))[2]
    if spent is None:
        return cap, declared, None
    budget = ReturnBudget(cap)
    since = sum(int(item["bytes"]) for item in declared["files"].values()) - spent["kept"]
    budget.spend(spent["bytes"] + max(0, since))
    return cap, declared, budget


def room_for_waiting(drive_root: Any, row: Any) -> bool:
    """Whether this Mac has room now, within the session's allowance beside what its capture keeps, for one of a
    captured run's files that wait on its host only for room (``waiting_for_room``); nothing on the host is read."""
    waiting = waiting_for_room(str(row.invocation_id))
    if not waiting:
        return False
    cap, declared, budget = _capture_budget(drive_root, row)
    if budget is None:
        return False  # no confirmed spend: no room is assumed
    room, files = budget.room(), declared["files"]
    return any(_STREAM_END + _allowance(name, item["bytes"]) <= room
               or (name in files and _kept_here(cap / RETURNED_DIRNAME, name, files[name]))
               for item in waiting for name in (item["path"],))


def _home_prefix(row: Any) -> str:
    """Where a staged copy's Git root sits in its local copy, by the binding its start recorded (``bound_copy``): a
    starting folder's own path, else the copy's root."""
    event = getattr(row, "request_event", None) or {}
    fact = (event.get("request_shape") or {}).get("prepared_copy") or (event.get("request") or {}).get("_prepared_copy")
    parts = fact.get("folder") if isinstance(fact, dict) and fact.get("provenance") == "start_folder" else None
    return "/".join(parts) if isinstance(parts, list) and all(isinstance(part, str) for part in parts) else ""


def bring_waiting_home(drive_root: Any, row: Any) -> Dict[str, Any]:
    """Bring a captured run's files that wait on its host only for room here (``waiting_for_room``) into its capture's
    ``RETURNED_DIRNAME`` as ``remote_workspace.mirror_result`` brings them, under the run's disposition lock (the one
    its ordinary capture writes that capture under): one return of those names within what the session's allowance
    still holds (``_capture_budget``; none confirmed, none comes), a kept file settled only where its declared bytes
    are, the manifest before any debt ends (``keep_manifest``), then the record. Nothing else of the capture, the local
    copy or the run is touched, and no model runs. A return that stops settles only what came and what still waits
    keeps its reason, so it is asked again: ``{"state", "returned", "waiting"}`` (``waiting``: how many still wait only
    for room), with ``code`` when it stopped."""
    import posixpath

    from ouroboros import delegate_custody as custody
    from ouroboros import remote_workspace
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    invocation, lock, handle = str(row.invocation_id), None, None
    try:
        lock = custody.disposition_lock_path(drive_root, row)
        lock.parent.mkdir(parents=True, exist_ok=True)
        handle = acquire_exclusive_file_lock(lock, timeout_sec=1.0, owner_aware_stale=True)
        cap, declared, budget = _capture_budget(drive_root, row) if handle is not None else (None, {}, None)
        if handle is None or budget is None:  # its disposition is busy, or no spend was ever confirmed here
            back = {"state": "unread", "returned": [],
                    "code": "disposition_busy" if handle is None else "remote_spend_unconfirmed"}
        else:
            files = declared["files"]
            names = [item["path"] for item in waiting_for_room(invocation)]
            verified = [name for name in names if name in files and _kept_here(cap / RETURNED_DIRNAME, name, files[name])]
            remaining = [name for name in names if name not in verified]
            back = {"state": "returned", "returned": [], "unreturned": [], "settled": []}
            if remaining:
                host = remote_workspace._bound_host(row.engine_ref)
                remote_root = host["remote_root"]
                folder = remote_workspace.run_folder(remote_root, invocation)
                way = (remote_root, [*posixpath.relpath(folder, remote_root).split("/"), "work"])
                back = return_ignored(host, way, cap / RETURNED_DIRNAME, cap, remaining, budget, kept=files)
                back = keep_manifest(cap, back, _home_prefix(row), invocation)
            record_unreturned(invocation, ignored_output_debts(back) if back["state"] == "returned" else [],
                              settled=[*verified, *back["settled"]])
    except Exception as exc:  # the sweep goes on; this run is asked again after its pause
        code = getattr(exc, "code", "") or (errno_name(exc) if isinstance(exc, OSError) else type(exc).__name__)
        back = {"state": "unread", "returned": [], "code": str(code)}
    finally:
        if handle is not None:
            release_exclusive_file_lock(lock, handle)
    return {"state": back["state"], "returned": list(back["returned"]), "waiting": len(waiting_for_room(invocation)),
            **({"code": back["code"]} if back.get("code") else {})}


__all__ = ["EVIDENCE_FILE_MAX", "IGNORED_FILE_MAX", "LISTING_MAX", "MAC_FREE_FLOOR", "NO_ROOM", "RETURNED_DIRNAME",
           "RETURNED_MANIFEST", "TAR_READER_MISSING", "TOTAL_MAX", "UNLISTED", "ArtifactSink", "CappedSink",
           "PatchSink", "ReturnBudget", "UnreadableHold", "bound_copy", "bring_waiting_home", "errno_name",
           "evidence_too_large", "file_digest", "hold", "host_failure", "host_step", "ignored_output_debts",
           "keep_manifest", "kept_outputs", "list_added", "list_ignored", "list_unrepresentable", "local_path_problem",
           "not_returned", "note_spent", "owed", "patch_deletions", "patch_facts", "patch_name_error", "place_evidence",
           "plain_relative", "promised", "record_unreturned", "release", "retained_output_count", "retry_for",
           "return_ignored", "returned_outputs", "room_for_waiting", "same_name_here", "scan_frames", "scan_stream",
           "scan_tar", "stopped", "stream_producer", "tar_reader_missing", "unreturned", "waiting_for_room"]
