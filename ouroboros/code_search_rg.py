"""Ripgrep-backed search helper for the search_code tool.

This module is intentionally policy-agnostic: callers must post-filter every
returned path through Ouroboros's protected/secret gates before surfacing it.
"""

from __future__ import annotations

import base64
import bisect
import fnmatch
import json
import logging
import os
import pathlib
import re
import shutil
import stat
import subprocess
import time
from dataclasses import dataclass
from typing import Callable, Iterator, NamedTuple

# Files larger than this are skipped by search (binary blobs, vendored data).
MAX_FILE_SIZE_BYTES = 1024 * 1024  # 1 MB
# Hard ceiling on files per scan (the ripgrep walk, the container/packed scan and
# the Python fallback), so a search whose root resolves to a very large tree
# (e.g. ``user_files`` == ``/`` under a bench HOME=/) cannot walk unbounded.
MAX_SEARCH_FILES_SCANNED = 50000
# Per-rg-invocation argv length budget (chars). Targets are batched so a single
# rg command line stays well under the OS limit — Windows' CreateProcess caps at
# ~32767 chars, far below POSIX ARG_MAX — so many long paths cannot WinError-206.
_ARGV_CHAR_BUDGET = 28000
# Per-rg-invocation budget of file bytes. One call's output is held whole, and rg's JSON names EVERY match of a
# line it reports: a line of one-byte matches comes back 50 times its size, which no cap on lines bounds. An
# ordinary source tree fills the argv budget at about this size, so the bound costs it hardly any extra call.
_BATCH_BYTE_BUDGET = 8 * MAX_FILE_SIZE_BYTES
# One rg invocation runs no longer than this, however much of the search's own budget is left.
_RG_CALL_MAX_SEC = 60.0
# A matched line longer than this is shown as a window around its first match,
# with that window's read_file range, instead of whole: one long line (JSON,
# minified code) could otherwise push the match past a reader's delivery cut.
MATCH_WINDOW_CHARS = 240
_MATCH_WINDOW_LEAD = 60
NOT_UTF8_GAP = "the file is not valid UTF-8, which read_file cannot decode"
# What an answer, being UTF-8 text, cannot hold of a file name: Python keeps a POSIX name's undecodable bytes as these.
UNWRITABLE_NAME = re.compile(r"[\ud800-\udfff]")
# read_file's line ends on raw UTF-8 bytes: universal newlines, then str.splitlines.
_READ_LINE_ENDS = re.compile(rb"\r\n|[\n\r\x0b\x0c\x1c\x1d\x1e]|\xc2\x85|\xe2\x80[\xa8\xa9]")
# Both backends say this when they found nothing: a timed-out search is no authoritative "no matches".
DEADLINE_NOTE = (" Search stopped at the time budget before the whole tree was scanned — results "
                 "may be incomplete; narrow the path or glob, or raise OUROBOROS_SEARCH_CODE_WALL_SEC.")


def _search_wall_clock_sec() -> float:
    """Total wall-clock budget for one search_code call (the config SSOT getter).

    The file-count cap bounds memory but NOT time: a walk over a very large root
    (``user_files`` == ``/`` under a bench HOME) can traverse for minutes filtering
    non-matching files. The walk with its ripgrep batches, the container/packed scan
    and the Python fallback in tools/core.py share this ONE budget from one start
    time, so the WHOLE call is bounded, not each stage. Overridable for slow hosts.
    """
    from ouroboros.config import get_search_code_wall_sec

    return get_search_code_wall_sec()


def matches_include(name: str, pattern: str) -> bool:
    """Shared basename fnmatch syntax plus comma brace alternatives.

    Unbalanced braces and braces without commas remain literal. Resource
    policy is independent and still runs before any content read.
    """
    if not pattern:
        return True
    opening = pattern.find("{")
    while opening >= 0:
        closing = pattern.find("}", opening + 1)
        if closing < 0:
            break
        nested = pattern.rfind("{", opening, closing)
        choices = pattern[nested + 1:closing].split(",")
        if len(choices) > 1:
            return any(matches_include(name, pattern[:nested] + choice + pattern[closing + 1:])
                       for choice in choices)
        opening = pattern.find("{", closing + 1)
    return fnmatch.fnmatch(name, pattern)


def search_file_facts(path: pathlib.Path, *, virtual: bool = False, size: int | None = None) -> tuple[str, int]:
    """Typed reason a path is not searchable, or ``""``, and a searchable file's size, from one look (D3, capinv-447).

    Closed vocabulary (file-transport facts, not semantics): ``excluded_name``,
    ``symlink``, ``stat_error``, ``not_regular_file``, ``oversized``. Skips
    name-pattern excludes, oversized files, AND non-regular files — device
    nodes, FIFOs, sockets. ``/dev/zero`` and ``/proc`` pseudo-files report
    st_size 0 (so a size guard alone lets them through) and read_text() on
    them never terminates / grows memory without bound (the search_code OOM
    root cause when a root resolves to ``/``).
    """
    try:
        from ouroboros.code_intelligence import SEARCH_SKIP_GLOBS
    except Exception:
        SEARCH_SKIP_GLOBS = frozenset()
    name = path.name
    for glob_pat in SEARCH_SKIP_GLOBS:
        if fnmatch.fnmatch(name, glob_pat):
            return "excluded_name", 0
    if virtual:
        return ("oversized", 0) if size is not None and size > MAX_FILE_SIZE_BYTES else ("", size or 0)
    from ouroboros import work_domain

    if work_domain.is_work(path):  # a work file's own metadata through the confined descent, never followed
        try:
            st = work_domain.lstat(path)
        except OSError:
            return "stat_error", 0
        if stat.S_ISLNK(st.st_mode):
            return "symlink", 0
    else:
        try:
            if path.is_symlink():
                # Never follow symlinks: one inside an allowed root can point outside it,
                # letting search_code read bytes beyond the resource confinement boundary.
                return "symlink", 0
        except OSError:
            return "stat_error", 0
        try:
            st = path.stat()
        except OSError:
            return "stat_error", 0
    if not stat.S_ISREG(st.st_mode):
        return "not_regular_file", 0
    if st.st_size > MAX_FILE_SIZE_BYTES:
        return "oversized", 0
    return "", st.st_size


def search_skip_reason(path: pathlib.Path, *, virtual: bool = False, size: int | None = None) -> str:
    """The reason of :func:`search_file_facts` alone, for callers that need no size."""
    return search_file_facts(path, virtual=virtual, size=size)[0]


def is_search_skippable(path: pathlib.Path) -> bool:
    """Boolean projection of :func:`search_skip_reason` for gate call sites."""
    return bool(search_skip_reason(path))


def search_text(raw: bytes) -> tuple[str, bool]:
    """Universal-newline text to scan, and whether read_file can decode the bytes.

    Undecodable bytes are still replaced for display, as before; the flag only
    says that no read_file range exists for them.
    """
    try:
        text, decodable = raw.decode("utf-8"), True
    except UnicodeDecodeError:
        text, decodable = raw.decode("utf-8", "replace"), False
    return text.replace("\r\n", "\n").replace("\r", "\n"), decodable


def match_window(line: str, start: int, end: int, *, count: int = 1, read_line: int = 0,
                 gap: str = NOT_UTF8_GAP) -> str:
    """A long matched line as a literal window around its first match.

    ``start``/``end`` count code points of ``line``. With ``read_line`` set,
    ``line`` is read_file's own line there (universal newlines, ``splitlines``),
    so the suffix names the exact read_file range of the shown window; without
    it, ``gap`` says why no range is offered instead of inventing one. An empty
    read_file line (rg's LF line can hold another read_file line end right at the
    match) has no positive ``max_chars``: it is addressed whole, only its line end.
    """
    begin = max(0, start - _MATCH_WINDOW_LEAD)
    stop = min(len(line), begin + MATCH_WINDOW_CHARS)
    shown = ("…" if begin else "") + line[begin:stop] + ("…" if stop < len(line) else "")
    which = f"first of {count} matches" if count > 1 else "match"
    window = f"start_char={begin}, max_lines=1, max_chars={stop - begin}" if stop > begin else "max_lines=1"
    address = f"read_file(start_line={read_line}, {window})" if read_line else f"no read_file range: {gap}"
    return f"{shown} [{len(line)}-char line; {which} at char {start} ({end - start} chars); {address}]"


def _rg_windows(path: pathlib.Path, data: dict, files: dict, room: int) -> list[tuple[int, str]]:
    """Long rg matches grouped in read_file's text model from the file bytes.

    rg reports LF-only line numbers and byte offsets (after a UTF-8 BOM); read_file
    counts code points between universal-newline/``splitlines`` ends, wherever
    those occur earlier in the file. One LF event may hold several matched
    read_file lines; each gets its own row, up to one past the ``room`` left in
    the answer. No rows without a match position.
    """
    lines, subs, offset = data.get("lines") or {}, data.get("submatches") or [], data.get("absolute_offset")
    if not subs or type(offset) is not int:
        return []
    reported = lines["text"].encode("utf-8") if "text" in lines else base64.b64decode(lines.get("bytes") or "")
    start, end = int(subs[0].get("start") or 0), int(subs[0].get("end") or 0)
    if path not in files:
        files.clear()  # rg groups each file's matches: holding only the current file bounds memory
        try:
            raw = path.read_bytes()
            raw.decode("utf-8")
            ends = [(m.start(), m.end()) for m in _READ_LINE_ENDS.finditer(raw)]
            files[path] = (raw, [s for s, _ in ends], [e for _, e in ends], "")
        except UnicodeDecodeError:
            files[path] = (b"", [], [], NOT_UTF8_GAP)
        except OSError as exc:
            files[path] = (b"", [], [], f"the file could not be re-read ({type(exc).__name__})")
    raw, starts, stops, gap = files[path]
    base = next((skip for skip in (0, 3) if (skip == 0 or raw.startswith(b"\xef\xbb\xbf"))
                 and raw[skip + offset:skip + offset + len(reported)] == reported), None)
    gap = gap or ("" if base is not None else "the file no longer holds the bytes rg reported")
    if not gap:
        try:
            groups = {}
            for sub in subs:
                begin, finish = int(sub.get("start") or 0), int(sub.get("end") or 0)
                at = base + offset + begin
                if raw[at - 1:at] == b"\r" and raw[at:at + 1] == b"\n":
                    at -= 1  # read_file sees one LF for the CRLF pair
                index = bisect.bisect_right(stops, at)
                if index not in groups:
                    width = len(reported[begin:finish].decode("utf-8"))
                    groups[index] = [at, width, 0]
                groups[index][2] += 1
                if len(groups) > room:
                    break  # every row the answer takes has its whole count; this one only tells that it is cut
            rows = []
            for index, (at, width, count) in groups.items():
                first = stops[index - 1] if index else 0
                last = starts[index] if index < len(starts) else len(raw)
                line, column = raw[first:last].decode("utf-8"), len(raw[first:at].decode("utf-8"))
                rows.append((index + 1, match_window(line, column, column + width,
                                                    count=count, read_line=index + 1)))
            return rows
        except UnicodeDecodeError:
            gap = "rg reported a match offset inside a character"
    text = reported.decode("utf-8", "replace").rstrip("\r\n")
    column = len(reported[:start].decode("utf-8", "replace"))
    width = len(reported[start:end].decode("utf-8", "replace"))
    return [(int(data.get("line_number") or 0),
             match_window(text, column, column + width, count=len(subs), gap=gap))]


@dataclass(frozen=True)
class Admitted:
    """A path gate's yes that names the bytes its one look at the file found; an object, so true for an empty file.

    A gate may answer a plain ``True`` instead: that file counts as the largest one a search admits.
    """

    size: int


@dataclass(frozen=True)
class RgMatch:
    path: pathlib.Path
    line: int
    text: str


class RgSearchResult(NamedTuple):
    """Hits and distinct cutoffs: result budget, loose file cap, virtual file cap and deadline."""

    matches: list[RgMatch]
    truncated: bool
    file_capped: bool
    deadline_hit: bool = False
    files_selected: int | None = None
    python_regex_files: int = 0  # container/packed sources a regex search read with Python ``re``, not ripgrep
    virtual_file_capped: bool = False
    walk_cut: bool = False  # stopped before the walk ended: files_selected and the caller's skip counts omit the rest
    rg_error: str = ""  # why ripgrep left selected files unsearched, not in its own words; how many is not known
    unlisted: tuple[str, ...] = ()  # folders the walk could not list, for the search of archives; no answer names them


def _rg_binary() -> str:
    try:
        from ouroboros.platform_layer import resolve_bundled_ripgrep

        candidate = resolve_bundled_ripgrep()
        if candidate:
            return candidate
    except Exception:
        pass
    candidate = shutil.which("rg")
    return candidate or ""


def _gated_batches(
    search_targets: pathlib.Path | list[pathlib.Path],
    include: str,
    path_allowed: Callable[[pathlib.Path], bool | Admitted] | None,
    deadline: float,
    onerror: Callable[[OSError], object],
) -> Iterator[tuple[list[pathlib.Path], str]]:
    """Yield ``(files, end)`` in search order, each batch as soon as the next admitted file would not fit it.

    ``end`` is empty while more admitted files follow. The last batch, possibly
    without files, names why the walk ended: ``done``, ``cap`` or ``deadline``.
    ``onerror`` gets each folder that cannot be listed, as ``os.walk``'s; the walk goes on beside it.
    """
    if isinstance(search_targets, list) or not search_targets.is_dir():
        listed = search_targets if isinstance(search_targets, list) else [search_targets]
        walk = ((str(path.parent), [], [path.name]) for path in listed)
    else:
        walk = os.walk(str(search_targets), onerror=onerror)
    try:
        from ouroboros.code_intelligence import SKIP_DIRS
    except Exception:
        SKIP_DIRS = frozenset()
    batch: list[pathlib.Path] = []
    argv_chars = file_bytes = admitted = 0
    for dirpath, dirnames, filenames in walk:
        dirnames[:] = [n for n in sorted(dirnames) if n not in SKIP_DIRS]
        for fname in sorted(filenames) or [""]:  # a folder without files reads the clock too
            if time.monotonic() > deadline:
                yield batch, "deadline"
                return
            if not fname or not matches_include(fname, include):
                continue
            path = pathlib.Path(dirpath) / fname
            verdict = path_allowed is None or path_allowed(path)
            if not verdict:
                continue
            # Bounded by total argv LENGTH (not a fixed count), so many long paths cannot overflow the OS
            # command-line limit, and by total file bytes, so many dense files cannot swell one call's output;
            # a batch always holds at least one path.
            chars = len(str(path)) + 1
            size = verdict.size if isinstance(verdict, Admitted) else MAX_FILE_SIZE_BYTES
            if batch and (argv_chars + chars > _ARGV_CHAR_BUDGET or file_bytes + size > _BATCH_BYTE_BUDGET):
                yield batch, ""
                batch, argv_chars, file_bytes = [], 0, 0
            batch.append(path)
            argv_chars += chars
            file_bytes += size
            admitted += 1
            if admitted >= MAX_SEARCH_FILES_SCANNED:
                yield batch, "cap"
                return
    yield batch, "done"


def _rg_event(raw: str) -> dict:
    """One line of ``rg --json``; empty for a blank line or one cut short with its process."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def _rg_events(output: str) -> Iterator[dict]:
    """The events one at a time: a list of all lines would hold the whole output, which can be large, once more.

    rg emits LF-delimited JSON; Unicode separators inside strings are data.
    """
    for line in re.finditer(r"[^\n]+", output):
        yield _rg_event(line.group())


def search_with_rg(
    search_targets: pathlib.Path | list[pathlib.Path],
    query: str,
    *,
    regex: bool,
    include: str = "",
    max_results: int = 200,
    path_allowed: Callable[[pathlib.Path], bool | Admitted] | None = None,
    dropped: dict[str, int] | None = None,
) -> RgSearchResult:
    """Search the admitted files batch by batch while the walk finds them.

    Raises when ripgrep is absent, or fails while no match is held: the caller then
    repeats the whole search in Python. Matches already held outlive a timeout, an
    unreadable file and a later failure; the result says why the rest stayed unsearched.
    ``dropped`` takes the gaps that no gate counts: each folder that could not be listed
    (which ones: the result's ``unlisted``), and each matching file whose name an answer cannot hold.
    """
    def drop(reason: str) -> None:
        if dropped is not None:
            dropped[reason] = dropped.get(reason, 0) + 1

    unlisted: list[str] = []

    def not_listed(error: OSError) -> None:
        unlisted.append(str(error.filename))
        drop("unlisted_directories")

    rg = _rg_binary()
    if not rg:
        raise FileNotFoundError("rg not found")
    base_cmd = [rg, "--json", "--line-number", "--color", "never"]
    if not regex:
        base_cmd.append("--fixed-strings")

    # Hand rg an EXPLICIT, gated file list. Pre-filtering each path through
    # ``path_allowed`` (the protected/secret/skippable gate) BEFORE rg sees it is a
    # security property: rg must never READ a file the caller is not permitted to
    # see, even though matches are also post-filtered. The walk prunes SKIP_DIRS and
    # caps the file count, and the BATCHED calls keep a huge root (e.g. user_files
    # == / under a bench HOME=/) memory- and ARG_MAX-bounded.
    deadline = time.monotonic() + _search_wall_clock_sec()
    matches: list[RgMatch] = []
    refused: set[str] = set()  # files rg read but the answer cannot show: each is counted once, no later line is shown
    files: dict = {}  # the current file's bytes, re-read once for long-line read_file ranges
    result_truncated = False  # hit the max_results cap (distinct from file-scan cap)
    timed_out = False
    selected, end, unread, stopped = 0, "", "", ""
    for batch, end in _gated_batches(search_targets, include, path_allowed, deadline, not_listed):
        if not batch:
            break
        selected += len(batch)
        remaining = deadline - time.monotonic()
        if remaining <= 0:  # rg never starts on a spent budget: these admitted files stay unsearched
            timed_out = True
            break
        output = failure = detail = ""
        # A 1 MB file can repeat a short match half a million times, so rg stops in each file one matched line past
        # what the answer can still take. An admitted line gives at least one row: that extra line alone tells a cut
        # answer from a full one. A file refused below enters the caller's own skip count, so it is no silent gap.
        line_cap = f"--max-count={max_results - len(matches) + 1}"
        try:
            proc = subprocess.run([*base_cmd, line_cap, "--", query, *map(str, batch)], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=min(_RG_CALL_MAX_SEC, remaining))
            output = proc.stdout
            if proc.returncode not in (0, 1):
                failure, detail = f"exit code {proc.returncode}", proc.stderr or ""
        except subprocess.TimeoutExpired as exc:
            output = exc.output or ""
            if isinstance(output, bytes):  # POSIX keeps the partial output undecoded
                output = output.decode("utf-8", "replace")
            timed_out = remaining <= _RG_CALL_MAX_SEC
            if not timed_out:
                failure = f"one call ran over {_RG_CALL_MAX_SEC:.0f} seconds"
        except OSError as exc:
            failure, detail = type(exc).__name__, str(exc)
        for event in _rg_events(output):
            if event.get("type") != "match":
                continue
            data = event.get("data") or {}
            named = data.get("path") or {}
            # rg sends a path that is not UTF-8 as base64 bytes. Either way the gate judges the walk's exact spelling.
            path_text = os.fsdecode(base64.b64decode(named["bytes"])) if "bytes" in named else named.get("text") or ""
            if not path_text or path_text in refused:
                continue
            path = pathlib.Path(path_text)
            if path_allowed is not None and not path_allowed(path):
                refused.add(path_text)
                continue
            # Only the part below the searched folder is this search's to write: the caller names the folder itself.
            if UNWRITABLE_NAME.search(path_text.removeprefix(str(search_targets))):
                refused.add(path_text)
                drop("unwritable_names")
                continue
            lines = data.get("lines") or {}
            # rg sends a non-UTF-8 line as base64 bytes: show it replaced, as the fallback does.
            text = (str(lines.get("text") or "") if "bytes" not in lines else
                    base64.b64decode(lines["bytes"]).decode("utf-8", "replace")).rstrip("\n")
            line = int(data.get("line_number") or 0)
            rows = _rg_windows(path, data, files, max_results - len(matches)) if len(text) > MATCH_WINDOW_CHARS else []
            for line, text in rows or [(line, text)]:
                if len(matches) >= max_results:
                    result_truncated = True
                    break
                matches.append(RgMatch(path=path, line=line, text=text.rstrip()))
            if result_truncated:
                break
        if failure:
            # rg's own words can name a path the answer must not: they go to the log only.
            logging.getLogger(__name__).debug("search_code: ripgrep, %s: %s", failure, detail.strip()[:500])
            # The closing summary, its last line, says rg went through the whole batch and only some files failed.
            if _rg_event(output[output.rfind("\n", 0, -1) + 1:]).get("type") == "summary":
                unread = f"could not read every selected file ({failure})"
            elif not matches:
                raise RuntimeError(failure)
            else:
                stopped = f"failed before every selected file was searched ({failure})"
        if len(matches) >= max_results and not end:
            result_truncated = True
        if result_truncated or timed_out or stopped:
            break
        proc = output = event = data = None  # not held while the walk goes on and the next call collects its own
    # Return result-cap, file-scan-cap, and deadline SEPARATELY so the caller can tell
    # an honest "no matches" from "scan/time stopped before the whole tree was seen".
    return RgSearchResult(matches, result_truncated, end == "cap", timed_out or end == "deadline", selected,
                          walk_cut=end != "done", rg_error="; ripgrep ".join(filter(None, (unread, stopped))),
                          unlisted=tuple(unlisted))


def format_dropped_files_note(dropped: dict[str, int] | None) -> str:
    """Render the filter receipt for files present but excluded from a search.

    D3 (capinv-447): count-and-time caps were already disclosed; this discloses
    the ORDINARY exclusions (oversized, symlink, policy-filtered, unreadable)
    so a clean "No matches" is only ever claimed when nothing was dropped.
    Three counts are said apart from that file total: ``unlisted_directories`` and
    ``unlisted_archives`` (checkpoint archives) are no files, and what each holds is
    unknown; ``unwritable_names`` are files that were searched and did match.
    """
    counts = {key: int(count) for key, count in (dropped or {}).items() if count}
    folders, archives, names = (counts.pop(key, 0) for key in (
        "unlisted_directories", "unlisted_archives", "unwritable_names"))
    details = ", ".join(f"{key}={count}" for key, count in sorted(counts.items()))
    note = f" {sum(counts.values())} file(s) were present but not searched ({details})." if counts else ""
    if folders:
        note += f" {folders} folder(s) could not be listed: what they hold is unknown and was not searched."
    if archives:
        note += (f" {archives} checkpoint archive(s) could not be listed, "
                 "so an unknown number of saved checkpoints was not searched.")
    if names:
        note += f" {names} file(s) hold a match but are not shown: their names cannot be written in UTF-8."
    return note


def format_file_cap_note(*, loose: bool, virtual: bool) -> str:
    """Name the capped scan, not the combined file count."""
    if not (loose or virtual):
        return ""
    phase = ("both the loose and the container/packed scans" if loose and virtual else
             "the loose scan" if loose else "the container/packed scan")
    return f" Scan stopped at the {MAX_SEARCH_FILES_SCANNED}-file cap in {phase}; narrow the path or glob."


def format_search_result(
    *,
    display_path: str,
    root_name: str,
    root_path: pathlib.Path,
    query: str,
    regex: bool,
    max_results: int,
    result: RgSearchResult,
    dropped: dict[str, int] | None = None,
) -> str:
    matches, truncated = result.matches, result.truncated
    deadline_hit = result.deadline_hit
    cap_note = format_file_cap_note(loose=result.file_capped, virtual=result.virtual_file_capped)
    # A deadline cutoff means even a "no matches" may be INCOMPLETE — surface it in BOTH
    # branches so the caller never reads a timed-out search as an authoritative empty result.
    deadline_note = DEADLINE_NOTE if deadline_hit else ""
    rg_note = f" ripgrep {result.rg_error}." if result.rg_error else ""
    dropped_note = format_dropped_files_note(dropped)
    selection_note = (f" {result.files_selected} file(s) selected by the include mask and resource filters."
                      if result.files_selected is not None else "")
    if result.walk_cut:
        selection_note += " Files the walk had not reached are not counted."
    engine = ("ripgrep" if not (regex and result.python_regex_files) else
              f"ripgrep; {result.python_regex_files} container/packed source(s) searched with Python regex")
    def _shown(p: pathlib.Path) -> str:
        try:
            return p.relative_to(root_path).as_posix()
        except ValueError:
            return str(p)
    rendered = [f"{root_name}:{_shown(m.path)}:{m.line}: {m.text}" for m in matches]
    if not rendered:
        # Surface the file-scan cap, the deadline, AND the filter receipt here: a
        # capped/timed-out/filtered huge-root search with zero matches must never
        # look like a clean "no matches" (the misleading case).
        return (f"No matches found for {'regex' if regex else 'literal'} `{query}` in {display_path} ({engine})."
                f"{selection_note}{cap_note}{deadline_note}{rg_note}{dropped_note}")
    header = f"Found {len(rendered)} match{'es' if len(rendered) != 1 else ''} in {display_path} ({engine})"
    header += selection_note
    if truncated:
        header += f" — truncated at {max_results} results"
    if cap_note:
        header += " —" + cap_note.rstrip(".")
    if deadline_hit:
        header += " — stopped at the time budget (results may be incomplete)"
    if rg_note:
        header += " —" + rg_note.rstrip(".")
    if dropped_note:
        header += " —" + dropped_note.rstrip(".")
    return header + "\n\n" + "\n".join(rendered)
