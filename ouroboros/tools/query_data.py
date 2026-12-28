"""Typed runtime reads with exact evidence exports, never model-supplied paths.

Selectors use dotted keys, [n] and [*]; wildcards preserve array nesting. JSONL
filters select whole records before tail and projection. A bounded tail window
discloses incomplete scanning; a rotated log's tail continues into its newest archive
segments within the same input budget and names them (``source.rotation``). Store
documents and multi-id bundles are canonical JSON reconstructions; single file/blob
records retain their original bytes. A selected queue snapshot is measured after
select: its shared values are expanded in memory, never canonicalized whole.

Every result names its data plane: ``caller`` (the task's drive), ``child`` (an
owned descendant's drive, selected through the caller's lineage), ``canonical``
(the installation owner) or a native reviewer's pinned ``native_pin``, which never
resolves to live data; ``plane=canonical`` selects the installation's own logs (a
fork's drive keeps its own). The owner's default queue files, its money ledger, those
logs and the owner fallback of a blob read need the same actor's existing resource
read admission of each exact file opened (loose, call container, pack or log segment); tool
availability is separate. Refusal grants nothing. Task documents, review
records, skill state and retained runs are read from the owner's state without
that check.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import deque
import io
from itertools import accumulate
import json
import os
from pathlib import Path
import re
import sqlite3

from ouroboros import query_data_sql as sql, store
from ouroboros.knowledge_versions import is_commit
from ouroboros.tool_capabilities import RESULT_VIEW_PARAMS
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result
from ouroboros.utils import json_dumps_utf8

_FILES = {"review_ledger": "state/review_ledger/{id}.json", "advisory_review": "state/advisory_review.json",
          "queue_snapshot": "state/queue_snapshot.json", "queue_dispatch": "state/queue_dispatch.json",
          "skill_state": "state/skills/{id}/{state_file}.json",
          "run": "task_drives/{child}/delegated_runs/{id}.json",
          "verification_receipts": "task_results/artifacts/{id}/verification_receipts.jsonl",
          "storage": "state/storage_measurement.json",  # the last two finished counts (installation-wide) + removers + disk
          "knowledge_history": "memory/knowledge_history.jsonl",  # global knowledge writes, bodies left out
          "update_letter": "state/update_letter.json",  # the description with its whole range qualification
          "update_material": "state/update_material.json",  # the retained range's commits, rows and read recipe
          **{name + "_log": f"logs/{name}.jsonl" for name in ("supervisor", "events", "tools", "store_sites")}}
_ID_KINDS = {"task_result", "run", "review_ledger", "skill_state", "verification_receipts"}
# op=blob reads the observability CAS by digest. The digest in a task-source handle's name is that file's own
# hash, read through the source's reader; a miss names that reader instead of another plane (BIBLE P1).
_BLOB_KIND_HINT = ("; op=blob reads observability CAS blobs only. A digest in a task-source handle name "
                   "(source_handles/...-<sha256>.<ext>) is that file's own hash: open it with the reader its mark or "
                   "result names, memory_read(source_ref={kind, root, path, size, sha256, task_id})")
# ``context_snapshot``: the skill's current declared context snapshot, the address its outdated note names.
_STATES = ("review", "review_job", "health", "enabled", "deps", "grants", "context_snapshot")
# A knowledge history row may hold whole versions of the note (older rows always do), so the
# ordinary 8 MiB log window would cover hours of writes; this read budget covers far more of them.
_HISTORY_SCAN_BYTES = 256 * 1024 * 1024
# The note texts a row carries: whole versions, and a change row's removed and added texts (its
# ``base`` stays, an address). Left out before filtering and before the input budget is spent.
_HISTORY_BODY_FIELDS = ("old_content", "new_content", "change")
_SELECTOR = re.compile(r"(?:[^.\[\]]+|\[(?:\d+|\*)\])(?:\.[^.\[\]]+|\[(?:\d+|\*)\])*")


class SelectorError(ValueError):
    """A value-free selector diagnostic.

    The error describes structure only.  In particular it never includes a
    neighbouring value from the document: object failures disclose key names,
    and array failures disclose only the array length.
    """


def _canonical(value):
    """Sorted compact JSON as UTF-8 bytes. A stored value may name a file by POSIX bytes that are not UTF-8:
    ``json_dumps_utf8`` escapes them inside the JSON value, where a plain dump would fail the whole encode."""
    return json_dumps_utf8(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def selected_bytes(value) -> int:
    """The smallest ``max_bytes`` that returns ``value`` whole: the output check counts
    its canonical JSON, whatever ``format`` is (a producer that advertises a budget uses this)."""
    return len(_canonical(value))


def _beginning(value, max_bytes):
    """A selection over ``max_bytes`` as the beginning of its text (a string itself, else its JSON) and the facts that it
    is not the whole. An object also names its keys with their sizes, which ``select`` needs: the largest first, in at
    most half of the budget."""
    text, room = value if isinstance(value, str) else _canonical(value).decode("utf-8"), max_bytes
    cut = {"complete": False, "total_bytes": len(text.encode("utf-8", "surrogatepass"))}
    if isinstance(value, dict):
        sizes = sorted(((selected_bytes(item), key) for key, item in value.items()), reverse=True)
        ends = accumulate(selected_bytes({key: size}) for size, key in sizes)
        cut["keys"] = {key: size for (size, key), end in zip(sizes, ends) if end <= max_bytes // 2}
        if left := len(sizes) - len(cut["keys"]):
            cut["keys_left_out"] = left
        room -= selected_bytes(cut["keys"])
    text = text[:room]  # a character takes at least one byte
    text = text[:bisect_right(range(len(text) + 1), room, key=lambda end: selected_bytes(text[:end])) - 1]
    return text, {**cut, "shown_bytes": len(text.encode("utf-8", "surrogatepass"))}


def _newest(rows, max_bytes):
    """A log read over ``max_bytes`` as its newest whole rows that fit, what a tail asks for; a newest row too large by
    itself gives the beginning of its text (``_beginning``)."""
    ends = list(accumulate(selected_bytes(row) + 1 for row in reversed(rows)))  # a row and its separator, newest first
    if not (kept := bisect_right(ends, max_bytes - 1)):
        text, cut = _beginning(rows[-1], max_bytes)
        return text, {**cut, "older_rows_left_out": len(rows) - 1}
    return rows[-kept:], {"complete": False, "older_rows_left_out": len(rows) - kept, "shown_bytes": ends[kept - 1] + 1,
                          "total_bytes": ends[-1] + 1}


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value) or value in {".", ".."}:
        raise ValueError("IDs and artifact names must be plain names, without path components")
    return value


def _lines_kind(kind):
    """Whether a kind's records are JSONL rows (read by op=jsonl) rather than one JSON document (op=json)."""
    return kind.endswith("_log") or kind in {"verification_receipts", "knowledge_history"}


def _arg(name, value):
    """``name=value`` as the call spelled it in JSON, bounded: a refusal names field and value."""
    text = json.dumps(value, ensure_ascii=False, default=str)
    return f"{name}={text if len(text) <= 64 else text[:60] + '...'}"


def _over_input(subject, size, cap, repair=""):
    """A read past the fixed per-call input budget, which every json/jsonl source spends before
    select or max_bytes apply. ``size`` is exact, or ``None`` when a bounded read only proved it
    larger than ``cap``; IDs share the budget, so after earlier IDs ``cap`` is what they left."""
    budget = (f"the fixed {sql.MAX_BYTES}-byte input budget" if cap >= sql.MAX_BYTES
              else f"the {cap} bytes earlier ids left of the {sql.MAX_BYTES}-byte input budget")
    hints = [repair] if repair else []
    if cap < sql.MAX_BYTES and (size is None or size <= sql.MAX_BYTES):
        hints.append("query fewer ids per call")
    elif not repair:
        hints.append("select and max_bytes apply after this read and cannot admit it")
    measured = f"is {size} bytes, over" if size is not None else "is larger than"
    return ValueError(f"{subject} {measured} {budget}; " + "; ".join(hints))


def _json_type(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (int, float)):
        return "number"
    return type(value).__name__


def _object_keys(value):
    names = sorted(str(key) for key in value)
    shown = names[:32]
    suffix = f", ... ({len(names) - len(shown)} more)" if len(names) > len(shown) else ""
    return "[" + ", ".join(json.dumps(name, ensure_ascii=False) for name in shown) + suffix + "]"


def _select(value, selector):
    if not selector:
        return value
    parts = re.findall(r"[^.\[\]]+|\[(?:\d+|\*)\]", selector)

    def walk(current, index, path):
        if index == len(parts):
            return current
        part = parts[index]
        if part == "[*]":
            if not isinstance(current, list):
                detail = f"; object keys={_object_keys(current)}" if isinstance(current, dict) else ""
                raise SelectorError(
                    f"selector {selector!r} failed at path {path!r}, segment '[*]': "
                    f"expected array, got {_json_type(current)}{detail}"
                )
            return [walk(item, index + 1, f"{path}[{item_index}]")
                    for item_index, item in enumerate(current)]
        if part.startswith("["):
            if not isinstance(current, list):
                detail = f"; object keys={_object_keys(current)}" if isinstance(current, dict) else ""
                raise SelectorError(
                    f"selector {selector!r} failed at path {path!r}, segment {part!r}: "
                    f"expected array, got {_json_type(current)}{detail}"
                )
            offset = int(part[1:-1])
            if offset >= len(current):
                raise SelectorError(
                    f"selector {selector!r} failed at path {path!r}, segment {part!r}: "
                    f"array length={len(current)}"
                )
            return walk(current[offset], index + 1, f"{path}[{offset}]")
        if not isinstance(current, dict):
            raise SelectorError(
                f"selector {selector!r} failed at path {path!r}, segment {part!r}: "
                f"expected object, got {_json_type(current)}"
            )
        if part not in current:
            raise SelectorError(
                f"selector {selector!r} failed at path {path!r}, segment {part!r}: "
                f"object keys={_object_keys(current)}"
            )
        child_path = part if path == "$" else f"{path}.{part}"
        return walk(current[part], index + 1, child_path)
    return walk(value, 0, "$")


def _path(ctx, root, relative):
    from ouroboros.tools.core_secret_paths import is_runtime_secret_target
    target = (root / relative).resolve()
    if is_runtime_secret_target(target, ctx.repo_dir, data_root=root, ctx=ctx, include_owner_state=False):
        raise PermissionError("runtime secret target refused")
    if not target.is_relative_to(root.resolve()):
        raise PermissionError("source escapes its host-selected root")
    return target


def _read_refusal(ctx, target):
    """The actor's resource read admission of this file; "" when admitted.

    This reuses read_file's resource rules, not its separate tool availability.

    Physical binding, the Presence resource ceiling and the runtime-data and
    protected-artifact rules decide; disk visibility or a digest never grants.
    """
    from ouroboros.presence_authority import presence_ceiling_allows_binding, presence_ceiling_from_context
    from ouroboros.protected_artifacts import block_reason_for_path
    from ouroboros.tool_access import build_resolved_resource_binding
    from ouroboros.tools.core_file_tools import _runtime_data_read_block
    from ouroboros.tools.tool_resolution import _root_containing_absolute_path

    try:
        root = _root_containing_absolute_path(ctx, "read_file", str(target)) or "user_files"
        binding = build_resolved_resource_binding(ctx, root=root, operation="read", path=str(target), allow_virtual=False)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return str(exc) or type(exc).__name__
    ceiling = presence_ceiling_from_context(ctx)
    if ceiling is not None and not presence_ceiling_allows_binding(ceiling, binding):
        return "the Presence resource ceiling does not include this read"
    return _runtime_data_read_block(ctx, target, root=binding.root) or block_reason_for_path(
        ctx, target, "read_bytes", binding) or ""


def _plane_path(ctx, plane, root, relative, local):
    """A plane file (``relative`` to ``root``, or an absolute physical source). Off the selected
    local drive (the caller's, or the owned child's that ``_child_root`` admitted through lineage)
    it needs the actor's read admission."""
    path = _path(ctx, root, relative)
    if root != local and (refusal := _read_refusal(ctx, path)):
        raise PermissionError(f"the {plane} plane is not readable by this actor ({refusal}); no grant is inferred")
    return path


def _call_container_blob(plane_root, ref, admit):
    """The bytes of a digest-only ``ref`` from the first of this plane's private call containers that holds them;
    ``None`` when none does. A digest names no task, so each task's container is asked in turn, each through
    ``admit`` (its refusal propagates); a view whose skeleton lies loose in this plane is spliced with the parts that
    task's container holds. One that cannot answer is passed over; when no other answers, its error is
    raised as ``EvidenceUnavailable`` (``busy`` or ``damaged``), so a container that could not be read is never
    taken for a proven absence. The request's own byte limit is raised as it is, as for a loose body."""
    from ouroboros.evidence_packs import EvidenceUnavailable, _shared_whole
    from ouroboros.observability import container_blob_bytes

    try:
        with os.scandir(Path(plane_root) / "observability" / "call_containers") as entries:
            names = sorted(entry.name[:-len(".sqlite")] for entry in entries if entry.name.endswith(".sqlite"))
    except (FileNotFoundError, NotADirectoryError):
        return None
    error = limit = None
    for task_id in names:
        try:
            raw = container_blob_bytes(plane_root, ref, expected_kind=ref["kind"], max_bytes=sql.MAX_BYTES,
                                       admit=admit, task_id=task_id)
            if raw is None and ref["kind"] == "json":
                raw = _shared_whole(Path(plane_root), ref["sha256"], -1, sql.MAX_BYTES, admit, task_id)
        except PermissionError:
            raise
        except FileNotFoundError:  # a part of its skeleton that nothing holds: this container does not answer
            continue
        except (OSError, ValueError, sqlite3.Error) as exc:
            if type(exc) is ValueError:  # the reader's plain refusal of the request (its byte limit), not a
                limit = limit or exc  # container's state: a foreign file or a corrupt row raises a subclass
            else:
                error = error or exc
            continue
        if raw is not None:
            return raw
    if limit is not None:
        raise limit
    if error is not None:
        raise EvidenceUnavailable(f"evidence_unavailable: a call container cannot answer now ({type(error).__name__})",
                                  reason="busy" if store.busy(error) else "damaged") from error
    return None


def _holds_a_sidecar(directory):
    """Whether one evidence-pack sidecar is published in ``directory``: the listing stops at the first,
    so a history-sized packs directory is never read whole (a glob would list it all first)."""
    try:
        with os.scandir(directory) as entries:
            return any(entry.name.endswith(".members.json") and not entry.name.startswith(".") for entry in entries)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _child_root(ctx, canonical, child):
    from ouroboros.task_custody import own_child_drives
    caller = _name(ctx.task_id)
    with store.open_store(canonical, write=False) as txn:
        owned = txn.conn.execute("""WITH RECURSIVE lineage(task_id) AS (
            SELECT task_id FROM tasks WHERE task_id=? UNION
            SELECT t.task_id FROM tasks t JOIN lineage p ON t.parent_task_id=p.task_id)
            SELECT task_id FROM lineage WHERE task_id=?""", (caller, child)).fetchone()
    if not owned:
        raise PermissionError("child drive is outside the caller's lineage")
    if child == caller:
        return Path(ctx.drive_root).resolve()
    roots = own_child_drives(canonical, child)
    if not roots:
        raise FileNotFoundError("owned child drive is unavailable")
    return roots[0]


def _jsonl(path, where, tail, cap, subject, *, gaps=None):
    rows, consumed, partial = deque(maxlen=tail or None), 0, False
    whole = bytearray() if not where and not tail else None
    with path.open("rb") as stream:
        live = os.fstat(stream.fileno())
        if tail and live.st_size > cap:
            stream.seek(live.st_size - cap - 1)
            # Probe the boundary byte; the scan window itself is still at most cap bytes.
            if stream.read(1) != b"\n":
                stream.readline(cap + 1)  # only a genuinely partial leading record
            partial = True
        while line := stream.readline(cap - consumed + 1):
            consumed += len(line)
            if consumed > cap:  # A positive tail can overrun too if the input grows during the scan.
                repair = ("retry after input growth settles" if tail else
                          "a nonzero tail scans only the newest bytes and reports scan_truncated")
                raise _over_input(f"{subject} scan (tail={tail})", None, cap,
                                  f"read at least {consumed} bytes; {repair}")
            if whole is not None:
                whole.extend(line)
            if not line.strip():
                continue
            value = json.loads(line)
            if where and not _matches(value, where):
                continue
            if gaps is not None and tail and len(rows) == tail:
                gaps["older_matching_rows_left_out"] = gaps.get("older_matching_rows_left_out", 0) + 1
            rows.append((line, value))
    raw = bytes(whole) if whole is not None else b"".join(row[0] for row in rows)
    return raw, [row[1] for row in rows], partial, consumed, (live.st_dev, live.st_ino)


def _matches(value, where):
    try:
        field = _select(value, where["field"])
    except SelectorError:
        return False
    if where["op"] == "eq":
        return field == where["value"]
    return isinstance(field, (str, list, dict)) and where["value"] in field


def _archive_start(path, live, listed, admit, gaps):
    """Resolve the already-read generation without opening newer archive payloads."""
    try:
        current = path.stat()
        if (current.st_dev, current.st_ino) == live:
            return 0
    except OSError:
        pass  # Rotation can be between rename and creation of the next live file.
    for position, member in enumerate(listed):
        try:
            stat = admit(member).stat()
        except PermissionError:
            gaps.add("refused_source")
            break
        except OSError:
            gaps.add("unreadable_source")
            break
        if (stat.st_dev, stat.st_ino) == live:
            return position + 1
    gaps.add("live_generation_unresolved")
    return None


def _older_segments(path, live, where, need, budget, admit):
    """The rotated side of a log its live read did not cover: ``(rows, consumed, clipped, facts)``.

    ``rotate_jsonl_log_if_needed`` moves the live file to ``archive/<stem>_<stamp>.jsonl``. While
    ``need`` matching rows are missing and ``budget`` bytes remain, the newest segments are read
    through ``admit``; ``need=0`` (a tail=0 read) opens none. The window stays contiguous: a refused
    or unreadable segment ends it rather than leaving a hole, an exhausted budget reads a segment's
    newest bytes (``clipped``), and the live file itself, rotated during the read (``live`` is its
    handle's device and inode), bounds which segments are older. After rotation only metadata is
    read until that generation is found; unresolved identity returns the live rows with a gap.
    A malformed row or a torn last line of a closed
    segment is skipped and named in ``gaps``; the live file stays strict. ``facts`` is ``None`` for
    a log that never rotated, else the files read, oldest first, the listed segments left unopened
    (``None`` when the archive could not be listed) and the gaps.
    """
    from ouroboros.jsonl_tail import remembered_listing

    gaps, chunks, read, consumed, clipped, position = set(), [], [], 0, False, 0
    listed = remembered_listing(path)(path.parent.parent / "archive", path.stem, gaps)
    position = _archive_start(path, live, listed, admit, gaps)  # check live AFTER the listing
    if position is None:
        return [], 0, True, {"segments": [f"{path.parent.name}/{path.name}"],
                             "unopened": None, "gaps": sorted(gaps)}
    if not listed and not gaps:
        return [], 0, False, None
    unlisted = bool(gaps)  # only the listing has met a gap so far
    while position < len(listed) and need > 0 and consumed < budget:
        try:
            segment = admit(listed[position])
        except PermissionError:
            gaps.add("refused_source")
            break
        try:
            with segment.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                same, left = (stat.st_dev, stat.st_ino) == live, budget - consumed
                partial_first = False
                if not same and stat.st_size > left:
                    stream.seek(stat.st_size - left - 1)
                    partial_first = stream.read(1) != b"\n"  # boundary probe, outside the scan window
                    clipped = True
                data = b"" if same else stream.read(min(stat.st_size, left))
        except OSError:
            gaps.add("unreadable_source")
            break
        position += 1
        if same:
            continue
        consumed += len(data)
        if partial_first:
            data = data[data.find(b"\n") + 1:] if b"\n" in data else b""
        found = deque(maxlen=need)
        for line in io.BytesIO(data):  # JSONL rows end at LF
            if not line.strip():
                continue
            if not line.endswith(b"\n"):
                gaps.add("torn_archive_line")
                continue
            try:
                value = json.loads(line)
            except (ValueError, RecursionError):
                gaps.add("malformed_jsonl")
                continue
            if not where or _matches(value, where):
                found.append((line, value))
        chunks.append(found)
        read.append(f"archive/{listed[position - 1].name}")
        need -= len(found)
    facts = {"segments": [*reversed(read), f"{path.parent.name}/{path.name}"],
             "unopened": None if unlisted else len(listed) - position, "gaps": sorted(gaps)}
    return [row for chunk in reversed(chunks) for row in chunk], consumed, clipped, facts


def _knowledge_history(path, where, tail, gaps=None):
    """The newest ``tail`` matching knowledge writes, each without its note texts (``_HISTORY_BODY_FIELDS``).

    Facts a row lacks stay absent (old rows carry no publication stamp); the current
    text is ``knowledge_read``. A window past the read budget is said as truncated.
    A line that is not JSON is skipped and counted in ``gaps`` with the byte offset of
    the first; the rows after it are still read.
    """
    rows, partial, offset = deque(maxlen=tail or None), False, 0
    with path.open("rb") as stream:
        if path.stat().st_size > _HISTORY_SCAN_BYTES:
            offset = stream.seek(-_HISTORY_SCAN_BYTES, 2)
            offset += len(stream.readline())  # discard the possibly partial leading record
            partial = True
        for line in stream:
            at, offset = offset, offset + len(line)
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except (ValueError, RecursionError):
                if gaps is not None:
                    gaps["malformed_lines"] = gaps.get("malformed_lines", 0) + 1
                    gaps.setdefault("first_malformed_offset", at)
                continue
            if is_commit(value):
                continue
            if isinstance(value, dict):
                for field in _HISTORY_BODY_FIELDS:
                    value.pop(field, None)
            if where and not _matches(value, where):
                continue
            rows.append(value)
    value = list(rows)
    raw = _canonical(value)
    return raw, value, partial, len(raw)


def _retained_run(canonical, identity, child):
    """A run's terminal JSON retained once in its staging task's canonical store (#1573), named by
    the run's current custody ``output_source``; only a run the selected task (the caller or its
    owned descendant) staged qualifies, as its task-drive staging did. ``None``: the legacy path."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.delegate_custody_current import run

    entry = run(canonical, identity)
    source = entry.output_source if entry is not None else {}
    if not source or str(source.get("task_id") or "") != child:
        return None
    return read_actor_source_bytes(canonical, child, {key: source.get(key) for key in ("kind", "root", "path", "size", "sha256")})


def _record(ctx, root, kind, identity, child, state_file, op, where, tail, cap, canonical=None, *,
            admit=None, rotation=None, selected=False, gaps=None):
    """One identity's ``(raw, value, rebuilt, clipped, consumed, owned)``. A log's ``rotation`` dict
    receives its archive facts (``admit`` opens each segment); ``selected`` leaves a shared queue
    snapshot uncanonicalized for its selection; ``gaps`` receives knowledge history's skipped lines."""
    if kind == "task_result":
        if not _path(ctx, root, store.STORE_REL).is_file():
            raise FileNotFoundError("task store is unavailable in the selected data root")
        with store.open_store(root, write=False) as txn:
            size = txn.conn.execute("SELECT length(CAST(body AS BLOB)) FROM task_bodies WHERE task_id=?",
                                    (identity,)).fetchone()
            if size is None:
                raise FileNotFoundError("task result not found")
            if size[0] > cap:
                raise _over_input(f"task_result {identity} as stored", size[0], cap)
            value = txn.load(identity)
        raw = _canonical(value)
        return raw, value, True, False, len(raw), False
    raw = _retained_run(canonical, identity, child) if kind == "run" else None
    if raw is not None:  # size and sha256 verified against the custody ref; read from the owner's store
        if len(raw) > cap:
            raise _over_input(f"run {identity}", len(raw), cap)
        return raw, json.loads(raw), False, False, len(raw), True
    if root is None:
        raise FileNotFoundError("owned child drive is unavailable")
    relative = _FILES[kind].format(id=identity, child=child, state_file=state_file)
    if kind == "skill_state" and state_file == "context_snapshot":
        from ouroboros.extension_liveness import live_context_publishers

        descriptor = live_context_publishers(root).get(identity)
        if not descriptor or not descriptor.get("eligible"):
            raise FileNotFoundError(f"{identity} publishes no live context snapshot")
        relative = (Path(descriptor["state_dir"]).resolve() / descriptor["path"]).relative_to(Path(root).resolve()).as_posix()
    if kind == "run" and root.parts[-2:] == ("task_drives", child):
        relative = f"delegated_runs/{identity}.json"
    path = _path(ctx, root, relative)
    subject = f"{kind} {identity}".strip()
    if kind == "knowledge_history":
        raw, value, partial, consumed = _knowledge_history(path, where, tail, gaps)
        return raw, value, True, partial, consumed, False
    if op == "jsonl":
        raw, value, partial, consumed, live = _jsonl(path, where, tail, cap, subject, gaps=gaps)
        if rotation is not None and not partial and (not tail or len(value) < tail):
            older, spent, clipped, facts = _older_segments(path, live, where, tail - len(value) if tail else 0,
                                                           cap - consumed, admit)
            if facts is not None:  # rows the request may lack lie beyond an unopened or clipped segment
                rotation.update(facts)
                raw, value = b"".join(row[0] for row in older) + raw, [row[1] for row in older] + value
                consumed += spent
                partial = clipped or ((not tail or len(value) < tail) and facts["unopened"] != 0)
        return raw, value, False, partial, consumed, False
    try:
        with path.open("rb") as stream:
            raw = stream.read(cap + 1)
    except FileNotFoundError:
        if kind != "storage":
            raise
        raw = b"{}"  # no count yet: the removers below are read all the same
    if len(raw) > cap:  # the bounded read proves only a lower bound
        raise _over_input(subject, None, cap)
    if kind == "storage":  # the saved counts beside each place's removers, the Free receipt and the disk, read now
        from ouroboros import maintenance_jobs
        from ouroboros.context_runtime_facts import disk_view
        from ouroboros.storage_free_receipts import REQUEST_JOB
        from ouroboros.storage_removers import place_removers
        from ouroboros.tool_access_roots import scoped_read_actor

        value = {**json.loads(raw), "removers": place_removers(root), "disk": disk_view(root)}
        # A named, installation-wide Free receipt is not a disk count. Keep the existing count/read policy.
        value["storage_free"] = (maintenance_jobs.job(root, REQUEST_JOB) or {}) if scoped_read_actor(ctx) == "root" else {
            "status": "access_blocked"}
        raw = _canonical(value)
        return raw, value, True, False, len(raw), False
    value = json.loads(raw)
    if kind == "update_letter":  # as every Updates reader shows it (update_letter.read_record): no legacy coverage
        from ouroboros.update_qualification import discard_legacy_coverage

        if discard_legacy_coverage(value):
            raw = _canonical(value)
            return raw, value, True, False, len(raw), False
    from ouroboros.queue_observation import SHARED_KEY, expand_shared

    if kind == "queue_snapshot" and SHARED_KEY in value:  # replicated task values are published once; the agent reads whole rows
        value = expand_shared(value)  # a shared value stays one object however often its rows name it
        if selected:  # the selection, not the whole expansion, is canonicalized and measured (max_bytes)
            return raw, value, True, False, len(raw), False
        raw = _canonical(value)
        return raw, value, True, False, len(raw), False
    return raw, value, False, False, len(raw), False


def _query_data(ctx: ToolContext, *, op: str, db="current", query="", kind="", ids=None,
                child_task_id="", plane="", state_file="review_job", sha256="", blob_kind="json", select="",
                filter=None, tail=100, max_rows=100, max_bytes=65536, snapshot=None,
                timeout_sec=1, save_as="", format="json", view_head_chars=None, view_tail_chars=None) -> str:
    from ouroboros.artifacts import store_task_artifact_bytes
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.observability import read_blob_ref

    # ``plane`` names the plane a result was read from; ``requested_plane`` is the caller's selector.
    result, requested_plane, plane, missing, notes = {}, plane or "", "", "", []
    try:
        if op not in {"sql", "json", "jsonl", "blob"}:
            raise ValueError(f"{_arg('op', op)}: use sql, json, jsonl or blob")
        jsonl_only = [_arg(name, value) for name, value, used in (("filter", filter, filter is not None),
                                                                  ("tail", tail, tail != 100)) if used]
        # Every kind has exactly one reader of json/jsonl, so naming the other one has one meaning: it is read
        # with the kind's reader, disclosed in ``notes``. jsonl's filter or tail on a JSON kind asks for rows that
        # kind does not have: refused here, before the filter's own checks, so the repair is one call.
        if op in {"json", "jsonl"} and isinstance(kind, str) and (kind in _FILES or kind == "task_result"):
            legal = "jsonl" if _lines_kind(kind) else "json"
            if op != legal and legal == "json" and jsonl_only:
                raise ValueError(f"kind={kind} requires op=json; {', '.join(jsonl_only)} "
                                 f"{'applies' if len(jsonl_only) == 1 else 'apply'} only to op=jsonl: "
                                 f"send op=\"json\" without {'it' if len(jsonl_only) == 1 else 'them'}")
            if op != legal:
                rows = ("" if legal == "json" or type(tail) is not int else
                        "; tail=0 reads its rows from the start" if tail == 0 else
                        f"; tail={tail} limits the read to its last {tail} rows")
                notes.append(f"op={op!r} read as op={legal!r}: kind={kind} is read only by op={legal}{rows}")
                op = legal
        if format not in {"json", "text"}:
            raise ValueError(f"{_arg('format', format)}: use json or text")
        for name, value, low, high in (("max_bytes", max_bytes, 256, sql.MAX_BYTES), ("max_rows", max_rows, 1, 10000),
                                       ("tail", tail, 0, 10000)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"{_arg(name, value)}: use an integer from {low} to {high}")
        if type(timeout_sec) not in (int, float) or not 0 < timeout_sec <= 10:
            raise ValueError("timeout_sec must be greater than zero and at most 10")
        if snapshot is not None and type(snapshot) is not bool:
            raise ValueError("snapshot must be boolean")
        if filter is not None and op != "jsonl":
            raise ValueError(f"{_arg('filter', filter)} applies only to op=jsonl; omit it")
        if filter is not None and (not isinstance(filter, dict)
                or set(filter) != {"field", "op", "value"} or filter["op"] not in {"eq", "contains"}
                or not isinstance(filter["field"], str) or not filter["field"]):
            raise ValueError("filter requires field, op=eq|contains and value (JSONL only)")
        for selector in (select, filter["field"] if filter else ""):
            if selector and (not isinstance(selector, str) or len(selector) > 512 or not _SELECTOR.fullmatch(selector)):
                raise ValueError("select/filter fields accept dotted keys, [n] and [*]")
        if requested_plane not in ("", "canonical"):
            raise ValueError(f"{_arg('plane', requested_plane)}: use canonical (the installation's log) or omit it")
        # Another operation's or kind's parameter is refused only when it asks for something;
        # its default value takes the omitted path.
        rows = {"jsonl": "tail", "sql": "max_rows"}.get(op)
        for owner, applies, given in (
                ("op=sql", op == "sql", (("db", db, db != "current"), ("query", query, bool(query)),
                                         ("snapshot", snapshot, snapshot is not None),
                                         ("max_rows", max_rows, max_rows != 100), ("timeout_sec", timeout_sec, timeout_sec != 1))),
                ("op=json or op=jsonl", op in {"json", "jsonl"}, (("kind", kind, bool(kind)), ("ids", ids, ids is not None))),
                ("op=blob", op == "blob", (("sha256", sha256, bool(sha256)), ("blob_kind", blob_kind, blob_kind != "json"))),
                ("op=jsonl", op == "jsonl", (("tail", tail, tail != 100),)),
                ("kind=skill_state", kind == "skill_state", (("state_file", state_file, state_file != "review_job"),)),
                ("a kind=*_log", isinstance(kind, str) and kind.endswith("_log"),
                 (("plane", requested_plane, bool(requested_plane)),))):
            named = [(name, value) for name, value, used in given if used]
            if named and not applies:
                hint = f"; {rows} bounds rows for op={op}" if rows and {"tail", "max_rows"} & {n for n, _ in named} else ""
                raise ValueError(f"{', '.join(_arg(*item) for item in named)} {'applies' if len(named) == 1 else 'apply'} "
                                 f"only to {owner}; omit {'it' if len(named) == 1 else 'them'}{hint}")
        if kind in {"storage", "update_letter", "update_material"} and child_task_id:
            raise ValueError(f"{kind} is installation-wide; it has no child selector")
        if kind == "knowledge_history" and child_task_id:
            raise ValueError("knowledge_history is the installation's global knowledge; it has no child selector")
        if requested_plane and child_task_id:
            raise ValueError("plane=canonical reads the installation's log and child_task_id an owned child's; give one")
        native = (ctx.task_metadata or {}).get("native_data_root")
        canonical, owner = Path(native or canonical_data_root(ctx)).resolve(), "native_pin" if native else "canonical"
        caller = root = Path(ctx.drive_root).resolve()
        plane = "child" if child_task_id else "caller"
        if child_task_id:
            try:
                root = _child_root(ctx, canonical, _name(child_task_id))
            except FileNotFoundError:
                if kind != "run":
                    raise
                root = None  # lineage held; a retained run outlives its execution drive (#1573)
        source = {"op": op, "child_task_id": child_task_id}
        reconstructed, partial = False, False
        if op == "sql":
            if db not in {"current", "money", "packs"} or not isinstance(query, str) or not query.strip() or len(query) > 16384:
                raise ValueError("sql requires db=current|money|packs and one query of at most 16384 characters")
            use_snapshot = False if snapshot is None else snapshot
            if db == "current" and not use_snapshot and timeout_sec > sql.CURRENT_HOLD_SEC:
                raise ValueError(f"a direct db=current read stops at {sql.CURRENT_HOLD_SEC:g} s because task writes wait "
                                 "on it; use snapshot=true for a longer query")
            local = root
            if db == "money" and not child_task_id and root != canonical:  # one ledger, the owner's (USAGE_STORE §4)
                root, plane = canonical, owner
            path = _plane_path(ctx, plane, root, sql.database_path(root, db).relative_to(root), local)
            absent = not _holds_a_sidecar(path.parent) if db == "packs" else not path.is_file()
            if absent:
                result = {"status": "unavailable", "code": "no_packs" if db == "packs" else "not_found", "source": {"db": db}}
            else:
                source.update(db=db, query=query, snapshot=use_snapshot)
                result = sql.run_sql(ctx, root, db=db, query=query, max_rows=max_rows, max_bytes=max_bytes,
                                     snapshot=use_snapshot, timeout_sec=timeout_sec)
                if result.get("code") == "query_failed" and result.get("phase") == "sql":
                    # Every failed statement carries the way to learn the real schema, whatever failed in
                    # it: a fact of the class, read from the typed phase, never from SQLite's message.
                    result["schema"] = sql.schema_hint(db)
            value = result.get("data")
            raw, reconstructed = _canonical(value), True
        elif op == "blob":
            if not re.fullmatch(r"[0-9a-f]{64}", sha256) or blob_kind not in {"json", "txt", "bin"}:
                raise ValueError("blob requires a lowercase sha256 and blob_kind=json|txt|bin")
            # Local (caller or selected child) bytes first; the owner plane only when they are proven
            # absent there, never after a denied, corrupt or not-yet-locatable read. Each loose, call container
            # or pack file opened stays in its plane; an owner-plane file is itself admitted, not the digest's
            # logical name. A digest names no task: after the plane's loose and packed copies miss or cannot be
            # located now, that plane's call containers are asked (``_call_container_blob``).
            missed = []
            for plane, plane_root in [(plane, root), *([(owner, canonical)] if canonical != root else [])]:
                ref, unavailable = dict(sha256=sha256, kind=blob_kind, encoding="gzip"), None
                try:
                    raw = read_blob_ref(plane_root, ref, expected_kind=blob_kind, max_bytes=sql.MAX_BYTES,
                                        raw_bytes=True,
                                        admit=lambda physical: _plane_path(ctx, plane, plane_root, physical, root))
                    break
                except FileNotFoundError:
                    pass
                except PermissionError as exc:
                    raise PermissionError("".join(f"blob not found in the {p} plane; " for p in missed) + str(exc)) from None
                except EvidenceUnavailable as exc:  # where the bytes lie is unknown now; the address stays good
                    unavailable = exc
                try:
                    raw = _call_container_blob(plane_root, ref, lambda physical: _plane_path(ctx, plane, plane_root,
                                                                                              physical, root))
                except PermissionError as exc:
                    raise PermissionError("".join(f"blob not found in the {p} plane; " for p in missed)
                                          + str(exc)) from None
                except EvidenceUnavailable as exc:  # a container of this plane cannot answer now
                    unavailable, raw = unavailable or exc, None
                if raw is not None:
                    break
                if unavailable is not None:  # never another plane after an unknown local answer
                    result = {"status": "unavailable", "code": "evidence_unavailable", "reason": unavailable.reason,
                              "message": f"{unavailable}; the same call may be asked again", "source": source}
                    break
                missed.append(plane)
            else:
                raise FileNotFoundError("blob not found in the " + " or ".join(missed) + " plane" + _BLOB_KIND_HINT)
            source.update(sha256=sha256, blob_kind=blob_kind)
            if not result:
                value = json.loads(raw) if blob_kind == "json" else {"hex": raw.hex()} if blob_kind == "bin" else raw.decode("utf-8")
        else:
            if kind == "chat_log":  # the kind that advertised logs/chat.jsonl, frozen at the dialogue-store cutover
                raise ValueError('kind="chat_log": logs/chat.jsonl is frozen since the dialogue store cutover and holds '
                                 'no current conversation; read it with chat_history or memory_read(rows=true, room_id=...)')
            if kind not in _FILES and kind != "task_result":
                raise ValueError(f"{_arg('kind', kind)}: op={op} needs one of task_result, {', '.join(_FILES)}")
            if state_file not in _STATES:
                raise ValueError(f"{_arg('state_file', state_file)}: use one of {', '.join(_STATES)}")
            identities = ids if ids is not None else ([ctx.task_id] if kind == "verification_receipts" else [""])
            if not isinstance(identities, list) or not 1 <= len(identities) <= 32:
                raise ValueError("ids must be an array of 1..32 identities")
            if kind in _ID_KINDS:
                identities = [_name(identity) for identity in identities]
            elif identities != [""]:
                raise ValueError("this kind has no IDs; use child_task_id for a child's logs or queue")
            if len(set(identities)) != len(identities):
                raise ValueError("ids must be unique")
            if kind in {"task_result", "review_ledger", "skill_state"}:
                root, plane = canonical, owner
            elif (kind in {"queue_snapshot", "queue_dispatch"} and not child_task_id or requested_plane
                  or kind in {"storage", "knowledge_history", "update_letter", "update_material"}):
                # The installation queue lives with its owner; child_task_id keeps child-local meaning,
                # and plane=canonical reads the installation's log instead of the caller drive's own.
                root, plane = canonical, owner
                _plane_path(ctx, plane, root, _FILES[kind], caller)
            elif kind.endswith("_log") and not child_task_id and caller != canonical:
                missing = "; plane='canonical' reads the installation's log"  # a fork keeps its own logs
            local = caller if plane == owner else root  # a file off this drive needs the actor's read admission
            values, remaining, retained = {}, sql.MAX_BYTES, 0
            rotation = {} if kind.endswith("_log") else None
            gaps = {} if kind in {"knowledge_history", "verification_receipts"} else None
            for identity in identities:
                raw, value, rebuilt, clipped, consumed, owned = _record(
                    ctx, root, kind, identity, _name(child_task_id or ctx.task_id) if kind == "run" else "",
                    state_file, op, filter, tail, remaining, canonical, rotation=rotation, selected=bool(select),
                    admit=lambda physical: _plane_path(ctx, plane, root, physical, local), gaps=gaps)
                retained += owned
                if consumed > remaining:  # history rows and a rebuilt task document are measured only here
                    history = kind == "knowledge_history"  # a selected queue snapshot is measured after select
                    raise _over_input(f"{kind} {identity}".strip() + (" without note bodies" if history else " as canonical JSON"),
                                      consumed, remaining, {
                                          "knowledge_history": "keep fewer rows with tail or filter; select applies only after this check",
                                          "queue_snapshot": "select the part you need: a selection is expanded and measured alone",
                                      }.get(kind, ""))
                remaining -= consumed
                if select:
                    value = _select(value, select)
                    raw = _canonical(value)
                values[identity] = value
                reconstructed |= rebuilt
                partial |= clipped
            if retained:  # a retained run's terminal JSON lives in the owner's store (#1573)
                plane = owner if retained == len(identities) else f"{plane}+{owner}"
            if len(values) > 1:
                value, reconstructed = values, True
                raw = _canonical(value)
            source.update(kind=kind, ids=identities, state_file=state_file if kind == "skill_state" else None)
            if rotation:  # the log's rotated archive: segments read, oldest first, those left unopened, gaps
                source["rotation"] = rotation
            if gaps:  # unreadable history lines or receipts displaced by the requested tail
                source["gaps"] = gaps
        if not result or result["status"] == "ok":
            if select:
                if op in {"sql", "blob"}:
                    value = _select(value, select)
                    raw = _canonical(value)
                source["select"] = select
            if op == "jsonl":
                source.update(filter=filter, tail=tail, scan_truncated=partial)
            if format == "text":
                if not isinstance(value, str):
                    raise ValueError("format=text requires exactly one selected string")
                raw = value.encode("utf-8")
            source["plane"] = plane
            result = dict(status="ok", data=value, source=source, reconstructed=reconstructed)
            if (need := selected_bytes(value)) > max_bytes:
                narrow = {"jsonl": "select, filter or tail", "sql": "select or the query",
                          "json": "select" + (" or fewer ids" if len(source.get("ids") or ()) > 1 else ""),
                          "blob": "select" if blob_kind == "json" else ""}[op]
                # Rows run from the oldest to the newest; a list selected inside one row does not.
                rows = op == "jsonl" and isinstance(value, list) and (select or "[*]").startswith("[*]")
                cut = _newest if rows else _beginning
                result["data"], result["cut"] = cut(value, max_bytes)
                result["cut"]["rest"] = "; ".join([
                    f"raise max_bytes to at least {need} (at most {sql.MAX_BYTES})" if need <= sql.MAX_BYTES
                    else f"no max_bytes admits it (at most {sql.MAX_BYTES})",
                    *([f"narrow it with {narrow}"] if narrow else []),
                    *([] if save_as else ["keep it whole in a file with save_as"])])
            if save_as:
                receipt = store_task_artifact_bytes(ctx.drive_root, _name(ctx.task_id), _name(save_as), raw)
                result["saved"] = dict(path=receipt["path"], sha256=receipt["sha256"], size=receipt["bytes"],
                                       source=source, reconstructed=reconstructed)
    except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError, RecursionError) as exc:
        code = "access_denied" if isinstance(exc, PermissionError) else "not_found" if isinstance(exc, FileNotFoundError) else "query_failed"
        result = dict(status="blocked" if code == "access_denied" else "unavailable" if code == "not_found" else "error",
                      code=code, message=str(exc) + (missing if code == "not_found" else ""))
    if plane and result["status"] != "ok":  # a refusal or gap names the plane it concerns, like a result
        result.setdefault("plane", plane)
    if notes:
        result["notes"] = notes
    text = _canonical(result).decode("utf-8")
    code = {"ok": "OK", "error": "TOOL_ERROR", "blocked": "ACCESS_BLOCKED", "unavailable": "CAPABILITY_UNAVAILABLE"}[result["status"]]
    return _publish_tool_result(ctx, ToolResult(status=result["status"], code=code, text=text))


def get_tools():
    return [ToolEntry("query_data", {"name": "query_data", "description": (
        "Read records of the running system by name, never by path. op=sql runs one read-only query over task facts "
        "(db=current), money (db=money) or the index of evidence packs (db=packs); op=json and op=jsonl read what kind names: "
        "one document, or the newest rows of a log, a history or receipts; op=blob reads one verified evidence blob by its "
        "SHA-256. db=current holds facts without bodies: op=json with kind=task_result reads a task's whole record. Known spend, "
        "db=money: SELECT * FROM summaries WHERE scope='global' AND key=''; a sum over attempts can miss some. "
        "db, query, max_rows, snapshot and timeout_sec are op=sql only: omit them otherwise (another op refuses "
        "any snapshot and other non-default values); op=jsonl bounds rows with tail. "
        "Over max_bytes op=sql stops fetching (truncated=true); any other answer shows a part and how to get the rest, and no "
        "copy keeps that rest unless save_as does. "
        "source.plane in each result says whose drive it was read from. When the installation's drive is not my own, its queue "
        "files, money ledger, storage, knowledge history, update files, logs and blobs need my read access to each file."),
        "parameters": {"type": "object", "required": ["op"], "properties": {
            "op": {"enum": ["sql", "json", "jsonl", "blob"], "type": "string"},
            "db": {"enum": ["current", "money", "packs"], "type": "string", "default": "current",
                   "description": ("op=sql only. money: unknown_unmetered in summaries counts the rows without a known price; "
                                   "attempts keeps some imported amounts only as strings in extra.")},
            "query": {"type": "string", "maxLength": 16384, "description": "One read-only SQL statement; BLOB cells return {hex:...}."},
            "kind": {"type": "string", "enum": ["task_result", *_FILES], "description": (
                "knowledge_history: a row for each global knowledge write (when, topic, mode, writer, focus, task, summary, "
                "sizes, change delta) without the note bodies, about 1 KB a row (raise max_bytes or lower tail); "
                "knowledge_read gives the current text.")},
            "ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 32,
                    "description": "Task, run, review-record or skill names; one returns its value, several return an ID map."},
            "child_task_id": {"type": "string", "description": "Owned descendant's execution drive; default: my own. Task documents/ledger/skills and the default queue files use the installation's state."},
            "plane": {"type": "string", "enum": ["canonical"], "description": (
                "*_log kinds only: the installation's log instead of my drive's, with its archive segments; omit for my "
                "drive's or child_task_id's log.")},
            "state_file": {"type": "string", "enum": list(_STATES), "default": "review_job", "description": "kind=skill_state only."},
            "sha256": {"type": "string", "description": "Blob SHA-256, looked for on my drive (or child_task_id's) first, then in the installation's if absent there."},
            "blob_kind": {"type": "string", "enum": ["json", "txt", "bin"], "default": "json", "description": "op=blob only."},
            "select": {"type": "string", "description": "Dotted keys, [n], [*], e.g. primary_output.text or [*].tool. Applied per ID after filter/tail, through a queue_snapshot's shared values."},
            "filter": {"type": "object", "required": ["field", "op", "value"], "additionalProperties": False,
                       "description": "op=jsonl only; keeps whole rows before tail.",
                       "properties": {"field": {"type": "string"}, "op": {"type": "string", "enum": ["eq", "contains"]}, "value": {}}},
            "tail": {"type": "integer", "minimum": 0, "maximum": 10000, "default": 100,
                     "description": "JSONL: the last matching rows; 0 reads from the start. One scan covers 8 MiB, shared by ids (256 MiB for "
                                    "knowledge_history). A *_log tail continues into its newest archive segments. The answer names what it left unread."},
            "max_rows": {"type": "integer", "minimum": 1, "maximum": 10000, "default": 100,
                         "description": "op=sql only: rows returned before truncated=true."},
            "max_bytes": {"type": "integer", "minimum": 256, "maximum": sql.MAX_BYTES, "default": 65536, "description": (
                "Output budget after select, filter and tail, counted as JSON. A larger answer shows the beginning of its text, "
                "op=jsonl for one id its newest whole rows; op=sql stops fetching rows at it, before select. Apart from it stands "
                f"the fixed input budget of {sql.MAX_BYTES >> 20} MiB, shared by ids and spent before select (a selected "
                "queue_snapshot spends only its file).")},
            "snapshot": {"type": "boolean", "default": False, "description": (
                "op=sql: true reads a checked disposable copy, made within timeout_sec; default false for every db: the store "
                f"itself. db=current is held for at most {sql.CURRENT_HOLD_SEC:g} s either way, because task writes wait on it.")},
            "timeout_sec": {"type": "number", "exclusiveMinimum": 0, "maximum": 10, "default": 1,
                            "description": "op=sql: seconds for lock, copy, check and query together, not for each."},
            "save_as": {"type": "string", "description": (
                "One plain file name in my own task's artifact_store: all that was read and selected goes there, also what a cut "
                "answer leaves out; path, size, sha256 and source come back. A name that holds other bytes fails the call. A "
                "stored record (file, row, blob) keeps its exact bytes; a selection, or a result the host puts together "
                "(reconstructed=true), is sorted UTF-8 JSON.")},
            "format": {"type": "string", "enum": ["json", "text"], "default": "json",
                       "description": "text: save_as stores the one selected string itself."},
            **RESULT_VIEW_PARAMS,
        }}}, _query_data, timeout_sec=30)]
