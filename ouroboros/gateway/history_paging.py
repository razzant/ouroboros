"""A room's own pages over the dialogue store (``state/dialog.sqlite``).

A page is selected from the room's rows, never from the bytes of a shared chain.
The newest page reads through its quota and a wider recent window for lineage,
overlays and late answers. Older pages continue from the prior cut and can
split a logical batch into bounded reads (owner decisions 2026-10-05, DESIGN "History
edges"). The chat and progress streams keep separate quotas (``human``,
``progress``), each counted by its own predicate. A room's rows are addressed
(``RoomLens``): indexed probes over the facts of the room -- its chat, the lineage
columns of its bound tasks, the owner ids its bindings name. Ordinary keys share one statement per
column; older JSON1 needs direct binds for keys with NUL (``dialogue_store.probe_rows``).
Coordinates are the chain coordinates the store keeps: every cursor an older
body or a client holds names the same rows. Backward paging stops at the first
pending bytes below its cut (``window.truncated_by`` names ``<stream>_importing``).
An older page that would cross it answers "still importing" (``StoreMigrating``, 503).
Replay and jumps can still reach earlier imported spans.
"""

from __future__ import annotations

import base64
import contextvars
import hashlib
import itertools
import json
import logging
import pathlib
import zlib
from typing import AbstractSet, Any, Dict, NamedTuple, Tuple

from ouroboros import dialogue_store as ds
from ouroboros.chat_chain import main_room_probes, pending_floor, pending_imports, reached_tasks
from ouroboros.checkpoint_waits import wait_episode
from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
from ouroboros.dialogue_read_budget import ReadBudget
from ouroboros.dialogue_positions import skipped_between
from ouroboros.subagent_messages import DELIVERY_KINDS, is_conversation_card_content as _card_content
from ouroboros.chat_annotations import _ANNOTATIONS_NAME, InferredPlacement
from ouroboros.gateway.completion_gist import short_gist
from ouroboros.project_dialogue import ROOM_FIXED_ROW_TYPES, owner_message_entries
from ouroboros.room_archive import ordinary_room
from ouroboros.store import StoreBusy, StoreError, StoreMigrating
from ouroboros.subagent_messages import subagent_message_meta

_SOURCES = ("chat", "progress")
# One probe page: each indexed column of the room's facts reads at most this many coordinates, never its history.
_PROBE_ROWS = 200
# The recent projection needs both the counted quota and a wider window for
# lineage and overlays, subject to the read ceiling.
_RECENT_WINDOW_ROWS = 1000
_RECENT_WINDOW_BYTES = 512 * 1024
_PAGE_ROWS = 200
_PAGE_BYTES = 512 * 1024  # older workload per stream; include the whole crossing row
# Ceiling on newest selection and on an older logical batch across requests.
_READ_CEILING_ROWS = 10_000
# Bound on what one ``after`` read replays per stream (coordinates are bytes): a window that fell
# further behind (a client offline for hours) takes a fresh recent page instead (``history_delta_reset``).
_DELTA_CEILING_BYTES = 2 * 1024 * 1024
# The newest-arrival search every recent Project read pays for, in candidate rows; a bound reached
# first is carried on by the chain's cursors (``latest_before``/``quiet``).
_ARRIVAL_SEARCH_ROWS = 200
# The coverage span's chain witness: the store's coordinates are durable, so one witness names every read.
_CHAIN_WITNESS = "dialog"
# The view suffix of a room read in time order (``history_chronology``): its cursors carry row keys
# ``[time, order, position]``.
_CHRONOLOGICAL = ":reading-order"
# Bound on an opaque cursor's length (a query parameter): an ``after`` cursor carries the versions
# of the tasks its window shows, and a window too large to name them reads its newest page instead.
_CURSOR_CHARS = 8192
# What a cursor this server issues leaves of that bound (a read accepts the whole of it): a request line carrying it
# stays within a common proxy's 8190 bytes with the longest path and query a client adds (a place's chat id,
# ``repair`` and the read tags of ``history_attribution``, at most 256).
_REQUEST_LINE_RESERVE = 8192 - 8190 + 256
# Bound on a packed cursor's JSON once inflated: a cursor that fits the query bound never needs more.
_UNPACKED_CURSOR_BYTES = 256 * 1024
# A stream with a row that could not be shown, or none at all: neither its coverage nor its newest arrival is known.
PROJECTION_FAILED = "projection_failed"
# A stream's page stopped at the archive import's frontier: older rows exist and are not readable yet.
IMPORTING = "importing"
# A frozen archive segment that changed under the import: its rows are a gap, never coverage.
UNIMPORTABLE = "segment_unimportable"
# The gap names the chain readers gave the lines the import did not store (``dialogue_store.SKIPPED_KINDS``).
_GAP_NAMES = {"invalid": "malformed_jsonl", "non_object": "invalid_jsonl_row"}
# Stored kinds chat.js shows as a bubble of their own whoever sent them: it
# renders them before a child's words are routed to its card, and their
# producers (message_bus ``send_photo`` ...) count every one.
_STANDALONE_KINDS = DELIVERY_KINDS
QUESTION_EVIDENCE_KINDS = ("quiz_answer", "quiz_closed", "secret_allow_result")
QUESTION_HISTORY_KINDS = ("quiz", *QUESTION_EVIDENCE_KINDS)
# A read around one task (``around=task:<id>``, DESIGN "Room work status") holds a quarter of
# each stream's quota before the task's earliest row in the room and the rest from it on.
_AROUND_OLDER_SHARE = 4

log = logging.getLogger(__name__)


def show_rows(entries, show, gaps: set, stream: str) -> None:
    """``show`` each row by itself: one that fails is left out and named in ``gaps``, the rows after it stay. A store
    that will answer later fails the whole read, which is asked again."""
    for entry in entries:
        try:
            show(entry)
        except (StoreBusy, StoreMigrating):
            raise
        except Exception:
            if PROJECTION_FAILED not in gaps:  # one line a page, whatever made its rows fail
                log.warning("A row of the %s history could not be shown", stream, exc_info=True)
            gaps.add(PROJECTION_FAILED)


def chat_quota_predicate(row_matches_thread, stored_chat_id):
    """Human-row quota predicate shared by the rotated chat read and the
    window-truncation accounting (must equal the render loop's filter)."""

    def _counts_toward_thread(e):
        if not isinstance(e, dict):
            return False
        if str(e.get("direction", "")).lower() not in ("in", "out"):
            return False
        if e.get("type") == "routing_options":
            # LLM-grounding rows (#198) are skipped by the render loop, so
            # they must not consume the human-row quota either — a run of
            # picker refusals would silently evict real messages.
            return False
        if is_a2a_chat_id(e.get("chat_id", 1)):
            return False
        ec = stored_chat_id(e.get("chat_id"), 1)
        return row_matches_thread(ec, e)

    return _counts_toward_thread


def progress_quota_predicate(row_matches_thread, stored_chat_id):
    def counts(entry):
        # A host wait row rides along in the page without spending its quota (``checkpoint_waits``).
        if (not isinstance(entry, dict) or entry.get("type") in {"review_reference", "task_model_wait"}
                or wait_episode(entry) is not None):
            return False
        if is_a2a_chat_id(entry.get("chat_id", 1)):
            return False
        return bool(
            row_matches_thread(stored_chat_id(entry.get("chat_id"), 1), {"is_progress": True, **entry})
            and str(entry.get("content", entry.get("text", "")))
            and str(entry.get("delegation_role") or "").lower() != "subagent"
            and not entry.get("subagent_event")
        )
    return counts


def room_member_predicate(row_matches_thread, stored_chat_id):
    """Whether the room draws a stored row (``member``), and whether its room rule keeps the row at all
    (``member.in_room``: a row the room hides, such as Main's terminal projection, is still its own)."""
    def member(entry, progress=False, rule=row_matches_thread):
        row = {"is_progress": True, **entry} if progress else entry
        return bool(rule(stored_chat_id(entry.get("chat_id"), 1), row))
    rule = getattr(row_matches_thread, "evidence_matches", row_matches_thread)
    member.in_room = lambda entry, progress=False: member(entry, progress, rule)
    return member


# Why an ``after`` read refused (``history_delta_reset``), named by the branch that knew it: its error body's
# ``detail`` (CLIENT_CONTRACT "Reading history"); ``history_view_changed`` is a code of its own.
DELTA_RESET_DETAILS = frozenset({
    "notes_changed", "task_settled", "task_missing", "task_versions_unavailable", "stream_rewound",
    "delta_byte_limit", "replay_gap", "historical_import", "lifecycle_ended", "cursor_size"})


# The kind of the cursor a request's selection decoded, and whether an ``after`` read answered with ``repairs``, for
# the route's read count (``history_attribution``): a per-request mapping the route sets around the read; nothing
# selects, authorizes or answers by it.
DECODED_CURSOR: contextvars.ContextVar = contextvars.ContextVar("history_decoded_cursor", default=None)
# What a client that applies ``repairs`` asks for (``?repair=settled``, CLIENT_CONTRACT "Reading history"): its window's
# ``after`` reads answer a shown task that settled with that task's rows the window holds, projected anew.
REPAIR_SETTLED = "settled"


class HistoryCursorError(ValueError):
    def __init__(self, reason: str, status: int = 409, detail: str = "", stream: str = ""):
        super().__init__(reason)
        self.reason, self.status = reason, status
        # What the error body adds for a client: the refusing branch's cause and the stream it met, when one did.
        self.fields = {key: value for key, value in (("detail", detail), ("stream", stream)) if value}


class RegistryUnavailable(StoreError):
    """Main's rows cannot be told from a Project's (a registry row's identity unreadable): its 503 offers ``room_archive``."""
    fields = {"project_registry": "unavailable"}


def history_quotes(rooms, chat, refs):
    """Lend the identities checked for this page to the two quote readers. Source
    previews still recheck the registry identity after reading (RoomResolver.read_source_reply).
    A partial registry or stale bindings can never prove visibility.
    """
    from ouroboros.projects_registry import RoomResolver, registry_reusable

    index = getattr(rooms, "index", None)
    if not index or not registry_reusable(index.stamp) or not rooms.complete:
        return {}
    strict = RoomResolver(rooms.root, strict=True, indexed=True, reserved=index)
    return {("strict_room", chat): (index.by_chat.keys(), refs, strict),
            ("source_reply_reservations", str(rooms.root)): (index.stamp, index)}


def failed_read_facts(exc: Exception, data_dir: Any, thread_id: int, newest: bool, profile_scope: str) -> Dict[str, Any]:
    """What a failed read's answer says beside its reason, read off the event loop. Main's refusal offers its archive
    (``RegistryUnavailable.fields``). A newest read whose room is still one of this profile's ordinary rooms
    (``room_archive.ordinary_room``) names that room with the serving generation's scope: the one fact on which a page
    shows the sends it kept for that room while the room's history cannot be read. A refused cursor read adds the cause
    its branch knew (``HistoryCursorError.fields``, ``DELTA_RESET_DETAILS``). Any other failure names nothing."""
    if isinstance(exc, RegistryUnavailable):
        return dict(exc.fields)
    facts = dict(exc.fields) if isinstance(exc, HistoryCursorError) else {}
    if profile_scope and newest and ordinary_room(data_dir, thread_id):
        facts.update(ordinary_room=thread_id, profile_scope=profile_scope)
    return facts


def parse_around(value):
    """An exact stored row or a task card; those are distinct navigation semantics."""
    if str(value or "").startswith("row:"):
        from ouroboros.chat_chain import parse_address
        try:
            parse_address(value)
        except ValueError:
            raise HistoryCursorError("history_around_invalid", 400) from None
        return value
    kind, _sep, task_id = str(value or "").partition(":")
    if kind != "task" or not task_id or len(task_id) > 128 or any(char.isspace() for char in task_id):
        raise HistoryCursorError("history_around_invalid", 400)
    return task_id


def room_view_fingerprint(thread_id, project_ids, source_refs, bindings):
    """Fingerprint the existing room lens, without introducing membership state.

    Every room hashes every binding: a task's resolved room outranks the room its
    rows were written to, so a conversion anywhere can move rows out of this room."""
    project = thread_id in project_ids
    value = [thread_id, project, [] if project else sorted(project_ids), dict(bindings),
             sorted(source_refs, key=lambda row: json.dumps(row, sort_keys=True))]
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def encode_cursor(value, packed=False):
    """An opaque cursor: its JSON in URL-safe base64; ``packed`` (``z`` and the deflated JSON) only for an ``after``
    cursor naming a window's held rows (``_held_rows``), so every other stays as it was; "" for one past the inflate bound."""
    text = json.dumps(value, separators=(",", ":")).encode()
    if packed and len(text) > _UNPACKED_CURSOR_BYTES:  # one this server could not read back: none
        return ""
    return ("z" + base64.urlsafe_b64encode(zlib.compress(text, 9)).decode() if packed
            else base64.urlsafe_b64encode(text).decode()).rstrip("=")


def _row_key(key) -> bool:
    """A reading key ``[time, order or null, position]`` (``history_chronology``) as a client may hold it."""
    from ouroboros.presence_history import SOURCE_ORDER_LIMIT
    return (isinstance(key, list) and len(key) == 3 and type(key[0]) is str and len(key[0]) <= 64
            and (key[1] is None or (type(key[1]) is int and 0 <= key[1] < SOURCE_ORDER_LIMIT))
            and type(key[2]) is int and key[2] >= 0)


def _unpack_cursor(value):
    if not isinstance(value, str) or len(value) > _CURSOR_CHARS:
        raise ValueError
    packed = value.startswith("z")  # a plain cursor is base64 of ``{"``: it starts with ``e``
    encoded = value[packed:]
    decoded = base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True)
    if packed:
        inflate = zlib.decompressobj()
        decoded = inflate.decompress(decoded, _UNPACKED_CURSOR_BYTES)
        if not inflate.eof or inflate.unconsumed_tail:
            raise ValueError
    cursor = json.loads(decoded)
    if not isinstance(cursor, dict) or cursor.get("v") != 1 or cursor.get("kind") not in {"older", "page", "after"}:
        raise ValueError
    return cursor


def _cursor_window(cursor):
    return (not cursor or (cursor["kind"] == "page" and cursor.get("recent") is True),
            bool(cursor) and cursor["kind"] == "after")


def live_overlays(cursor, around):
    """Admission hints only; the assembly still validates selectors against the real room view."""
    if around is not None:
        return False, False
    try:
        recent, after = _cursor_window(_unpack_cursor(cursor) if cursor else None)
    except (ValueError, TypeError, RecursionError, zlib.error):
        return False, False  # the malformed cursor cannot select a page
    return recent or after, not cursor or after


def decode_cursor(value, thread_id, view):
    try:
        cursor = _unpack_cursor(value)
        for field in ("upper", "before"):
            if set(cursor[field]) != set(_SOURCES):
                raise ValueError
            if any(type(cursor[field][source]) is not int or cursor[field][source] < 0 for source in _SOURCES):
                raise ValueError
        # A time-ordered room's chat coordinates count its rows, continued from row keys (``chrono``):
        # ``[time, order or null, position]``.
        timed = str(cursor.get("view") or "").endswith(_CHRONOLOGICAL) and cursor["kind"] != "after"
        if any(cursor["before"][source] > cursor["upper"][source] for source in _SOURCES
               if not (timed and source == "chat")):
            raise ValueError
        keys = cursor.setdefault("chrono", None)
        if (keys is not None) != timed or (keys is not None and (
                not isinstance(keys, dict) or set(keys) - {"before", "lower", "origin"}
                or not (keys.get("origin") is None or (type(keys["origin"]) is int and keys["origin"] >= 0)) or any(
                    key is not None and not _row_key(key) for name, key in keys.items() if name != "origin"))):
            raise ValueError
        unfinished = cursor.setdefault("unfinished", [])
        if not isinstance(unfinished, list) or unfinished != sorted(set(unfinished) & set(_SOURCES)):
            raise ValueError
        if type(cursor.setdefault("quiet", False)) is not bool:  # see ``latest_arrival``
            raise ValueError
        if type(cursor.setdefault("notes", "")) is not str or len(cursor["notes"]) > 64:  # see ``notes_stamp``
            raise ValueError
        tasks = cursor.setdefault("tasks", {})  # see ``history_page_tokens``
        if not isinstance(tasks, dict) or any(type(seq) is not int or seq < 0 for seq in tasks.values()):
            raise ValueError
        held = cursor.setdefault("held", None)  # see ``_held_rows``: shown tasks' rows, per stream, below ``upper``
        if held is not None:
            if cursor["kind"] != "after" or not isinstance(held, dict) or set(held) - set(tasks):
                raise ValueError
            cursor["held"] = {task: _held_seqs(rows, cursor["upper"]) for task, rows in held.items()}
        if type(cursor.setdefault("revised", 0)) is not int or cursor["revised"] < 0:  # see ``_text_revision``
            raise ValueError
        if type(cursor.setdefault("newest", "")) is not str or len(cursor["newest"]) > 64:  # see ``latest_arrival``
            raise ValueError
        if type(cursor.setdefault("lifecycle", False)) is not bool:
            raise ValueError
        if set(cursor["quotas"]) != {"human", "progress"} or any(
            type(value) is not int or value < 0 for value in cursor["quotas"].values()
        ):
            raise ValueError
        if "pending" in cursor:
            pending = cursor["pending"]
            if (cursor["kind"] == "after" or cursor.get("recent") is True or not isinstance(pending, dict)
                    or not pending or pending.keys() - set(_SOURCES)):
                raise ValueError
            for source, rest in pending.items():
                if not isinstance(rest, list) or len(rest) != 2 or not cursor["before"][source]:
                    raise ValueError
                want, rows = rest
                quota = cursor["quotas"]["human" if source == "chat" else "progress"]
                if (type(want) is not int or not 0 < want <= quota
                        or type(rows) is not int or not 0 < rows <= _READ_CEILING_ROWS):
                    raise ValueError
        if cursor["kind"] == "page":
            answer = cursor.get("answer_seq")
            if answer is not None and (type(answer) is not int or not 0 <= answer < cursor["upper"]["chat"]):
                raise ValueError
            if type(cursor.get("recent")) is not bool or set(cursor["lower"]) != set(_SOURCES):
                raise ValueError
            if any(type(cursor["lower"][source]) is not int
                   or not 0 <= cursor["lower"][source] <= cursor["before"][source] for source in _SOURCES):
                raise ValueError
            pivots = cursor.get("pivots", {})
            if not isinstance(pivots, dict) or any(
                    source not in _SOURCES or source == "chat" and timed or cursor["recent"]
                    or type(seq) is not int or not cursor["lower"][source] <= seq < cursor["before"][source]
                    for source, seq in pivots.items()):
                raise ValueError
    except (ValueError, TypeError, KeyError, zlib.error):
        raise HistoryCursorError("history_cursor_invalid", 400) from None
    if cursor.get("chat_id") != thread_id or cursor.get("view") != view:
        raise HistoryCursorError("history_view_changed")
    return cursor


def notes_stamp(data_dir):
    """The owner-message annotations file's identity and length, taken before a read uses them: an
    ``after`` read that finds them changed cannot bring the window's older owner rows up to date,
    so it refuses (``history_delta_reset``) and the window takes its newest page again."""
    try:
        stat = (pathlib.Path(data_dir) / "logs" / _ANNOTATIONS_NAME).stat()
    except OSError:
        return ""
    return f"{stat.st_ino}:{stat.st_size}"


CHILD_IDENTITY = ("subagent_task_id", "root_task_id", "parent_task_id", "delegation_role", "subagent_role")


def legacy_speaker(typed, document):
    """As in search and room_messages, the stripped key supplies typed lineage. Only
    metadata can name a speaker on the original padded key. Never borrow its execution."""
    source = document if isinstance(document, dict) else {}
    metadata = source.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    role = typed.get("delegation_role") or metadata.get("delegation_role")
    # Keep the descriptive role spellings for subagent_message_meta, even on
    # an old task that split its links between the body and its metadata.
    links = {key: typed.get(key) or source.get(key) or metadata.get(key)
             for key in ("parent_task_id", "root_task_id", "subagent_role", "role")}
    return {"delegation_role": role, **links}


def prefetch_history_tasks(reads, rooms, cache, task_ids, *, speakers_only=False):
    """Only an exact live key may supply an effective result. Keep historical
    speakers apart from results, including failed reads, for the whole page."""
    from ouroboros.task_results import validate_task_id

    live, legacy = set(), {}
    for task_id in set(task_ids) - cache.keys():
        if not task_id:
            continue
        try:
            if validate_task_id(task_id) == task_id:
                live.add(task_id)
                continue
        except ValueError:
            pass
        cache[task_id] = {}  # no effective attempt, even if the normalized key names a live task
        legacy[task_id] = rooms.lineage(task_id)
    # Below the page, stop at the first actual message. Don't open every candidate's
    # replicas or follow its successors before the room predicate has even run.
    if live and not speakers_only:
        reads.prefetch(live)
    if not legacy:
        return
    # On the same key the display view also holds the child's descriptive role.
    wanted = {tid for tid, facts in legacy.items() if not facts.get("delegation_role") or (
        tid == tid.strip() and facts["delegation_role"].lower() == "subagent")}
    try:
        views = reads.views(wanted) if wanted else {}
    except StoreMigrating:
        raise
    except (StoreError, ValueError, RecursionError):  # a handoff may fail to decode after capture
        reads.failed = True
        views = None
    for tid, facts in legacy.items():
        document = (views or {}).get(tid)
        if tid in wanted and not isinstance(document, dict):
            if views is not None and reads.absent(tid) and (not facts or tid != tid.strip()):
                cache[tid] = {"_history_result_absent": True}
            else:  # unreadable, or the same key supplied lineage but no display document
                reads.failed = True
            continue
        cache["legacy_speaker", tid] = legacy_speaker(facts, document)


def lend_child_meta(row, meta, *, execution=False):
    """Return only fields the recency floor may take back. Identity alone
    places the child across attempts. A matching result also lends execution."""
    fields = meta if execution else CHILD_IDENTITY
    missing = {key: meta[key] for key in fields if key not in row or (key in CHILD_IDENTITY and not row[key])}
    defer = execution and not row.get("delegation_role")
    row.update(missing)
    return missing.keys() if defer else ()


class RoomLens(NamedTuple):
    """How one stream of a room is addressed in the store: its ``keys`` (``dialogue_store.probe_rows``
    columns and values) and, for the chat stream, the coordinates
    (``seqs``) of the owner rows a binding names without a client id, resolved by identity once per
    request. ``main_projects``, ``project_lineage`` and ``project_openings`` defer Main's addresses, a Project's
    descendants and its opening rows until all requested streams are frozen. When an idle Project ``after`` delta has
    both global stream ends unchanged, ``_history_sources`` clears ``project_lineage`` without
    expanding task/descendant probes (keeping ``appearance`` ``room:<chat>`` for gap checks); that
    idle lens is valid only for its empty ``[upper, upper)`` span and must not be reused for probes.
    Resolved keys keep their pending spans even for a later latest-arrival read in this request.
    ``room_membership.row_rooms`` decides each candidate.
    ``chrono``: the chat stream of a room holding imported earlier messages reads in time order
    (``history_chronology.ChronologicalSource``)."""

    keys: Tuple[Tuple[str, Any], ...]
    seqs: Tuple[int, ...] = ()
    chrono: bool = False
    main_projects: AbstractSet[int] | None = None
    imports: tuple | None = None
    project_lineage: Tuple[str, ...] | None = None
    project_openings: tuple | None = None  # a Project's opening refs: addressed after the freeze (``_history_sources``)


class OpeningRead:
    """Partial Project addresses need a unique original *before* computing the view. Hold its
    coordinate and the earlier import frontier: a backfill or a rival can arrive during this read."""

    def __init__(self, root, selected):
        from ouroboros.binding_keys import projectable_ref

        self.partial = {}
        older = any((ref := projectable_ref(row)) is not None and "row_sha256" not in ref
                    for row in selected.openings.values())
        self.imports = pending_imports(root, "chat") if older else None

    def resolve(self, root, ref):
        """Use the same partial address for the page and a copy outside its row quota."""
        from ouroboros.project_dialogue import _source_ref_identity, resolve_owner_message_source
        if "row_sha256" in ref:
            return resolve_owner_message_source(root, ref)
        key = _source_ref_identity(ref)
        if key not in self.partial:
            raise StoreError("Project opening unavailable")
        if entry := self.partial[key]:
            return entry.row
        if self.imports and self.imports[1] != ():
            raise StoreMigrating("Project opening still importing")
        ds.require_imported(root, "chat")
        return None

    def unresolved(self, row):
        from ouroboros.chat_chain import _row_chat_id
        from ouroboros.project_dialogue import _entry_source_identities
        from ouroboros.room_membership import binding_origin_allowed

        return (self.imports and self.imports[1] != () and binding_origin_allowed(_row_chat_id(row), row)
                and any(self.partial[k] is None for k in self.partial.keys() & _entry_source_identities(row)))


def room_lens(data_dir: pathlib.Path, thread_id: int, project_chat_ids: AbstractSet[int], source_refs: list,
               bindings_by_task: Dict[str, int], *, opening=None) -> Dict[str, RoomLens]:
    """Prepare the room's address plan per stream. For Main or a Project, use
    ``history_source(...).lens`` or a non-idle page's resolved lens for the full probes (an idle
    Project ``after`` delta leaves task/descendant probes out because its span is empty). Only after
    freezing the requested streams can the reader discover their addresses or descendants without
    losing a first arrival. A Project reads its own chat, the lineage columns for
    bound tasks and their descendants (even a missing child can name one as its parent) and
    the owner rows its bindings name (by client id, else by chat and time). Other rooms
    probe their stored chat only. Main adds question pointers to ``chat_chain.main_room_probes``,
    including rows with no chat but excluding hidden and agent-to-agent chats.
    It skips place chats so a bulk import cannot bury Main's rows, but keeps their narration."""
    if thread_id in project_chat_ids:
        lineage = tuple(sorted(task for task, chat in bindings_by_task.items() if chat == thread_id)) or None
        own = (("chat_id", thread_id),)
        # A partial address has already been resolved for the cursor view. Exact refs still need a seek.
        seqs = tuple(sorted({e.seq for e in opening.partial.values() if e is not None})) if opening else ()
        refs = tuple(ref for ref in source_refs if not opening or "row_sha256" in ref)
        return {"chat": RoomLens((*own, ("appearance", f"room:{thread_id}")), seqs, project_lineage=lineage,
                                 project_openings=refs or None, imports=opening.imports if opening else None),
                "progress": RoomLens(own, project_lineage=lineage)}
    if thread_id != 1:
        from ouroboros.place_arrivals import holds_history_import

        own = RoomLens((("chat_id", thread_id),))
        return {"chat": own._replace(chrono=holds_history_import(data_dir, thread_id)), "progress": own}
    questions = tuple(("kind", kind) for kind in QUESTION_HISTORY_KINDS)
    return {"chat": RoomLens(questions, main_projects=project_chat_ids),
            "progress": RoomLens((), main_projects=project_chat_ids)}


class HistorySource:
    """One stream of one room, frozen at ``upper`` (the stream's end when None).

    ``recent``/``older`` page the room's rows newest first through the lens's probes, bounded by
    physical work and the import frontier (``floor``). Older reads also stop at the counted quota.
    ``replay`` reads the frozen coordinates again. Every answer carries the coordinate the page reached and the
    gaps its range holds (lines the import skipped, a segment it could not import)."""

    chain = _CHAIN_WITNESS  # the coverage span's witness

    def __init__(self, root: pathlib.Path, source: str, lens: RoomLens, upper=None):
        self.root, self.source, self.lens = pathlib.Path(root), source, lens
        end = ds.stream_end(self.root, source)
        self.upper = end if upper is None else int(upper)
        if not 0 <= self.upper <= end:
            raise HistoryCursorError("history_cursor_invalid", 400)  # a boundary this store never gave
        self.warm = None  # the room rule's lineage batch read (``RoomResolver.warm``), before rows are counted
        self.warm_speakers = None  # the bounded search below a recent page also needs original speaker keys
        _, self.pending = lens.imports or pending_imports(self.root, source)
        if self.pending is None:
            raise StoreMigrating("Dialogue history is still importing")
        self.floor = pending_floor(self.pending, self.upper)
        self.counted = 0

    @property
    def horizon(self) -> int:
        """The coordinate right after the frozen rows: what a page reaching the present ends at."""
        return self.upper

    def coordinate(self, entry) -> int:
        return entry["history_position"]["offset"]

    def _warmed(self, rows):
        """``rows``, after their tasks' lineage (and their ancestors') was read in batches."""
        if self.warm is not None and rows:
            self.warm({str(row.get(key) or "").strip() for row in rows for key in ("task_id", "parent_task_id", "root_task_id")
                       if isinstance(row, dict)} - {""})
        if self.warm_speakers is not None:
            self.warm_speakers((str(row.get("task_id") or "") for row in rows), speakers_only=True)
        return rows

    def _stored_entry(self, row):
        from ouroboros.chat_chain import source_row_id
        from ouroboros.chat_references import projection_fields
        body = {**row.row, ds.ROW_SHA_KEY: source_row_id(row.row)}
        return {**body, **projection_fields(body, self.root, progress=self.source == "progress"), "history_id": row.history_id,
                "history_position": {"source": self.source, "offset": row.seq}, "_history_end": row.end}

    def _entries(self, rows):
        return self._warmed([self._stored_entry(row) for row in rows])

    def _candidates(self, lower: int, before: int, *, newest_first: bool = True, max_bytes=None, limit=_PROBE_ROWS):
        """One probe of the room union, including exact owner positions before bounding body reads."""
        return ds.probe_rows(self.root, self.source, self.lens.keys, before=before, lower=lower,
                             limit=limit, newest_first=newest_first, max_bytes=max_bytes, seqs=self.lens.seqs)

    def gaps(self, lower: int, upper: int) -> set:
        """The gap names of ``[lower, upper)``: the lines the import skipped there, a segment it
        could not import. A range the import has not reached is not a gap but "still importing"."""
        if lower >= upper:
            return set()
        coverage = ds.range_coverage(self.root, self.source, lower=lower, upper=upper)
        if coverage["pending"]:
            raise StoreMigrating("Dialogue history is still importing")
        names = {UNIMPORTABLE} if coverage["mismatch"] else set()
        if coverage["gaps"]:
            names.update(_GAP_NAMES.get(gap.kind, gap.kind) for gap in skipped_between(self.root, self.source, lower, upper))
        return names

    def _probe_gaps(self, lower, upper):
        # An import can finish between discovering Main's keys and checking coverage. Only
        # overlapping probes can then lack an address. A pivot fetched directly needs no keys.
        if lower < pending_floor(self.pending, upper):
            raise StoreMigrating("Dialogue history is still importing")
        return self.gaps(lower, upper)

    def recent(self, want, counts):
        """Read until quota AND recent window, the import frontier or the read ceiling.

        A zero conversation quota still reads the window: chat's review overlays can spend progress quota.
        """
        return self._page(self.upper, want, counts, _READ_CEILING_ROWS, window=True)

    def older(self, before, want, counts, ceiling=None, *, byte_ceiling=None):
        """Consume one backward page of ``want`` counted rows below ``before``; the read ceiling
        ends it early, as ``byte_ceiling`` does once the stored rows read reach that many bytes. The
        crossing row is read whole and no body past it is decoded. At the import
        frontier nothing older is readable yet: the page is empty and stays at the frontier (the
        request's caller answers "still importing")."""
        self.floor = pending_floor(self.pending, before)
        if want <= 0 or before == self.floor:
            return [], before, set()
        return self._page(before, want, counts, _READ_CEILING_ROWS if ceiling is None else ceiling,
                          byte_ceiling=byte_ceiling)

    def _page(self, before, want, counts, ceiling, window=False, *, byte_ceiling=None):
        top, selected, read, seen = before, [], 0, 0
        self.counted = 0
        budget = None if byte_ceiling is None else ReadBudget(byte_ceiling)
        while True:
            limit = min(_PROBE_ROWS, ceiling - read)
            rows = self._candidates(self.floor, before, limit=limit, max_bytes=budget)
            for step, entry in enumerate(self._entries(rows), 1):  # newest first
                selected.append(entry)
                before = entry["history_position"]["offset"]
                self.counted += bool(counts(entry))
                read += 1
                if window:  # Preserve the newest projection's allocated-span threshold.
                    seen += entry["_history_end"] - before
                windowed = not window or read >= _RECENT_WINDOW_ROWS or seen >= _RECENT_WINDOW_BYTES
                byte_cut = step == len(rows) and budget is not None and budget.remaining <= 0
                if (self.counted >= want and windowed) or read >= ceiling or byte_cut:
                    if budget is not None and step == len(rows) and (
                        (not byte_cut and len(rows) < limit) or before == self.floor or not ds.has_probe_rows(
                            self.root, self.source, self.lens.keys, lower=self.floor, before=before, seqs=self.lens.seqs)
                    ):
                        before = self.floor
                    return list(reversed(selected)), before, self.gaps(before, top)
            if len(rows) < limit:  # the room's rows above the frontier are exhausted
                return list(reversed(selected)), self.floor, self.gaps(self.floor, top)

    def task_pivot(self, task_id, member, in_room=None):
        """``(state, row)`` of ``task_id`` in this stream: ``found`` and its earliest row the room draws,
        ``moved`` when its rows here belong to another room (``in_room`` says which rows the room's rule
        keeps), ``none`` when the stream holds none the room could show. The task's rows are one indexed
        probe, oldest first, never a walk of the room's history."""
        self._warmed([{"task_id": task_id}])  # its lineage, before membership is judged
        seen, lower = False, 0
        while True:
            rows = ds.probe_rows(self.root, self.source, [("task_id", task_id)], before=self.upper, lower=lower,
                                 limit=_PROBE_ROWS, newest_first=False)
            for entry in self._entries(rows):
                if member(entry):
                    return "found", entry
                seen = seen or in_room is None or not in_room(entry)
            if len(rows) < _PROBE_ROWS:
                return ("moved" if seen else "none"), None
            lower = rows[-1].seq + 1

    def ahead(self, start, want, counts, ceiling=None):
        """The room's rows from ``start`` on, oldest first, until ``want`` counted rows, the frozen end
        or the read ceiling (the mirror of ``older``): the rows, where the read stopped and its gaps."""
        if want <= 0:
            return [], start, set()
        ceiling = _READ_CEILING_ROWS if ceiling is None else ceiling
        selected, counted, position = [], 0, start
        while position < self.upper:
            rows = self._candidates(position, self.upper, newest_first=False)
            for entry in self._entries(rows):
                selected.append(entry)
                counted += bool(counts(entry))
                if counted >= want or len(selected) >= ceiling:
                    return selected, entry["_history_end"], self._probe_gaps(start, entry["_history_end"])
            if len(rows) < _PROBE_ROWS:
                break
            position = rows[-1].seq + 1
        return selected, self.upper, self._probe_gaps(start, self.upper)

    def replay(self, lower, before):
        """Re-read one frozen page by its coordinates: the same room view, the same rows."""
        if self.pending:  # A jump can end before a later archive. Keep the frontier just below this page.
            self.floor = pending_floor(self.pending, before)
        rows, start = [], lower
        while start < before:
            page = self._candidates(start, before, newest_first=False)
            rows.extend(page)
            if len(page) < _PROBE_ROWS:
                break
            start = page[-1].seq + 1
        return self._entries(rows), lower, self._probe_gaps(lower, before)


def history_source(root, source, lens, upper=None, *, physical=False):
    """Open just the requested stream for search or a narrowed gap read."""
    return _history_sources(root, {source: lens}, {source: upper}, physical=physical)[source]


def _history_sources(root, lenses, upper=None, *, physical=False, after_upper=None):
    """Freeze each stream before finding Main's addresses or a Project's descendants, so an after cursor
    cannot skip a first arrival. A Project ``after`` delta skips descendants only when both global stream
    ends (``chat`` and ``progress``) are unchanged; the resulting idle lens omits task/descendant probes
    (keeping room keys such as ``appearance`` ``room:<chat>``) and is valid only for its empty span."""
    readers = {}
    for source, lens in lenses.items():
        bound = upper[source] if upper is not None else None
        if source == "chat" and getattr(lens, "chrono", False) and not physical:
            from ouroboros.gateway.history_chronology import ChronologicalSource

            readers[source] = ChronologicalSource(root, lens, bound)
        else:
            readers[source] = HistorySource(root, source, lens, bound)
    quiet_after = (after_upper is not None and set(readers) == set(_SOURCES)
                   and all(after_upper.get(source) == reader.upper for source, reader in readers.items()))
    chat = readers.get("chat")
    if chat is not None and (refs := getattr(chat.lens, "project_openings", None)):
        # A backfill after this lookup must still be visible in the captured import frontier.
        found = {} if quiet_after else owner_message_entries(root, refs)
        seqs = set(chat.lens.seqs).union(e.seq for e in found.values() if e is not None)
        chat.lens = chat.lens._replace(seqs=tuple(sorted(seqs)),
                                       project_openings=None, imports=(chat.floor, chat.pending))
    first = next(iter(lenses.values()))
    # All streams of one room carry the same reservations, including an empty set for Main.
    projects = getattr(first, "main_projects", None)
    if projects is not None:
        probes, _ = main_room_probes(root, projects, readers.keys(), browser=True)
        for source, reader in readers.items():
            reader.lens = reader.lens._replace(keys=(*probes[source], *reader.lens.keys),
                                               main_projects=None, imports=(reader.floor, reader.pending))
    lineage = getattr(first, "project_lineage", None)
    if lineage is not None:
        tasks = () if quiet_after else sorted(reached_tasks(root, lineage))
        probes = tuple((field, task) for task in tasks for field in ("task_id", "parent_task_id", "root_task_id"))
        for source, reader in readers.items():
            shown = (("appearance", f"task:{task}") for task in tasks) if source == "chat" else ()
            reader.lens = reader.lens._replace(keys=(*reader.lens.keys, *probes, *shown), project_lineage=None)
    return readers


def select_history_page(data_dir, thread_id, view, cursor, quotas, predicates, caps, lens, notes="", warm=None,
                        around=None, thread_filter=None, row_target=None, repair=""):
    """``lens``: the room's ``RoomLens`` per stream (``history._room_lens``); ``notes``:
    ``notes_stamp``; ``warm``: the room rule's lineage batch read, given rows before they are counted;
    ``around``: a task or exact row (``row_target`` is its resolved source/seq); ``thread_filter``: the
    room rule and stored-chat coercion it decides membership with (``room_member_predicate``); ``repair``:
    the client's ``?repair=`` (``REPAIR_SETTLED``: it applies ``repairs``, so the window's rows of a settled
    task it shows are selected again with the arrivals, ``repair_ids``, instead of a refusal).
    A chronological room has its own view: its cursors never continue a stored-order chain."""
    repair = repair == REPAIR_SETTLED
    lens = dict(lens)  # keep the resolved keys for this page's gap and latest-arrival reads only
    if lens["chat"].chrono:
        view = f"{view}{_CHRONOLOGICAL}"
    if around is not None:
        if cursor:
            raise HistoryCursorError("history_around_invalid", 400)  # a page starts at one place
        return _select_around(data_dir, thread_id, view, parse_around(around), quotas, predicates, lens, notes, warm,
                              room_member_predicate(*thread_filter), row_target)
    continuation = decode_cursor(cursor, thread_id, view) if cursor else None
    if continuation and (decoded := DECODED_CURSOR.get()) is not None:
        decoded["kind"] = continuation["kind"]
    settled, repair_ids, held, revised = set(), set(), None, 0
    if repair and (not continuation or continuation["kind"] == "after"):
        revised = _text_revision(data_dir)  # taken before the rows: a revision after it is a change
    if continuation and continuation["kind"] == "after":
        # Words revised in place since the window's newest page reach it only through a newest page.
        held = continuation["held"] if repair and continuation["revised"] == revised else None
        changed, settled = ("notes_changed", set()) if continuation["notes"] != notes else _settled_since(
            data_dir, continuation["tasks"], held)
        if changed:
            raise HistoryCursorError("history_delta_reset", detail=changed)
    if continuation:
        quotas = continuation["quotas"]
        if any(quotas[key] > caps[key] for key in quotas):
            raise HistoryCursorError("history_cursor_invalid", 400)
    recent, after = _cursor_window(continuation)
    # Only older workload cuts can leave a batch unfinished. A finished
    # stream waits for its peer without starting another batch; a page
    # handle freezes the remainder alongside the selected rows.
    pending = continuation.get("pending") if continuation else None
    pivots = continuation.get("pivots", {}) if continuation and continuation["kind"] == "page" else {}
    remainder = {}
    selections, upper, before, page_ends, importing = {}, {}, {}, {}, []
    horizon, chains, chrono = {}, {}, {}
    # An after read freezes fresh ends. Every other continuation keeps the cuts its cursor froze.
    readers = _history_sources(data_dir, lens, continuation["upper"] if continuation and not after else None,
                               physical=after, after_upper=continuation["upper"] if after else None)
    for source, quota in (("chat", "human"), ("progress", "progress")):
        reader = readers[source]
        lens[source] = reader.lens
        reader.warm = warm
        timed = source == "chat" and getattr(lens[source], "chrono", False) and not after
        if timed and continuation:
            reader.keys = continuation["chrono"] or {}
        upper[source], horizon[source], chains[source] = reader.upper, reader.horizon, reader.chain
        page_ends[source] = continuation["before"][source] if continuation and not after else reader.horizon
        if after:
            seen = continuation["upper"][source]
            if not seen <= reader.upper or reader.upper - seen > _DELTA_CEILING_BYTES:
                raise HistoryCursorError("history_delta_reset", stream=source,
                                         detail="delta_byte_limit" if seen <= reader.upper else "stream_rewound")
            selections[source] = reader.replay(seen, reader.upper)
            if selections[source][2]:  # rows it could not read stay unaccounted for
                raise HistoryCursorError("history_delta_reset", detail="replay_gap", stream=source)
            if lens[source].chrono and any(isinstance(entry.get("historical_import"), dict)
                                           for entry in selections[source][0]):
                # Earlier messages imported since land inside the window's past, not after it.
                raise HistoryCursorError("history_delta_reset", detail="historical_import", stream=source)
            if settled:  # the window's rows of the tasks that settled, projected with what arrived
                entries, lower, gaps = selections[source]
                again = _held_entries(reader, held, settled, source)
                repair_ids.update(entry["history_id"] for entry in again)
                selections[source] = (again + entries, lower, gaps)  # in stored order: ties keep it
        elif continuation and continuation["kind"] == "page":
            # The pivot can predate admission: a row by task id alone, written in Main, whose
            # task is now native to a Project without ever having acquired an explicit binding.
            # A cursor supplies a coordinate, never membership. Union it before the usual filter.
            if source in pivots:
                reader.lens = lens[source]._replace(seqs=(*lens[source].seqs, pivots[source]))
            selections[source] = reader.replay(continuation["lower"][source], page_ends[source])
            if source in pivots:
                hit = next((row for row in selections[source][0] if reader.coordinate(row) == pivots[source]), None)
                if hit is None or not room_member_predicate(*thread_filter)(hit, source == "progress"):
                    raise HistoryCursorError("history_view_changed")
        elif continuation:
            want, allowance = pending.get(source, (0, 0)) if pending else (quotas[quota], _READ_CEILING_ROWS)
            selections[source] = reader.older(page_ends[source], want, predicates[source],
                                               min(_PAGE_ROWS, allowance), byte_ceiling=_PAGE_BYTES)
            entries, lower, _gaps = selections[source]
            left = allowance - len(entries)
            if lower > reader.floor and 0 < left and want > reader.counted:
                remainder[source] = [want - reader.counted, left]
        else:
            selections[source] = reader.recent(quotas[quota], predicates[source])
        before[source] = selections[source][1]
        if timed:
            chrono[source] = {"lower": reader.lower_key, "top": reader.top_key, "origin": reader.keys.get("origin")}
        if not after and 0 < reader.floor == before[source]:
            importing.append(source)
    if importing and not any(selections[source][0] for source in _SOURCES):
        raise StoreMigrating("Dialogue history is still importing")  # nothing on this page is readable yet
    evidence = []
    answer_seq = continuation.get("answer_seq") if continuation and continuation["kind"] == "page" else None
    if answer_seq is not None:
        entry = ds.row_at(data_dir, "chat", answer_seq)
        if not entry or entry.row.get("type") != "quiz_answer" or not room_member_predicate(*thread_filter)(entry.row, False):
            raise HistoryCursorError("history_cursor_invalid", 400)
        evidence = [entry.row]
    return {"v": 1, "chat_id": thread_id, "view": view, "upper": upper, "unfinished": [],
            "answer_seq": answer_seq, "projection_entries": evidence, "pivots": pivots,
            "quotas": quotas, "recent": recent, "after": after, "replayed": bool(continuation),
            "quiet": bool(continuation and continuation["quiet"]), "lens": lens, "notes": notes,
            "selections": selections, "before": before, "page_ends": page_ends, "importing": importing,
            "pending": pending if continuation and continuation["kind"] == "page" and not recent else remainder,
            "horizon": horizon, "chains": chains, "chrono": chrono,
            "repair": repair, "repaired": settled, "repair_ids": repair_ids, "held": held,
            "revision_now": (lambda: _text_revision(data_dir)) if settled else None,  # read again once projected
            "revised": continuation["revised"] if after else revised,
            **({key: continuation[key] for key in ("tasks", "newest", "lifecycle")} if after else {})}


def _select_around(data_dir, thread_id, view, task_id, quotas, predicates, lens, notes, warm, member, row_target=None):
    """The page around one task in this room (DESIGN "Room work status"): per stream, a quarter of
    the quota of the room's rows before the task's earliest row of the room, that row, and the rest
    after it -- never a walk of the room from the present. ``anchor`` says what was found: ``found``
    and the row a client lands on, ``moved`` (the task's rows belong to another room) or ``absent``
    (the store holds no row of it a client could show; while the archive still imports that is not
    known yet: 503 ``migrating``). ``row_target`` instead pins one resolved source/seq, with no task
    fallback; an owner's answer to a card pins its question's row (DESIGN "Replies"), the anchor still the answer's.
    A stream holding none of the target's rows has no known place near it: the page and the chain it starts carry
    none of that stream (its quota is 0, so its coverage is unknown) and the page names the gap (``around_unpositioned``)."""
    quotas = dict(quotas)
    page = {"v": 1, "chat_id": thread_id, "view": view, "upper": {}, "unfinished": [], "quotas": quotas,
            "recent": False, "after": False, "replayed": False, "quiet": False, "lens": lens, "notes": notes,
            "selections": {}, "before": {}, "page_ends": {}, "importing": [], "horizon": {}, "chains": {},
            "chrono": {}}
    readers = _history_sources(data_dir, lens)
    pivots, states, target = {}, set(), None
    for source, reader in readers.items():
        lens[source] = reader.lens
        reader.warm = warm
        page["upper"][source] = reader.upper
        page["horizon"][source], page["chains"][source] = reader.horizon, reader.chain
        progress = source == "progress"
        if row_target is not None:
            entry = ds.row_at(data_dir, source, row_target["seq"]) if source == row_target["source"] else None
            pivots[source] = reader._entries([entry])[0] if entry and member(entry.row, progress) else None
            state = "none"
            if pivots[source] is not None:
                quotas["progress" if progress else "human"] = max(1, quotas["progress" if progress else "human"])
                target = pivots[source]
                question = row_target.get("question")
                if question and member(question.row, False):
                    pivots[source] = reader._entries([question])[0]
                    # One exact source is projection evidence, not a delivered span. Its page replay keeps it.
                    page.update(answer_seq=entry.seq, projection_entries=[entry.row])
        else:
            state, pivots[source] = reader.task_pivot(task_id, lambda row, progress=progress: member(row, progress),
                                                      lambda row, progress=progress: member.in_room(row, progress))
        states.add(state)
    if not row_target and not any(pivots.values()) and any(reader.floor for reader in readers.values()):
        raise StoreMigrating("Dialogue history is still importing")  # its rows may be in a segment not imported yet
    for source, quota in (("chat", "human"), ("progress", "progress")):
        reader, pivot, counts, want = readers[source], pivots[source], predicates[source], quotas[quota]
        if pivot is None or not any(pivots.values()):
            page["selections"][source], quotas[quota] = ([], 0, {"around_unpositioned"}), 0
            page["before"][source] = page["page_ends"][source] = 0
            if lens[source].chrono:  # its cursors still name the (empty) cuts their view decodes
                page["chrono"][source] = {"lower": None, "top": None, "origin": None}
            continue
        start, older_want = reader.coordinate(pivot), want // _AROUND_OLDER_SHARE
        if lens[source].chrono:
            reader.pin(pivot)
            page["chains"][source] = reader.chain  # a time-ordered pivot begins a chain of its own
        else:
            page.setdefault("pivots", {})[source] = start
        older, lower, older_gaps = reader.older(start, older_want, counts)
        newer, end, newer_gaps = reader.ahead(pivot["_history_end"], want - older_want - bool(counts(pivot)), counts)
        page["selections"][source] = (older + [pivot] + newer, lower, older_gaps | newer_gaps | reader.gaps(start, pivot["_history_end"]))
        page["before"][source], page["page_ends"][source] = lower, end
        if "_chrono_key" in pivot:
            page["chrono"][source] = {"lower": (older or [pivot])[0]["_chrono_key"], "top": reader.top_key,
                                      "origin": reader.keys.get("origin")}
        if 0 < reader.floor == lower:
            page["importing"].append(source)
    anchor = target or pivots["chat"] or pivots["progress"]  # an exact target keeps its own id, wherever the page stands
    identity = {"row_address": task_id, "chat_id": thread_id} if row_target else {"task_id": task_id}
    page["anchor"] = ({"state": "found", **identity, "history_id": anchor["history_id"]} if anchor else
                      {"state": "unavailable" if row_target else "moved" if "moved" in states else "absent", **identity})
    return page


def _settled_since(data_dir, tasks, held=None):
    """Which change of a task the window shows sends it to its newest page again, "" for none, and the
    settled tasks this read answers instead: one that changed since its read while it no longer runs
    (a question that closed, a late phase that settled). Its new rows cannot say so for the rows the window
    already holds; a running task's rows carry its facts. A task whose rows the cursor ``held`` (a client
    that applies ``repairs``) is answered by those rows projected anew; any other is ``task_settled``.
    Unknown is a change: a task gone (``task_missing``) or versions unread (``task_versions_unavailable``)."""
    if not tasks:
        return "", set()
    from ouroboros import task_store
    from ouroboros.task_status import FINAL_STATUSES

    try:
        now = task_store.task_versions(data_dir, tasks)
    except Exception:
        return "task_versions_unavailable", set()
    settled = set()
    for task_id, seen in tasks.items():
        if task_id not in now:
            return "task_missing", set()
        seq, status, owes = now[task_id]
        if seq != seen and status in FINAL_STATUSES and not (owes and status in ("completed", "failed")):
            # settled since (a cancelled record is terminal even while it owes its late phase)
            if held is None or task_id not in held:
                return "task_settled", set()
            settled.add(task_id)
    return "", settled


def _held_seqs(rows, upper):
    """A held task's rows as an ``after`` cursor carries them (``_held_steps``): per stream (``_SOURCES``) the
    first coordinate, then each next one's step from the one before (at least 1), all below the stream's ``upper``."""
    if not isinstance(rows, list) or len(rows) != len(_SOURCES):
        raise ValueError
    decoded = []
    for source, steps in zip(_SOURCES, rows):
        if not isinstance(steps, list) or any(type(step) is not int or step < bool(index) for index, step in enumerate(steps)):
            raise ValueError
        seqs = list(itertools.accumulate(steps))
        if seqs and seqs[-1] >= upper[source]:
            raise ValueError
        decoded.append(seqs)
    return decoded


def _held_steps(seqs):
    return [seq - prior for prior, seq in zip([0, *seqs], seqs)]


def _held_entries(reader, held, settled, source):
    """The rows of the ``settled`` tasks the window holds in ``source``, read by their coordinates: the read sends
    them again, projected with the page (``repairs``). A row it cannot read leaves the window unaccounted for."""
    seqs = sorted({seq for task in settled for seq in held[task][_SOURCES.index(source)]})
    rows = ds.rows_at(reader.root, source, seqs) if seqs else {}
    if len(rows) != len(seqs):
        raise HistoryCursorError("history_delta_reset", detail="replay_gap", stream=source)
    return reader._entries([rows[seq] for seq in seqs])


def history_page_coverage(page, stream_gaps):
    """Delivered spans, called AFTER quota/lineage deferrals.

    A projected origin, detail overlay or shared row ID proves no delivered span.
    A quota-disabled stream is unknown, even when it emits [] and no continuation.
    Gaps (lines the import skipped, a segment it could not import) remain part of
    the coverage evidence. A stored-order read names one constant chain: the store's
    coordinates are durable. A time-ordered chat span names its frozen end, and its
    ``keys`` name its cuts by row key (``_chrono_bound``), comparable across its reads;
    a span that delivered no rows (a progress-only continuation parks chat) names no
    cuts, so it claims no key coverage.
    """
    chains = page.get("chains", {})
    spans = {source: ({"from": page["before"][source], "to": page["page_ends"][source],
                       "chain": chains.get(source, _CHAIN_WITNESS), "gaps": sorted(stream_gaps[source])}
                      if page["quotas"]["human" if source == "chat" else source] else None)
             for source in _SOURCES}
    keys = (page.get("chrono") or {}).get("chat")
    if keys and spans["chat"] is not None and page["before"]["chat"] < page["page_ends"]["chat"]:
        # At the beginning an empty [0, 0) would otherwise name both null cuts: the entire room.
        start = _chrono_bound(page, "chat", page["before"]["chat"])
        if start is not None or not page["before"]["chat"]:  # a lower cut at the present has no key: unknown
            spans["chat"]["keys"] = {"from": start, "to": keys["top"], "frozen": page["upper"]["chat"]}
    return {"v": 1, "view": page["view"], "upper": {**page["upper"], **page.get("horizon", {})}, "spans": spans}


def window_metadata(
    stream_limits: tuple[tuple[int, int, bool], ...],
    rows_dropped: bool,
    lineage_truncated: bool,
    stream_gaps: Dict[str, set[str]] | None = None,
    importing: tuple = (),
) -> Dict[str, Any]:
    """Additive window metadata (perf2 P3; frozen contract extended explicitly).

    The reader learns WHETHER this window is the complete reachable history
    and WHAT bounded it. Excess matching rows mean quota slicing. A requested
    stream can also stop short of its start at its quota or read ceiling ("quota").
    A zero quota requests no rows. Other bounds are the lineage cap ("lineage_cap"),
    a stream gap (``<stream>_<gap>``) or the archive import's frontier
    (``<stream>_importing``: older rows exist and are not readable yet). The client
    gates its "Load older" affordance on this instead of guessing; no existing
    field changes meaning."""
    stream_limited = any(
        rows > quota or (quota != 0 and not reached_start)
        for rows, quota, reached_start in stream_limits
    )
    truncated_by = ["quota"] if rows_dropped or stream_limited else []
    if lineage_truncated:
        truncated_by.append("lineage_cap")
    for stream in ("chat", "progress"):
        for gap in (*sorted((stream_gaps or {}).get(stream, set())), *([IMPORTING] if stream in importing else [])):
            cause = f"{stream}_{gap}"
            if cause not in truncated_by:
                truncated_by.append(cause)
    return {"complete": not truncated_by, "truncated_by": truncated_by}


def delivered_history_gaps(root, page, stream_gaps):
    """Recheck narrowed import spans; projection failures have no narrower proof. A Project page
    reaching rows the appearance index has not derived yet (``room_appearances``: a store from
    before it, an older body's rows) may lack a row written elsewhere: ``appearances_deriving``;
    one reaching a Reply that could join it but whose saved target cannot be read now:
    ``reply_target_unreadable`` (``room_appearances.read_gaps``, as memory and evidence reads name them)."""
    from ouroboros.room_appearances import read_gaps

    import_gaps = {*_GAP_NAMES.values(), UNIMPORTABLE}
    for source in _SOURCES:
        if page["before"][source] == page["selections"][source][1]:
            continue
        reader = history_source(root, source, page["lens"][source], page["upper"][source],
                                physical=page.get("after", False))
        stream_gaps[source] = (stream_gaps[source] - import_gaps) | reader.gaps(
            page["before"][source], page["page_ends"][source])
    shown = [key for column, key in getattr(page["lens"]["chat"], "keys", ()) if column == "appearance"]
    if page.get("quotas", {}).get("human", True) and shown:
        start, end = page["before"]["chat"], page["page_ends"]["chat"]
        missing = read_gaps(root, page["chat_id"], shown, start, end)
        stream_gaps["chat"] |= missing
        # A quiet page proves absence only across its whole search. It can have looked
        # below the delivered span, whose own coverage must keep its actual boundaries.
        searched = page.get("quiet_from")
        if searched is not None and (missing or searched < start and read_gaps(
                root, page["chat_id"], shown, searched, start)):
            page["quiet_below"] = False
            page["arrival_incomplete"] = True
    return stream_gaps


def history_page_tokens(page, messages=(), reads=None, partial=False):
    """The conversation decides whether older history remains. At its floor, only
    the unfinished portion of an already started progress batch can continue.
    A narration-only read (no human quota) pages narration.

    The ``after`` cursor also carries what its window shows besides rows: the version of each
    task the projection read (``reads``, the page's ``TaskReads``), the newest message's time and
    whether a running skill operation was shown. A later ``after`` read refuses when a shown task
    settled or changed without running, or the operation is gone (``history_delta_reset``). ``partial``: the read
    failed or projected part-way, so its caller drops ``after_cursor`` and a settlement is answered by the newest
    page, never by ``repairs`` no window can continue from."""
    anchor = page.get("anchor")
    if anchor is not None and anchor["state"] != "found":  # an around read with no place to land: no page
        return {"has_more": False, "next_cursor": None, "page_cursor": None, "anchor": anchor}
    state = {key: page[key] for key in ("v", "chat_id", "view", "upper", "unfinished", "quotas")}
    before = {source: position if page["quotas"]["human" if source == "chat" else source] else 0
              for source, position in page["before"].items()}
    pending = {source: rest for source, rest in (page.get("pending") or {}).items() if before[source]}
    has_more = bool(before["chat"] or pending) if page["quotas"]["human"] else any(before.values())
    versions, overlaid = getattr(reads, "versions", {}), getattr(reads, "overlaid", set)
    # Tasks whose facts the rows show: not an owner's row, a notice naming another room's task or a pointer.
    shown = {str(row.get("task_id")) for row in messages if row.get("task_id") and row.get("role") != "user"
             and row.get("system_type") not in ROOM_FIXED_ROW_TYPES}
    lifecycle = any(row.get("lifecycle_virtual") for row in messages)
    if page.get("after") and page.get("lifecycle") and not lifecycle:  # the shown operation ended: nothing here says so
        raise HistoryCursorError("history_delta_reset", detail="lifecycle_ended")
    tasks = {**page.get("tasks", {}), **{tid: versions[tid] for tid in sorted(overlaid(shown)) if tid in versions}}
    issues = page.get("after") or (page["recent"] and not page["replayed"])  # the reads that name new arrivals
    held = _held_rows(page, messages, shown, reads) if page.get("repair") and issues else None
    if page.get("repair") and page.get("after"):
        if page["repaired"] and (held is None and page.get("held") is not None or partial
                                 or page["repaired"] - shown or held is not None and page["repaired"] - set(held)
                                 or page["repaired"] - versions.keys()  # its document went: no version to move on from
                                 or page["revision_now"]() != page["revised"]):
            # A task sent again turned out to need another's rows, shows no facts of its own on them now (its version
            # would never move), the read failed or projected part-way (rows it left, or arrivals past a fault: no
            # cursor follows), or words were revised in place since the revision this read was taken at (they reach
            # a window only through a newest page): the newest page.
            raise HistoryCursorError("history_delta_reset", detail="task_settled")
        # A task's earlier rows keep the version they were projected at until a read sends them again (``repairs``).
        tasks.update((task, seq) for task, seq in page.get("tasks", {}).items() if task not in page["repaired"])
    if held is not None:
        held = {task: [_held_steps(seqs) for seqs in rows] for task, rows in held.items() if task in tasks}
    arrivals = {**state, "kind": "after", "before": dict(page["upper"]), "quiet": False, "notes": page["notes"],
                "tasks": tasks, "newest": page.get("newest", ""), "lifecycle": lifecycle}
    # Held rows always travel packed (a request line stays short behind a proxy); too many even so: none held.
    after_cursor = encode_cursor({**arrivals, "held": held, "revised": page["revised"]}, packed=True) if held is not None else ""
    issued = _CURSOR_CHARS - _REQUEST_LINE_RESERVE
    if not after_cursor or len(after_cursor) > issued:
        after_cursor = encode_cursor(arrivals)
    after_cursor = after_cursor if len(after_cursor) <= issued else None
    if page.get("after"):  # a read of what arrived after the window's last read: it never pages older
        if after_cursor is None:
            raise HistoryCursorError("history_delta_reset", detail="cursor_size")
        # The rows sent again for the tasks that settled (and a carrier projected anew for one) leave ``messages``
        # (what arrived) for ``repairs``.
        again = [row.get("history_id") in page["repair_ids"] or not row.get("history_id")
                 and row.get("task_id") in page["repaired"] for row in messages]
        repairs = [short_gist(row) for row, sent in zip(messages, again) if sent]
        if repairs and (decoded := DECODED_CURSOR.get()) is not None:
            decoded["repairs"] = REPAIR_SETTLED
        messages[:] = [row for row, sent in zip(messages, again) if not sent]
        return {"has_more": False, "next_cursor": None, "page_cursor": None, "after_cursor": after_cursor,
                **({"repairs": repairs} if repairs else {})}
    keys = (page.get("chrono") or {}).get("chat")  # a time-ordered room continues from row keys
    origin = {"origin": keys["origin"]} if keys and keys.get("origin") is not None else {}  # a pivot's own chain
    older_keys = {"chrono": {"before": _chrono_bound(page, "chat", before["chat"]), **origin}} if keys else {}
    page_keys = {"chrono": {"before": keys["top"], "lower": keys["lower"], **origin}} if keys else {}
    return {
        "has_more": has_more,
        "next_cursor": encode_cursor({**state, "kind": "older", "before": before,
                                      "quiet": page.get("quiet_below", False), **older_keys,
                                      **({"pending": pending} if pending else {})}) if has_more else None,
        **({"continues_page": True} if pending else {}),
        "page_cursor": encode_cursor({**state, "kind": "page", "before": page["page_ends"], "quiet": page["quiet"],
                                      "lower": {source: value[1] for source, value in page["selections"].items()},
                                      **({"pivots": page["pivots"]} if page.get("pivots") else {}),
                                      **({"answer_seq": page["answer_seq"]} if page.get("answer_seq") is not None else {}),
                                      "recent": page["recent"], **page_keys,
                                      **({"pending": pending} if pending else {})}),
        # The newest page names where the next read of new arrivals starts.
        **({"after_cursor": after_cursor} if after_cursor and page["recent"] and not page["replayed"] else {}),
        **({"anchor": anchor} if anchor is not None else {}),
    }


def _text_revision(data_dir) -> int:
    """The dialogue store's count of chat rows whose words were revised in place (``dialogue_store.revise_text``): a
    window whose held rows were named before it moved sees those words only on a newest page."""
    return int(ds.meta(data_dir, "chat_text_revision") or 0)


def _held_rows(page, messages, shown, reads):
    """The rows the window holds of each task it shows whose settling a later ``after`` read answers by sending them
    again (``repairs``), by coordinate per stream, carried from read to read: every stored row of the task the page
    drew (an owner's aside) and the answers and closures of its questions in the page's selection, which its question
    rows were projected with though the page drew none of them. None: this window shows what such a read could not
    bring up to date, so a task that settles takes the newest page again (``task_settled``) until the next one: a room
    other than Main or a Project (a place's rows also project its accounts and decisions), an owner's send shown
    pending (its dispatch can enter with no row to say so), a routing receipt whose row the journal does not name (an
    older one placed by its client id, ``InferredPlacement``: the dialogue's rows can move it without the journal), words revised in place since the window's
    newest page (``_text_revision``). A task is not held when the page projects it with another task's document or
    rows, or with what only a newest page decides: an overlaid successor or a child drive's replica, a child or a
    parent of one (the newest page anchors and places children), a folded review group or a review presented for
    another task, folded model waits, a row stamped with a historical receipt; nor when it shows no stored row of it (only its current
    work, or only rows fixed elsewhere, ``ROOM_FIXED_ROW_TYPES``, that show no facts of it); one not held in a window is
    never held again in it."""
    if not any(column == "appearance" for column, _key in page["lens"]["chat"].keys):  # Main and Projects only
        return None
    carried = page.get("held") if page.get("after") else {}
    if carried is None or any(row.get("ingress_pending") or isinstance(note := row.get("chat_annotation"), dict)
                              and ("source_row_address" not in note or isinstance(note, InferredPlacement))
                              for row in messages):
        return None
    overlays = {task: reads.overlaid({task}) - {task} for task in shown} if reads is not None else {}
    blocked = {*getattr(reads, "replica_results", ()), *(task for task, after in overlays.items() if after),
               *(task for after in overlays.values() for task in after)}
    if page.get("after"):
        blocked |= set(page.get("tasks", {})) - set(carried)  # shown earlier in this window, not held then
    held = {task: [list(seqs) for seqs in rows] for task, rows in carried.items()}
    for row in messages:
        task, owner, group = str(row.get("task_id") or ""), str(row.get("presentation_owner_task_id") or ""), row.get(
            "review_group")
        if (owner and owner != task) or isinstance(group, dict):
            blocked |= {task, owner, *(str(attempt.get("task_id") or "") for attempt in (group or {}).get("attempts", ()))}
        if row.get("parent_task_id") or row.get("subagent_task_id") or row.get("delegation_role") == "subagent":
            blocked |= {task, str(row.get("parent_task_id") or ""), str(row.get("subagent_task_id") or "")}
        if not task or row.get("role") == "user" or row.get("system_type") in ROOM_FIXED_ROW_TYPES:
            continue  # an owner's row (its receipts and delivery are the notes stamp's and the pending send's), a fixed row
        # A row stamped with the page's newest receipt (its result gone) is the page's choice; the task's own receipt
        # (replay evidence, the one row keeping ``summary_kind``) projects its stored row with the result, like any row.
        if (row.get("historical_terminal") and not row.get("summary_kind") or row.get("system_type") == "task_model_wait"
                or row.get("history_id") in page.get("stripped", ())):
            blocked.add(task)
        elif isinstance(position := row.get("history_position"), dict):  # else a carrier projected anew each read
            held.setdefault(task, [[], []])[_SOURCES.index(position["source"])].append(position["offset"])
    lineage = page.get("lineage")  # the task facts the page anchors parents by (``RoomResolver.lineage``)
    for task in (set(held) - set(carried) - blocked) if lineage else ():  # a child row may name no lineage (an earlier
        facts = lineage(task)  # attempt's, a review): its facts do; none (no record, not readable now) is unknown
        if not facts or facts.get("parent_task_id") or str(facts.get("delegation_role") or "").lower() == "subagent":
            blocked |= {task, str(facts.get("parent_task_id") or "")}  # anchored by the newest page: neither is held
    for source, (entries, _lower, _gaps) in page["selections"].items():
        for entry in entries:
            if entry.get("type") in QUESTION_EVIDENCE_KINDS and (rows := held.get(str(entry.get("task_id") or ""))):
                rows[_SOURCES.index(source)].append(entry["history_position"]["offset"])
    return {task: [sorted(set(seqs)) for seqs in rows] for task, rows in held.items()
            if task not in blocked and (task in shown or task in carried)}


def _chrono_bound(page, source, boundary):
    """The cut at a time-ordered page's lower boundary, named by the first row above it (``None``: the
    room's beginning when ``boundary`` is 0, else the frozen present): the oldest row its reader read, or
    the row just above the newest one a deferral (``deferred_before``) left for the older page, which
    reads below this cut. One cut has one name, so spans of any read of these rows meet exactly."""
    entries, own, _gaps = page["selections"][source]
    if not boundary:
        return None
    if boundary == own:
        return page["chrono"][source]["lower"]
    entries = list(entries or ())
    index = next((index for index, entry in enumerate(entries) if entry.get("_history_end") == boundary), None)
    if index is None:  # a boundary always names a row of its own page: never continue from a guess
        raise StoreError("A time-ordered history boundary names none of its page's rows")
    return entries[index + 1]["_chrono_key"] if index + 1 < len(entries) else page["chrono"][source]["top"]


def projected_history_ids(messages):
    """Folded attempts still account for the exact physical rows they contain."""
    ids = set()
    for message in messages:
        if message.get("history_id"):
            ids.add(message["history_id"])
        group = message.get("review_group")
        if isinstance(group, dict):
            ids.update(row["history_id"] for row in group.get("attempts", []) if row.get("history_id"))
    return ids


def deferred_before(source, entries, candidates, messages, before):
    """Do not advance a recent cursor beyond any quota-deferred physical row."""
    if entries is None:
        return before
    deferred = projected_history_ids(candidates) - projected_history_ids(messages)
    references = {(row.get("surface"), row.get("presentation_owner_task_id") or row.get("task_id"))
                  for row in messages if row.get("system_type") == "review_reference"}
    for row in candidates:
        if (row.get("system_type") == "review_reference"
                and (row.get("surface"), row.get("presentation_owner_task_id") or row.get("task_id")) in references):
            # Older invalidations of one already-present review owner are
            # intentionally folded by the existing projection, not quota loss.
            deferred.discard(row.get("history_id"))
    return max([before, *(entry["_history_end"] for entry in entries
                          if entry.get("history_id") in deferred
                          and entry["history_position"]["source"] == source)])


def _feed_message(row):
    """A standalone conversation row with a physical chat position.

    Progress, a folded review, a task summary and task-card content change a
    card, not the conversation; a skill review is appended beside it and never
    counts as unread."""
    position = row.get("history_position")
    kind = str(row.get("system_type") or "")  # the stored ``type``
    return (isinstance(position, dict) and position.get("source") == "chat"
            and not row.get("is_progress") and not isinstance(row.get("review_group"), dict)
            and kind not in ("task_summary", "skill_review") and not _card_content(row, kind))


def _skipped_row_after(root, after, upper):
    """Whether a line the import did not store lies at or after ``after`` in the chat stream."""
    return bool(skipped_between(root, "chat", after, upper))


def message_elsewhere(row, row_matches_thread) -> bool:
    """Main draws a Project's question only as a copy of that room's (it never counted here), and a started or
    handed-over Project as its work's portal (work_portal.js ``row``): no message of their own to read (unread) or
    find (``chat_search``). Both are Main's rows alone (room_membership pins the one; ``question_project_chat`` names
    nothing off Main). ``row`` is a stored chat row or its projection."""
    kind = str(row.get("system_type") or row.get("type") or "")
    return kind == "project_question_pointer" or bool(getattr(row_matches_thread, "question_project_chat", lambda _row: 0)(
        row)) or (kind in ("project_started", "project_handoff") and bool(row.get("task_id") and row.get("project_id")))


def _stored_message(row_matches_thread, stored_chat_id, child):
    """A stored chat row the history projection turns into a standalone message."""
    def message(entry):
        kind = str(entry.get("type") or "")
        return (str(entry.get("direction") or "").lower() in ("out", "system")
                and kind not in ("routing_options", *QUESTION_EVIDENCE_KINDS, "task_summary", "skill_review")
                and not is_a2a_chat_id(entry.get("chat_id", 1))
                and (str(entry.get("text") or "").strip() not in ("", "\u200b") or kind in _STANDALONE_KINDS)
                and row_matches_thread(stored_chat_id(entry.get("chat_id"), 1), entry)
                and not _card_content(entry, kind, child))  # last: it may read the row's task result
    return message


def _arrived_unread(data_dir, chat_id):
    """Whether a message can be this room's unread arrival: one read in full in another room (its
    revision here in the room's ``read_ahead_revisions``) or one that never counted here (its
    ``room_revisions`` stamp names other rooms only) is not where an unread room lands."""
    from ouroboros.gateway.ui_preferences import read_ahead_spans

    spans = read_ahead_spans(data_dir, chat_id)

    def arrived(row):
        stamp = row.get("room_revisions")
        revision = stamp.get(str(chat_id)) if isinstance(stamp, dict) else 0
        return not isinstance(stamp, dict) or (type(revision) is int and not any(lo <= revision <= hi for lo, hi in spans))
    return arrived


def latest_arrival(rows, page, data_dir, row_matches_thread, stored_chat_id, projected_gaps=frozenset(),
                   task_result=lambda _task_id: {"_history_result_absent": True}, warm=None, warm_speakers=None):
    """``window.latest_message`` of a recent Main or Project read (DESIGN "Unread").

    The window is ordered and tailed by event time, but a room's message counts
    as unread when it ARRIVES: an answer the terminal outbox delivers late keeps
    its original ``ts``, so it can sort above messages that arrived before it
    (``out_of_order``) or below the window's floor, where the first older page
    (``deferred_before``) shows it. Reading the room means reading the standalone
    message that arrived last, named from the persisted rows before the tail and
    annotation rewrite them. A child's words are card content by their stored
    lineage or, on rows written before rows carried it, by the lineage their
    ``task_result`` or this page's progress recovers — the projection's own authority, which shows such a
    row in the child's card; a photo, video, file, link card or question a child
    delivers is shown alone and is a message. ``None``: its arrival is unknown — its
    projection failed part-way (``projected_gaps`` holds ``PROJECTION_FAILED``: the row
    it lacks may be the newest) or a line the import could not store lies after
    the newest readable row — and on a replayed recent page, which cannot see what
    arrived after its frozen boundary.

    Card rows, a child's words and the owner's own messages can fill the recent
    selection's quota. One bounded older read of the room (``_ARRIVAL_SEARCH_ROWS``)
    then names the newest stored message before it — ``out_of_order``, since this
    read cannot place it relative to the bottom — or proves the chat holds none
    (absent); an unreadable row reached first leaves the arrival unknown. Its
    bound reached first leaves it unknown too, but searched: ``latest_before``
    says none lies at or after that offset, and the chain's cursors carry that
    fact (``quiet``: none at or after the cursor's ``before``). An older page of
    a quiet chain names its own newest message — then the newest below the
    chain's frozen ``upper`` — or, holding none, passes the fact on, and the one
    that reaches the start of the chat without a gap proves the chat holds none
    below that ``upper`` (``latest_absent``); any other older page names nothing.
    A legacy child's lineage may first appear on another page. This bounded
    read can then name its final before the client places it in a child card;
    that unavailable standalone node remains unacknowledged, not guessed read.
    A cut between two reads of one batch can separate that final from the
    progress row that scheduled it, so a quiet older page asks the progress
    stream's ``subagent_task_id`` index for each task it does not know: one
    indexed row below the chain's frozen end, checked for room and lineage.
    A newest, ``after`` or repair read keeps to its own rows.
    """
    quiet = page["quiet"]
    if page["replayed"] and page["recent"]:
        return {"latest_message": None}
    if not (page["recent"] or quiet or page["after"]):
        return {}
    entries, start, gaps = page["selections"]["chat"]
    end = page["page_ends"].get("chat", 0)
    # The client learns these facts before placing any row. A scheduling row's
    # task_id may name the parent; the shared projection names the actual child.
    known_children = {meta["subagent_task_id"] for row in rows if (meta := subagent_message_meta(row))}
    scheduled: Dict[str, bool] = {}
    frozen = page["upper"].get("progress") if quiet and not page["recent"] and not page["after"] else None

    member = room_member_predicate(row_matches_thread, stored_chat_id)

    def child(row):
        task_id = str(row.get("task_id") or "")
        if not task_id:
            return False
        if task_id in known_children:
            return True
        result = task_result(task_id)
        if subagent_message_meta(result, task_id=task_id):
            return True
        if frozen is not None and task_id not in scheduled:  # another portion may name this task as its child
            observed = ds.probe_rows(data_dir, "progress", [("subagent_task_id", task_id)],
                                     before=frozen, limit=1)
            scheduled[task_id] = any(member(item.row, True) and subagent_message_meta(item.row) for item in observed)
        if scheduled.get(task_id):
            return True
        # A confirmed miss carries _history_result_absent. An unread speaker cannot establish
        # either an arrival or a quiet span, even when the extra older search alone reached it.
        if not result:
            page["speaker_unavailable"] = True
        return False

    offset = lambda row: row["history_position"]["offset"]  # noqa: E731
    words = lambda row: _card_content(row, str(row.get("system_type") or ""), child)  # noqa: E731
    arrived = _arrived_unread(data_dir, page["chat_id"])
    repaired = page.get("repair_ids", ())  # rows sent again for a task that settled arrived before: never the newest
    feed = [row for row in rows if _feed_message(row) and not message_elsewhere(row, row_matches_thread)
            and row.get("history_id") not in repaired]
    spoken = sorted((row for row in feed if row.get("role") != "user" and arrived(row) and (
        str(row.get("text") or "").strip() not in ("", "\u200b") or row.get("msg_type"))), key=offset)
    latest = next((row for row in reversed(spoken) if not words(row)), None)
    # The newest time a message this read shows was sent: a later arrival sent before it sorts above
    # it, which the window's next ``after`` read can only tell from its cursor.
    newest = next((str(row.get("ts") or "") for row in sorted(feed, key=lambda row: str(row.get("ts") or ""),
                                                              reverse=True) if not words(row)), "")
    shown = page.get("newest", "")
    page["newest"] = max(shown, newest) if page["after"] else newest
    if page.get("speaker_unavailable") or PROJECTION_FAILED in projected_gaps or (
            gaps and _skipped_row_after(data_dir, offset(latest) if latest else start, end)):
        return {"latest_message": None}
    if page["after"]:  # what arrived since the window's last read: its newest message, if one did
        return {"latest_message": {"history_id": latest["history_id"], "out_of_order": str(latest.get("ts") or "") < shown
                                   or any(offset(row) < offset(latest) and str(row.get("ts") or "") > str(latest.get("ts") or "")
                                          and not words(row) for row in feed)}} if latest else {}
    if latest is None:
        page["quiet_from"] = start
    if not page["recent"]:
        page["quiet_below"] = latest is None
        if latest:
            return {"latest_message": {"history_id": latest["history_id"], "out_of_order": True}}
        return {"latest_absent": True} if start == 0 and not gaps else {}
    if latest is None and start > 0:
        stored = _stored_message(row_matches_thread, stored_chat_id, child)
        message = lambda entry: (stored(entry) and arrived(entry)  # noqa: E731
                                 and not message_elsewhere(entry, row_matches_thread))
        reader = HistorySource(data_dir, "chat", page["lens"]["chat"], end)
        reader.warm, reader.warm_speakers = warm, warm_speakers
        entries, before, gaps = reader.older(
            start, 1, message, min(_ARRIVAL_SEARCH_ROWS, _READ_CEILING_ROWS))
        found = next(filter(message, entries), None)  # ``older`` stops at the newest one
        if page.get("speaker_unavailable") or gaps and _skipped_row_after(data_dir, offset(found) if found else before, start):
            return {"latest_message": None}
        if found:
            page.pop("quiet_from")
            return {"latest_message": {"history_id": found["history_id"], "out_of_order": True}}
        page["quiet_from"] = before
        if before > 0:
            page["quiet_below"] = True
            return {"latest_message": None, "latest_before": before}
        return {}
    if latest is None:
        return {}
    ts = str(latest.get("ts") or "")
    return {"latest_message": {"history_id": latest["history_id"], "out_of_order": any(
        offset(row) < offset(latest) and str(row.get("ts") or "") > ts and not words(row) for row in feed)}}


def replay_evidence_rows(messages, evidence):
    """Emit the page's annotated receipts once, respecting the phase of an early answer on a visible row."""
    from ouroboros.project_completion_facts import recorded_ending_details

    visible = {row.get("history_id") for row in messages if row.get("history_id")}
    settled = {(row.get("task_id"), row["quiz"].get("quiz_id"), row["quiz"].get("state")) for row in messages
               if row.get("msg_type") == "quiz" and row["quiz"].get("state") in {"answered", "closed"}}
    terminals = {row["task_id"]: row for row in messages if row.get("task_id") and row.get("historical_terminal")}
    rows = [row for row in evidence if row.get("history_id") not in visible
            and not (row.get("system_type") in {"quiz_answer", "quiz_closed"}
                     and (row.get("task_id"), row["quiz"].get("quiz_id"), row["quiz"].get("state")) in settled)
            and not (row.get("historical_terminal") and (other := terminals.get(row.get("task_id")))
                     and all(other.get(key) == value for key, value in recorded_ending_details(row).items())
                     and all(other.get(key) == row.get(key) for key in ("historical_terminal", "task_outcome", "current_outcome")))]
    # A frozen receipt keeps its own ending even when the stored work reopened. It follows a visible early
    # answer's phase, whichever other row of the task (another attempt's summary) sorts beside it.
    answered = {row["task_id"] for row in messages if row.get("task_id") and row.get("task_phase") == "finalizing"}
    for row in rows:
        if row.get("historical_terminal") and row["task_id"] in answered:
            row.update(task_phase="finalizing", outcome_final=False)
    return rows
