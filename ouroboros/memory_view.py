"""The resident memory view of the acting mind: one render for every role.

The view replaces the old dialogue history and chat tail in a request. Block B carries my
story (``## My story``); block C the live part (this room's ``## Late review feedback (host)``,
``## Marks I keep in view``, ``## This room (<label> [chat_id=<id>]) — head <n>`` and ``## Other conversations``,
``memory_view_conversations``). Which parts a role sees is one ``ViewSpec``: ``ROLE_DEFAULTS`` by role (Main,
a root and a Project task are the integrator; consciousness; Presence; a delegated child; a nanny), or an
explicit spec a task carries under ``memory_view``; every focus that integrates holds the same parts, only its
room differs, and a delegated child or nanny carries its assignment instead of my other conversations. The
current room is the task's own room (``dialogue_evidence.own_room_chat``); outside a Project and Main it is Main
(a wake's too: it reads Main as the Main turn does), except a Presence turn, which sees its own conversation.

``capture_memory_view`` reads facts and texts into one ``MemoryViewSnapshot`` for later windows or modes.
It activates the chronicle once for legacy import. Until import completes, the view gives the reason without
walking the chain or failing the task. ``memory_inventory`` decides what is open and folded; ``memory_floor``
chooses the window's ``FloorLevel``.

The chronicle, room labels, helper route and selected form determine the story. While the one start allowance
keeps that form (the conversation shares it), Main, any room's root, consciousness, Presence and delegated
children see the same bytes: no capture time, task id, JSON, relative time or ordinal. Unfolded records stay
whole, including old retellings, until the physical floor or my own selection changes their form. A selected
account (``memory_view_account``) replaces its records, showing their count, period and exact composition.
The source reader keeps their detail. Two spaces of indentation distinguish a record’s headings from sections.

Nothing here publishes a record or calls a model.
"""
from __future__ import annotations

from ouroboros.text_sentences import first_sentence

import dataclasses
import json
import logging
import pathlib
from collections import Counter, OrderedDict
from contextlib import ExitStack
from types import MappingProxyType, SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros import chat_chain, memory_inventory, memory_sealing, memory_view_events, memory_view_telling as tellings
from ouroboros.chronicle_heads import HeadsUnproven, defer_membership
from ouroboros.chronicle_import import LEGACY_ROOM_ID, LEGACY_ROOM_LABEL, legacy_frontier, row_lineage
from ouroboros.chronicle_store import (CHILD_DRAFT_RIGHT, DELEGATED_FOCUS_ROLES, ChronicleStore, ChronicleViewReader,
                                       capture, draft_signer)
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.dialogue_provenance import (RoomLabelResolver, is_presence_task, memory_row_header, render_memory_row,
                                           render_row_text, stamp_summary, row_class, warm_lineage)
from ouroboros.memory_view_account import (account_entries, account_lines, accounts_line, change_lines, fix_map, kept_quotes,
                                         page_quote_lines, quote_holder as quote_holder, quote_line as quote_line, story_quote_rows as story_quote_rows,
                                         told_here, told_here_line, told_lines, told_map)
from ouroboros.memory_view_legacy import INDENT, TRANSFER_LABEL, indented as _indented, retelling_status_runs, retold_runs
from ouroboros.memory_view_marks import (_capture_marks, _late_reviews_text, _marks_text, _portable_ref, journal_alone,
                                         marks_alone, name_alone, source_reader, unread)
from ouroboros.memory_view_parts import RoomLines, join_room_parts, mapping as _mapping, placed_pages, rendered as _rendered
from ouroboros.memory_view_parts import beside_text, standing_story, story_block_chars, story_record_form, story_record_lines
from ouroboros.memory_view_rows import bound_numbers, printed, room_name, row_facts, row_name, row_time, rows_legend, rows_upto, run_ids
from ouroboros.memory_view_work import (entry_reader_rank, present_view, sized, stored_row_extents as stored_row_extents,
                                       stored_row_fields, task_lines)
from ouroboros.context_timing import counted, timed_section
from ouroboros.store import StoreError
from ouroboros.recorded_text import display_text, recorded_json, sha256_recorded
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

MAIN_ROOM = str(WEB_UI_CHAT_ID)
_READ_RESERVATIONS = object()
ROLES = ("integrator", "consciousness", "presence", "child", "nanny")
MARKS = ("all", "room_and_global", "none")
LEGACY_FILE = "memory/dialogue_blocks.json"
# A task's typed host facts its lane-2 line names by type and address, never by text or JSON:
# the late review the owner did not see (old task-acceptance rows only; nothing writes them
# now), a failed or uncertain send, a cancel receipt (it may carry an unreviewed model draft),
# a custody notice and a terminal incident (the old passive view showed each of them).
TYPED_HOST_FACTS: Mapping[str, str] = MappingProxyType({
    "acceptance_late_settlement": "late review evidence", "presence_delivery": "delivery",
    "cancel_receipt": "cancel receipt", "custody_notice": "custody notice", "terminal_incident": "terminal incident"})
TERMINAL_SUMMARY_KINDS = frozenset({"terminal_root_projection", "terminal_result_projection"})
# The host's facts row; a ``task_summary`` without a kind is the old writer's model prose, never a status.
_HOST_FACTS, _KINDLESS = frozenset({"host_task_facts"}), frozenset({"", None})
# The delegated child's role text, carried verbatim, then its draft right: it publishes only drafts in its own name.
CHILD_ROLE_TEXT = "Read memory or sources whenever they could change what you do, and name what you read in your answer. " + CHILD_DRAFT_RIGHT


# One display of a stored moment for every reader (``memory_inventory.minute``); the old names stay for callers.
_minute, _period = memory_inventory.minute, memory_inventory.period_text


def room_labeler(root: pathlib.Path) -> Callable[..., str]:
    """``label(room, sample=None)``: one registry snapshot per capture (``RoomLabelResolver``); ``label.warm(rooms)``
    reads at once what names the rooms a reader is about to label."""
    resolver = RoomLabelResolver(root)

    def label(room: Any, sample: Optional[Mapping[str, Any]] = None) -> str:
        if str(room) == LEGACY_ROOM_ID:
            return LEGACY_ROOM_LABEL
        facts = {key: value for key, value in _mapping(sample).items() if key in ("transport", "presence_provenance")}
        return resolver.label({"chat_id": str(room), **facts})

    label.warm = resolver.warm  # type: ignore[attr-defined]
    return label


# --- what a role sees ------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class ViewSpec:
    """What one request's memory view holds; a helper's composition is set by its role defaults."""
    role: str
    story: bool = True  # block B: the top level of my story
    room_id: Optional[str] = None  # the current room; None: no ``## This room``
    room_page: bool = True  # the room's retold records not yet folded, pages under my parts, my open notes
    room_lanes: bool = True  # the open conversation (lane 1) and one line per task (lane 2)
    origin_words: bool = True  # the owner's words that started a Project, when its rows are not open (a helper's set carries them)
    other_conversations: bool = True  # ``## Other conversations``: every other conversation of mine
    marks: str = "all"  # all | room_and_global | none
    knowledge: bool = True  # overview, knowledge index, project journal (rendered by the context)
    work_room_levels: int = 1
    owner_words: bool = False  # the owner's words that caused a helper's work (owner_words.py)

    @property
    def draws_room(self) -> bool:  # a view drawing nothing of its room (a declared request's) prints no ``## This room``
        return self.room_page or self.room_lanes or self.origin_words


ROLE_DEFAULTS: Mapping[str, ViewSpec] = MappingProxyType({
    # Every focus that integrates holds the whole (BIBLE P1 "The subject of continuity"): one row, its room aside.
    **{role: ViewSpec(role) for role in ("integrator", "consciousness", "presence")},
    "child": ViewSpec("child", room_lanes=False, origin_words=False, other_conversations=False, marks="room_and_global",
                      knowledge=False, owner_words=True),
    "nanny": ViewSpec("nanny", story=False, room_lanes=False, origin_words=False, other_conversations=False,
                      marks="room_and_global", knowledge=False, owner_words=True),
})
_FIELDS = {field.name: field.type for field in dataclasses.fields(ViewSpec)}


def view_role(task: Mapping[str, Any]) -> str:
    """The view role, first match wins, in ``knowledge.focus_signature``'s order: a nanny is the one
    dispatch fact (``_nanny_route_dispatched_for``), then a delegated child, an explicit focus cause,
    a wake's ledger category, and legacy Presence; everything else integrates. The facts are read at
    the task's top level or under ``metadata``; a child's role also under ``task_contract.lineage``,
    as the declared validator reads it (``context_input_selection._validate_declared_input_task``).
    """
    from ouroboros.consciousness_authority import CONSCIOUSNESS_CATEGORY, WAKE_CAUSE_FOCUS, wake_cause
    from ouroboros.subagent_dispatch_notes import _nanny_route_dispatched_for  # D03->D07 is lazy-only

    meta = dict(_mapping(task.get("metadata")))
    if _nanny_route_dispatched_for(dict(task), None) or _nanny_route_dispatched_for(meta, None):
        return "nanny"
    lineage = _mapping(_mapping(task.get("task_contract") or meta.get("task_contract")).get("lineage"))
    if str(task.get("delegation_role") or meta.get("delegation_role") or lineage.get("delegation_role") or "").strip().lower() == "subagent":
        return "child"
    if wake_cause({**task, **meta}) == WAKE_CAUSE_FOCUS:
        return "presence"
    if (task.get("usage_category") or meta.get("usage_category")) == CONSCIOUSNESS_CATEGORY:
        return "consciousness"
    if is_presence_task(task):
        return "presence"
    return "integrator"


def start_room(task: Mapping[str, Any], role: str) -> int:
    """The role's start work room from the task's own facts, read at its top level or under ``metadata``."""
    from ouroboros.context_budget import start_room_levels

    meta = _mapping(task.get("metadata"))
    return start_room_levels(role, direct_chat=bool(task.get("_is_direct_chat") or meta.get("_is_direct_chat")))


def _explicit_problem(explicit: Any) -> str:
    if not isinstance(explicit, Mapping):
        return "memory_view is an object of ViewSpec fields"
    unknown = sorted(set(explicit) - set(_FIELDS))
    if unknown:
        return "unknown ViewSpec field(s): " + ", ".join(map(str, unknown))
    for name, value in explicit.items():
        if name == "role" and value not in ROLES:
            return f"role is one of {', '.join(ROLES)}"
        if name == "marks" and value not in MARKS:
            return f"marks is one of {', '.join(MARKS)}"
        if name == "room_id" and not (value is None or isinstance(value, (str, int)) and not isinstance(value, bool)):
            return "room_id is a room id or null"
        if _FIELDS[name] == "bool" and not isinstance(value, bool):
            return f"{name} is true or false"
    return ""


def _task_ctx(task: Mapping[str, Any]) -> SimpleNamespace:
    """The namespace ``own_room_chat`` reads, built from a queue task record."""
    meta = dict(_mapping(task.get("metadata")))
    for key in ("parent_task_id", "root_task_id", "delegation_role"):
        if task.get(key) not in (None, ""):
            meta.setdefault(key, task[key])
    return SimpleNamespace(task_id=str(task.get("id") or task.get("task_id") or ""), task_metadata=meta,
                           current_chat_id=task.get("chat_id"))


def view_room_id(task: Mapping[str, Any], ctx: Any, drive_root: Any, *, project_chat_ids: Any = _READ_RESERVATIONS,
                 presence: bool = False) -> str:
    """A helper reads its carried room. Otherwise the task's own Project (``own_room_chat``) takes
    precedence over a focus carried by value. Outside Projects, Presence keeps its conversation
    or its own chat. Other tasks read Main, even with a hidden, external or missing address.

    Explicit reservations, even None or empty, are the caller's answer.
    """
    if project_chat_ids is _READ_RESERVATIONS:
        project_chat_ids = memory_view_events.view_project_chat_ids(drive_root)

    from ouroboros.dialogue_evidence import own_room_chat  # D03->D06 is lazy-only

    if (carried := memory_view_events.carried_room(task)) is not None:
        return carried
    try:
        own = own_room_chat(ctx if ctx is not None else _task_ctx(task), drive_root)
    except (TypeError, ValueError, OSError):
        own = None
    if own is not None and int(own) in (project_chat_ids or ()):
        return str(own)
    focus = _mapping(_mapping(task.get("metadata")).get("focus") or task.get("focus"))
    if presence and focus.get("room_chat_id") is not None:
        return str(focus["room_chat_id"])
    if own is not None and (presence or str(own) == MAIN_ROOM):
        return str(own)
    return MAIN_ROOM


def view_spec_for_task(task: Mapping[str, Any], drive_root: Any, *, ctx: Any = None) -> ViewSpec:
    """The role's default spec, or the task's explicit ``memory_view`` after its fields check.

    An explicit spec with an unknown field or value is not used: the role default is, and the
    refusal is one event in ``logs/events.jsonl``. Every role gets its current room (``view_room_id``);
    a wake, which has no chat of its own, gets Main, and reads it as the Main turn does.
    """
    role = view_role(task)
    spec = dataclasses.replace(ROLE_DEFAULTS[role], work_room_levels=start_room(task, role))
    explicit = task.get("memory_view")
    if explicit is not None:
        problem = _explicit_problem(explicit)
        if problem:
            log.warning("memory_view of task %s refused, role default used: %s", task.get("id"), problem)
            append_jsonl(pathlib.Path(drive_root) / "logs" / "events.jsonl", {"ts": utc_now_iso(), "role": role, "reason": problem,
                         "type": "context_memory_view_spec_refused", "task_id": str(task.get("id") or "")})
        else:
            spec = dataclasses.replace(spec, **dict(explicit))
    if spec.room_id is not None:
        return dataclasses.replace(spec, room_id=str(spec.room_id))
    return dataclasses.replace(spec, room_id=view_room_id(task, ctx, drive_root, presence=spec.role == "presence"))


# --- the captured facts ----------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class MemoryViewSnapshot:
    """Everything a render needs, read once per request; ``snapshot_json`` is its canonical form, and the instance a
    plan holds is the one that form gives back (``memory_view_job.canonical_view``), so no reader changes it."""
    spec: ViewSpec
    store_status: Dict[str, Any]  # {"state": "active" | an import kind | "journal_unreadable" | "dialogue_unreadable" (what my
    #   journal still gave: "held"), "reason"?, "tail_facts": "filling"?, "room_gap"?, "project_registry"?, "running_works"?: error types}
    frontier: Dict[str, Any]  # {"status", "pos"} of the legacy frontier
    story: Tuple[Dict[str, Any], ...] = ()  # legacy records, pages, parts and selected accounts; told_by keeps source addresses, in story order
    room: Optional[Dict[str, Any]] = None  # the current room's facts and texts
    conversations: Tuple[Dict[str, Any], ...] = ()  # one group per other conversation (``memory_view_conversations``)
    marks: Tuple[Dict[str, Any], ...] = ()
    legacy_blocks: Dict[str, Any] = dataclasses.field(default_factory=dict)  # the story status facts
    fallback_refusals: Tuple[Dict[str, Any], ...] = ()
    owner_words: str = ""  # the rendered block of the owner's words that caused a helper's work
    owner_words_sources: Dict[str, Any] = dataclasses.field(default_factory=dict)  # captured beside that block, never rendered
    waiting: Dict[str, Any] = dataclasses.field(default_factory=dict)
    # A default child's start at its parent's level of my story (``memory_floor.story_floor_of``, owner, 6 Dec 2026),
    # read by every start walk (``memory_floor.inherited_pairs``); empty in every other view.
    story_floor: Dict[str, Any] = dataclasses.field(default_factory=dict)
    # The newest chronicle record this capture read (its marks among them); later mark changes reach a running
    # focus's tail (``mark_anchors.append_mark_changes``). None: the view read no chronicle. It rides beside the view
    # (``context_fit.ContextCore.memory_view_sequence``), never in ``snapshot_json``: a record no section shows moves
    # no hash.
    chronicle_sequence: Optional[int] = dataclasses.field(default=None, compare=False)

    @property
    def active(self) -> bool:  # everything was read: only then is what stands nowhere here known to be gone
        return self.store_status.get("state") == "active"

    def holds(self, part: str) -> bool:
        return self.active or part in self.store_status.get("held", ())

    def __getstate__(self) -> Dict[str, Any]:
        """Its declared fields only: a pickled or copied snapshot starts without the prices a walk stored on this object
        (some keyed by its rows' identities), as ``dataclasses.replace`` and ``snapshot_json`` already do."""
        return {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}

    def piece(self, key: Any, make: Callable[[], str], count: Optional[Callable[[], int]] = None) -> int:
        """The characters one local form of this view adds to a request's JSON, made once for this snapshot by building
        its text (``view_pieces``), or by ``count`` where that form has its own exact price (this room's block,
        ``room_block_chars``); a whole text's price is their sum (``room_chars``). Only the count stays, as the
        floor prices far more forms than it delivers: delivery builds its texts again (``render_story`` and
        ``render_room``). A non-field attribute like the floor's element table: ``snapshot_json``, equality and
        ``dataclasses.replace`` never see it, and it lives as long as the snapshot object."""
        pieces = self.__dict__.setdefault("_pieces", {})
        if key not in pieces and count is not None:
            pieces[key] = count()
        elif key not in pieces:
            counted("view_pieces", key=(id(self), key))
            pieces[key] = json_chars(make())
        return pieces[key]


_TUPLES = ("story", "conversations", "marks", "fallback_refusals")


def json_chars(text: str) -> int:
    """What a text adds to a request's JSON: its escaped characters, quotes excluded."""
    return len(json.encoder.encode_basestring(text)) - 2


def canonical_fields(value: Any) -> Dict[str, Any]:
    """A captured dataclass as plain data, excluding render caches and the capture's journal boundary."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # Empty governing coordinates or an empty story floor add no fact: such a view keeps its earlier canonical
        # bytes and hash.
        return {field.name: getattr(value, field.name) for field in dataclasses.fields(value)
                if not (isinstance(value, MemoryViewSnapshot) and (field.name == "chronicle_sequence" or
                        field.name in ("owner_words_sources", "story_floor") and not getattr(value, field.name)))}
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def canonical_json(value: Any) -> str:
    return recorded_json(value, default=canonical_fields, sort_keys=True, separators=(",", ":"))


def snapshot_json(snapshot: MemoryViewSnapshot) -> str:
    """Canonical JSON of the captured plain data. A plan holds the view itself, made from these bytes piece by
    piece (``memory_view_job.canonical_view``); this whole text is for tools and tests."""
    return canonical_json(snapshot)


def snapshot_from_json(text: str) -> MemoryViewSnapshot:
    """The view a canonical JSON text holds: ``snapshot_json``'s inverse for tools and tests."""
    from ouroboros.memory_view_job import view_from_plain  # the one maker of a view from plain data

    return view_from_plain(json.loads(text))


def _owner_words_block(task: Mapping[str, Any], drive_root: Any = None, marks: Any = None, sources: Any = None,
                       rendered: Any = None) -> str:
    """A helper's birth set (``owner_relay.task_words_text``): its field, then its room's rows read once here; the
    eligible files are staged on the helper's drive and the rows name their file paths or copy outcomes. ``marks``:
    the acting marks the view's capture holds, so the marked rows are cut from them and the chronicle is not
    entered again; None (a declared start outside a capture) lets the set read them itself. ``rendered`` receives
    the rows the block printed."""
    from ouroboros.owner_relay import task_words_text  # D03->D01 is lazy-only

    return task_words_text(drive_root, task, indent=INDENT, stage=True, marks=marks, source_metadata=sources,
                           rendered=rendered)


def _activation(store: ChronicleStore, *, activate: bool = True) -> Dict[str, Any]:
    """``{"state": "active"}`` after the one legacy import, else the import's kind and reason."""
    try:
        receipt = store.ensure_activated() if activate else store.activation()
    except MemoryError:  # never the journal's refusal: no view is drawn without my story for want of memory
        raise
    except Exception as exc:  # the store's own refusal to open its journal; the view must still render
        log.warning("memory view: the chronicle cannot be activated", exc_info=True)
        return {"state": "journal_unreadable", "reason": f"{type(exc).__name__}: {exc}"}
    if isinstance(receipt, dict) and receipt.get("kind") == "activation":
        return {"state": "active"}
    receipt = receipt if isinstance(receipt, dict) else {}
    return {"state": str(receipt.get("kind") or "import_failed"),
            "reason": str(receipt.get("reason") or receipt.get("kind") or "no activation receipt")}


# --- the story: legacy pointers, pages and parts ---------------------------------------------------

def _legacy_period(period: memory_inventory.Period, range_text: Any = None) -> str:
    """A retold or transferred record's period (``memory_inventory.record_period``): its room's own rows, else its
    block's or the one its source states, labelled; else the old writer's block label, or what is known."""
    if period.span:
        return _period(period.span, period.note())
    if period.source == "stated":
        return "period not stated by its source"
    return f"{range_text} (block period)" if range_text else "period known from the retelling text only"


def _legacy_span(rows: Any) -> List[str]:
    """``[start, end]`` minutes of the room's own rows with both bounds, else ``[]`` (the floor merges them)."""
    span = _mapping(rows)
    return [_minute(span["start"]), _minute(span["end"])] if span.get("start") and span.get("end") else []


def _gap_detail(store: ChronicleStore, pointer: Mapping[str, Any]) -> str:
    meta = _mapping((store.get(pointer["node_id"]) or {}).get("metadata"))
    if meta.get("transfer"):  # a transfer's gap is its source's, told as data, never the old writer's
        return memory_inventory.quoted(meta["source_gap"]) if meta.get("source_gap") else "its source marked this as a gap"
    return str(meta.get("source_gap") or "the old writer marked this period as a gap")


def _fixes(store: ChronicleStore, record: Mapping[str, Any], fixes: Mapping[str, List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    """The mind's corrections and rejections aimed at a part's members, nested parts' too, one per record, with the
    change record's immutable id (its reader; ``_fix_lines`` prints kind, target and words)."""
    members = store.folded_members(record["id"]) if record.get("kind") == "part" else []
    return [{"kind": fix["kind"], "id": str(fix["id"]), "target": str(member),
             "text": str(fix.get("text") or fix.get("reason") or "")} for member in members for fix in fixes.get(str(member), ())]


def _record_words(record: Mapping[str, Any]) -> Dict[str, Any]:
    """A page's, part's or note's ``text`` as it acts: its own words, then each signed correction under them
    (``chronicle_store._interpret``). A corrected record also keeps ``own_chars``, the length of its own words in it,
    so a shorter form of those words keeps the corrections beside them (``_own_words``)."""
    text = str(record.get("current_text") or "")
    return {"text": text, "revision": record["revision"],
            **({"own_chars": len(str(record.get("text") or ""))} if record.get("corrections") else {})}


def _story_pages(store: ChronicleStore, label: Callable[..., str], units: Mapping[str, memory_inventory.LegacyUnit],
                 room_id: Optional[str] = None, terminal: Optional[Callable[..., Any]] = None, *,
                 seed_sealing: bool = False) -> List[Dict[str, Any]]:
    """Every acting page, part and telling not folded into a part (``room_id``'s alone, when named), and every
    account my selection shows, all rooms; the records a shown account tells in its place are marked ``told_by``.

    The settled retellings come first — parts and accounts, by the first row of their own room then sequence —
    and then the pages no part or account holds yet and my tellings (``memory_view_telling``), in publication
    order (sequence), so a new seal joins the end and a fold rewrites from the first changed retelling.
    ``terminal`` groups the writers' later terminal rows (``capture_story`` records what it read)."""
    from ouroboros.memory_sealing import capture_terminal_rows, sealing_records, terminal_links

    fixes = fix_map(store, acceptances := {})
    records = store.room_records(room_id, kinds=("page", "part", "telling"))
    if seed_sealing and room_id is None:
        sealing_records(store, records)
    records = [record for record in records if not record.get("folded_into")]
    getattr(label, "warm", lambda _rooms: None)({str(record["room_id"]) for record in records
                                                if not _mapping(record.get("metadata")).get("room_label")})
    terminal_cache = terminal(records) if terminal else capture_terminal_rows(store.data_root, records)
    keyed = [((entry.pop("first"), entry["sequence"]), entry) for entry in account_entries(
        store, label, units, fixes, lambda period: _period(period.span, period.note()), acceptances)]
    for record in records:
        room = str(record["room_id"])
        period = memory_inventory.record_period(store, record, units)
        keyed.append(((period.first, record["sequence"]), {
            "kind": record["kind"], "id": record["id"], "room_id": room,
            "label": str(_mapping(record.get("metadata")).get("room_label") or label(room)),
            **({"lead_rule": record["metadata"]["lead_rule"]} if "lead_rule" in _mapping(record.get("metadata")) else {}),
            "source_period": period.span, "period_basis": period.source, "period_bases": list(period.bases or (period.source,)),
            "period": _period(period.span, period.note()), **_record_words(record), "floor_order": [period.last, record["sequence"]],
            "status": str(record.get("status") or ""), "signer": draft_signer(record.get("author")),
            "stamp": stamp_summary(record.get("host_stamp")), "fixes": _fixes(store, record, fixes),
            "terminal_links": terminal_links(store.data_root, record, terminal_cache), "quotes": [*(record.get("quotes") or ()), *kept_quotes(store, record)],
            **tellings.facts(record, label, fixes, acceptances)}))
    told = {**told_map([entry for _key, entry in keyed if entry["kind"] == "account"]), **tellings.held(records)}
    ordered = sorted(keyed, key=lambda pair: (1, pair[0][1]) if pair[1]["kind"] in ("page", "telling") else (0, *pair[0]))
    # The floor spends the longest untouched first (``floor_order``: a record's newest row, then its sequence), so a matter
    # I carry on outlasts one closed before it (owner, 22.12.2026), independently of publication order in B.
    return [{**entry, **({"told_by": told[entry["id"]]} if entry["id"] in told else {})} for _key, entry in ordered]


class _StorySources:
    """What one story capture read beside the chronicle and its legacy units: the room labels it named, its page
    writers' later terminal rows and, while the old memory is not all folded, the helper route."""

    def __init__(self, root: pathlib.Path, label: Callable[..., str]) -> None:
        # ``route``: None until asked, then its answer in a 1-tuple (an answer may itself be None)
        self.root, self.labels, self.starts, self.rows, self.route = root, {}, {}, {}, None

        def named(room: Any, labels=self.labels) -> str:
            labels[room] = text = label(room)
            return text
        named.warm = getattr(label, "warm", lambda _rooms: None)  # type: ignore[attr-defined]
        self.label = named

    def terminal(self, records: List[Dict[str, Any]]) -> Dict[Any, Any]:
        from ouroboros.memory_sealing import terminal_starts, writer_terminal_rows

        self.starts = terminal_starts(records)
        self.rows = writer_terminal_rows(self.root, self.starts)
        return self.rows

    def helper_route(self) -> str:
        self.route = (_light_route_label(),)
        return self.route[0]

    def unchanged(self, label: Callable[..., str]) -> bool:
        """Whether each source, asked again (of the caller's labeler), answers as it did."""
        from ouroboros.memory_sealing import writer_terminal_rows

        getattr(label, "warm", lambda _rooms: None)(self.labels)
        return (all(label(room) == text for room, text in self.labels.items())
                and writer_terminal_rows(self.root, self.starts) == self.rows
                and (self.route is None or self.route == (_light_route_label(),)))


def _light_route_label() -> str:
    """The folding helper's route, as its lane labels it; "" while my consciousness is on and that helper folds nothing."""
    from ouroboros import memory_fallback, model_slots, route_choice

    return model_slots.local_lane_label(*route_choice.following_route("light")) if memory_fallback.fallback_active() else ""


# The last story of each chronicle index with what it read: (journal size, legacy units, sources, story); a few
# chronicles at most, a memory bound (a process reads one data root; a test process many).
_STORIES: "OrderedDict[str, Tuple[int, List[memory_inventory.LegacyUnit], _StorySources, Tuple[Any, ...]]]" = OrderedDict()
_STORIES_KEPT = 4


@timed_section("memory_view.story")
def capture_story(store: ChronicleStore, root: pathlib.Path, label: Callable[..., str], *,
                  seed_sealing: bool = False, defer=None) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """``(story entries, story status, helper refusals)``; ``memory_inventory`` decides which records are folded.
    An unfolded retelling stays whole until its room yields to one line (F3) or a selected account tells it (``told_by``).

    Reuse the shared entries without mutating them while journal size, legacy units, labels, writers' later terminal
    rows and helper route agree; otherwise capture the whole story. ``seed_sealing`` lends a fresh read to room readers,
    never a hit. ``defer`` holds cache insertion until the enclosing read succeeds.
    """
    with capture(root, tail="terminal", view_plan=memory_inventory.tail_read_plan()):
        size, units = store.stored_state(), memory_inventory.legacy_units(store, root)
        key = str(store.index_path)
        held = previous = _STORIES.get(key) if size is not None else None
        if held is None or held[:2] != (size, units) or not held[2].unchanged(label):
            sources = _StorySources(root, label)
            held = (size, units, sources, _capture_story(store, sources, units, seed_sealing=seed_sealing))
            if size is not None:
                def remember():
                    if _STORIES.get(key) is previous:
                        _STORIES[key] = held
                        _STORIES.move_to_end(key)
                        if len(_STORIES) > _STORIES_KEPT:
                            _STORIES.popitem(last=False)
                remember() if defer is None else defer(remember)
    story, status, refusals = held[3]
    return memory_sealing.with_answered(root, story), dict(status), list(refusals)  # read anew: a busy store leaves no gap in the shared entries


def _capture_story(store: ChronicleStore, sources: _StorySources, units: List[memory_inventory.LegacyUnit], *,
                   seed_sealing: bool) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    label = sources.label
    pointers = {pointer["node_id"]: pointer for pointer in memory_inventory.legacy_pointers(store)}
    open_units = [unit for unit in units if not unit.folded]
    held = {record["id"]: record for room in sorted({unit.room_id for unit in open_units})
            for record in store.room_records(room, kinds=("legacy",))}
    story, refusals = [], []
    for unit in open_units:
        pointer = pointers.get(unit.record_id) or {"node_id": unit.record_id}
        record, moved, named = held.get(unit.record_id) or {}, pointer.get("transfer"), pointer.get("label")
        gap = pointer.get("kind") == "gap" or pointer.get("legacy_type") in ("gap", "cursor_gap")
        period = memory_inventory.record_period(store, {**record, **pointer, "id": unit.record_id, "kind": "legacy"},
                                                {unit.record_id: unit})
        entry = {"kind": "legacy", "id": unit.record_id, "room_id": unit.room_id, "block": unit.block,
                 "label": memory_inventory.quoted(named) if moved and named else str(named or (
                     TRANSFER_LABEL if moved and unit.room_id == LEGACY_ROOM_ID else label(unit.room_id))),
                 "period": _legacy_period(period, pointer.get("range_text")),
                 "span": _legacy_span(unit.ts_span), "rows": unit.rows if unit.raw == "exact" else None,
                 "chars": unit.retelling_chars, "messages": pointer.get("messages"),
                 "gap": _gap_detail(store, pointer) if gap else "", "source_period": period.span,
                 "period_basis": period.source, "period_bases": list(period.bases or (period.source,))}
        if revision := record.get("revision") or pointer.get("revision"):
            entry["revision"] = revision
        if record:  # who wrote it; a transfer's coming and its source's dates (``chronicle_import``)
            meta = _mapping(record.get("metadata"))
            entry["author"] = record.get("author")
            entry["byline"] = memory_inventory.record_byline(record)
            entry.update({key: meta[name] for key, name in memory_inventory.TRANSFER_FACTS
                          if moved and meta.get(name) is not None})
            if moved:
                entry.update(provenance="; ".join((entry["byline"], memory_inventory.transfer_words(record))),
                             stated_span=_legacy_span(meta.get("stated_period")))
        if not gap and record:
            entry["text"] = str(record.get("current_text") or "")
        story.append(entry)
        if unit.refusal:
            response = _mapping(unit.refusal.get("response_ref"))
            read = _mapping(_mapping(response.get("read")).get("arguments"))
            refusals.append({"id": unit.record_id, "revision": entry.get("revision"), "label": entry["label"], "period": entry["period"],
                             "kind": str(unit.refusal.get("kind") or "refused"), "path": str(read.get("path") or ""),
                             **({"source_ref": _portable_ref(response)} if response.get("kind") == "task_source" else {})})
    pages = _story_pages(store, label, {unit.record_id: unit for unit in units}, terminal=sources.terminal,
                         seed_sealing=seed_sealing)
    told = told_map([entry for entry in pages if entry["kind"] == "account"])  # a retold record an account tells
    story = [{**entry, "told_by": told[entry["id"]]} if entry["id"] in told else entry for entry in story]
    progress = memory_inventory.legacy_progress(units)  # the helper retelling's alone: a transfer is no block
    open_blocks = [unit for unit in open_units if not (pointers.get(unit.record_id) or {}).get("transfer")]
    status = {"folded": progress["folded"], "total": progress["periods"], **memory_inventory.story_counts(store),
              "open_records": len(open_blocks), "open_rows": sum(unit.rows for unit in open_blocks),
              "open_chars": sum(unit.retelling_chars for unit in open_blocks), "helper_route": "",
              "accounts": len(store.records(kinds=("account",))),  # in the common view: whole there, not told by a later account
              "accounts_shown": sum(1 for entry in pages if entry["kind"] == "account" and not entry.get("told_by")),
              **tellings.status(pages)}
    if status["folded"] < status["total"]:
        status["helper_route"] = sources.helper_route()
    return story + pages, status, refusals


# --- the live part: marks, live rooms, this room -----------------------------------------------------

Entry = Tuple[Dict[str, Any], Dict[str, Any], int]


def _row_texts(root: pathlib.Path, entries: List[Entry]) -> Iterable[Tuple[str, Dict[str, Any]]]:
    """Read exactly the selected row identities from the dialogue store, together (``read_by_address``)."""
    return chat_chain.read_by_address(root, [address for address, _meta, _pos in entries])


def _spoken(entry: Entry, author: Mapping[str, Any], texts: Mapping[str, Dict[str, Any]],
            root: pathlib.Path | None = None, *, room: Any = None, upto: str = "",
            heading: Optional[Mapping[str, Any]] = None, reaction_excerpt: bool = True) -> Dict[str, Any]:
    """A verbatim lane-1 line with the facts its address line needs (head, size, position); my human's side is
    ``owner_speech``'s. ``room`` shows it, its block's newest row is of the day ``upto``. ``heading``: the author as the row's
    head prints it under a room line that states its route (``label_under_route``), else ``author``; ``reaction_excerpt``:
    ``render_memory_row``'s (``memory_view_conversations._write_lines`` alone sets these two). ``person``: ``recorded_person``."""
    from ouroboros.dialogue_provenance import owner_speech, reaction_target_excerpt, recorded_person, wordless_reaction
    from ouroboros.memory_view_work import speech_facts, spoken_chars
    from ouroboros.presence_message_facts import forwarded_by
    from ouroboros.tools.plan_dialogue import late_act

    row = texts.get(entry[0]["row_sha256"])
    facts = speech_facts(row or entry[1], author)
    # Only an incoming wordless fact uses the compact target; outgoing receipts keep their full fact.
    if (not reaction_excerpt and row is not None and author.get("kind") == "place_fact"
            and row.get("direction") == "in" and row.get("type") != "presence_delivery" and row.get("text", "") == ""
            and reaction_target_excerpt(_mapping(wordless_reaction(row).get("target")))):
        facts["reaction_excerpt_omitted"] = True
    heading, named = heading or author, row_name(entry, author, room, upto)
    head = memory_row_header(entry[0], entry[1], author=heading, named=named)
    line = (f"{head} (row unreadable by its address)" if row is None else render_memory_row(entry[0], late_act(row), author=heading,
            indent=INDENT, model_reply=True, reaction_excerpt=reaction_excerpt, root=root, named=named))
    owner_side = owner_speech(entry[1], author, forwards=True)
    # The shortest form drops the head: a forward keeps there whose words follow.
    writer = f"{lead}my human; " if owner_side and (lead := forwarded_by(entry[1])) else ""
    return {**facts, "owner_side": owner_side, "person": recorded_person(author),
            **({"mark": writer + ("; ".join(named) or chat_chain.format_address(entry[0]))} if owner_side else {}),
            "ref": f"chat {entry[0]['chat_id']} / {entry[1].get('client_message_id') or ''}",
            "text_sha256": sha256_recorded(str(row.get("text") or "")) if row else "",
            "line": line, "head": head, "kind": author.get("kind"),
            "address": chat_chain.format_address(entry[0]), "ts": entry[1].get("ts"), "pos": entry[2], **row_facts(entry[0], room),
            **({"reader_rank": entry[1]["_reader_rank"]} if "_reader_rank" in entry[1] else {}),
            "chars": spoken_chars(row, entry[1], facts)}


def _typed_fact(meta: Mapping[str, Any]) -> str:
    name = TYPED_HOST_FACTS.get(str(meta.get("type") or ""), "")
    if name == "delivery":
        state = _mapping(_mapping(meta.get("transport")).get("delivery")).get("state")
        name = f"delivery {state or 'state not recorded'}"
    elif not name and (event := _mapping(_mapping(meta.get("quiz")).get("secret_outcome")).get("event")):
        name = f"secret request {event}"  # the form's host outcome (``memory_inventory.row_meta``), never a value
    return name


@timed_section("memory_view.working_notes")
def _working_notes(root: pathlib.Path, tasks: List[str]) -> Dict[str, str]:
    """Per root task whose result names working notes (``main_context_authority.WORKING_NOTES_FIELD``: what its latest
    applied fold kept), the fact and exact reader from that field alone. One batch reads the results; a result
    without a notes address makes no entry. The notes' words and availability are read only by choice."""
    from ouroboros.main_context_authority import WORKING_NOTES_FIELD, retained_reader
    from ouroboros.task_results import load_working_note_results

    facts: Dict[str, str] = {}
    for task, saved in load_working_note_results(root, tasks).items():
        ref = saved.get(WORKING_NOTES_FIELD) if isinstance(saved, Mapping) else None
        if not isinstance(ref, Mapping) or not ref.get("path"):
            continue
        facts[task] = f"working notes kept: {source_reader({}, retained_reader(root, task, ref))}"
    return facts


def _task_status_row(root_id: str, group: List[Tuple[Entry, Dict[str, Any]]]) -> Optional[Entry]:
    """The newest status by ordinal within its priority, independent of the group's display order."""
    def summary(kinds: frozenset, kind: str = "task_summary") -> Optional[Entry]:
        return max((entry for entry, _cls in reversed(group) if entry[1].get("type") == kind
                    and entry[1].get("summary_kind") in kinds and str(entry[1].get("task_id") or "") == root_id),
                   key=lambda entry: entry[2], default=None)
    # The terminal projection, else a Project's completion row pinned to Main (the host writes it
    # without a kind), else the host's facts row; a helper's retelling is never a status.
    return summary(TERMINAL_SUMMARY_KINDS) or summary(_KINDLESS, "project_completion_summary") or summary(_HOST_FACTS)


def _task_line(root_id: str, group: List[Tuple[Entry, Dict[str, Any]]], texts: Mapping[str, Dict[str, Any]],
               summaries: Mapping[str, Any], notes: str = "", room: Any = None, upto: str = "") -> Dict[str, Any]:
    """One line for a task's lane-2 rows: the host's status, never a child's report or a retelling, and its first and
    last stored row; ``notes``: the working notes its result names (``_working_notes``)."""
    chosen = _task_status_row(root_id, group)
    if chosen is not None:
        status = _indented(render_row_text(texts.get(chosen[0]["row_sha256"]) or chosen[1])).lstrip()
    else:
        (_address, meta, _pos), cls = group[-1]
        status = (f"running or unreported; last row {meta.get('type') or meta.get('direction') or 'row'} by "
                  f"{cls['author'].get('label')}, {meta.get('text_chars', 0)} chars")
    children = list(dict.fromkeys(str(entry[1].get("task_id")) for entry, _cls in group
                                  if entry[1].get("task_id") and str(entry[1].get("task_id")) != root_id))
    tally = Counter(str(entry[1].get("status") or "unknown") for entry, _cls in group
                    if entry[1].get("summary_kind") == "terminal_result_projection"
                    and str(entry[1].get("task_id") or "") in children)
    parts = []
    for entry, _cls in group:
        row = texts.get(entry[0]["row_sha256"]) or {}
        if entry != chosen and isinstance(row.get("presence_recovery"), Mapping):
            # A later canonical terminal owns status, but does not erase the earlier
            # source-bound observation. This history is not a new current verdict.
            parts.append(f"observation at {row.get('ts') or 'unknown time'}: " + _indented(render_row_text(row)).lstrip())
    if children:
        parts.append(f"children {len(children)}" + (" (" + ", ".join(f"{name} {n}" for name, n in sorted(tally.items()))
                                                    + ")" if tally else ""))
    reader = stored_row_fields([entry for entry, _cls in group])
    away = room is not None and not reader["stored_bounds"][0].startswith(f"row:{room}@")  # written in another chat
    parts += [f"rows {len(group)}: {run_ids([reader], *reader['stored_bounds'], chat=away)}"]
    parts += [f"{name}: {chat_chain.short_address(entry[0])}" for entry, _cls in group
              if (name := _typed_fact(entry[1]))] + ([notes] if notes else [])
    summary = f" — summary: «{gist['summary']}»" if (gist := summaries.get(root_id)) else ""
    return {**task_lines(root_id, row_time(group[0][0][1].get("ts"), upto), status, parts, summary), **reader}


def _loose_line(entry: Entry, cls: Mapping[str, Any], texts: Mapping[str, Dict[str, Any]], room: Any, upto: str) -> str:
    """A lane-2 row without a task: a host notice by its words, anything else by type and size only."""
    address, meta, _pos = entry
    head = memory_row_header(address, meta, author=cls["author"], named=row_name(entry, cls["author"], room, upto))
    fact = _typed_fact(meta)
    if fact:
        return f"{head} {fact}"
    if cls["author"].get("kind") == "host":
        return f"{head} " + _indented(render_row_text(texts.get(address["row_sha256"]) or meta)).lstrip()
    return f"{head} {meta.get('type') or meta.get('direction') or 'row'}, {meta.get('text_chars', 0)} chars, read by address"


def _lanes(root: pathlib.Path, entries: List[Entry], lineage: Mapping[str, Any], summaries: Optional[Mapping[str, Any]] = None,
           room: Any = None, upto: str = "") -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Lane 1 verbatim (people and my words to them) and lane 2 as one line per root task; ``summaries``: the
    capture's gists by work (``memory_view_work.gists``), none when a caller gives none; ``room``, ``upto``: ``_spoken``'s."""
    summaries = summaries or {}
    classed = [(entry, row_class(entry[1], pos=entry[2], **lineage)) for entry in entries]
    groups: Dict[str, List[Tuple[Entry, Dict[str, Any]]]] = {}
    order: List[Tuple[int, str, Any]] = []
    needed: List[Entry] = []
    for entry, cls in classed:
        meta = entry[1]
        if cls["lane"] == 1:
            needed.append(entry)
            continue
        task = str(meta.get("root_task_id") or meta.get("task_id") or "")
        if task and task not in groups:
            order.append((entry[2], task, None))
        if task:
            groups.setdefault(task, []).append((entry, cls))
        else:
            order.append((entry[2], "", (entry, cls)))
        if meta.get("type") in ("task_summary", "project_completion_summary") or (
                not task and cls["author"].get("kind") == "host"):
            needed.append(entry)
    from ouroboros.host_notice import coalesce_room_host_items
    from ouroboros.unanswered_owner_mail import annotate_unanswered_words

    texts = dict(_row_texts(root, needed))
    notes = _working_notes(root, list(groups))
    lane1 = annotate_unanswered_words(root, coalesce_room_host_items(
        [(entry[0]["row_sha256"], _spoken(entry, cls["author"], texts, root, room=room, upto=upto))
         for entry, cls in classed if cls["lane"] == 1], texts))
    lane2 = []
    for pos, task, loose in order:
        rows = groups[task] if task else [loose]
        lines = (_task_line(task, rows, texts, summaries, notes.get(task, ""), room, upto) if task else
                 {"line": display_text(_loose_line(*loose, texts, room, upto)), **bound_numbers(loose[0][0], loose[0][0])})
        lane2.append({**lines, "task": task, "ts": rows[0][0][1].get("ts"), "pos": pos,
                      "first": chat_chain.format_address(rows[0][0][0]), "last_ts": rows[-1][0][1].get("ts"),
                      "last": chat_chain.format_address(rows[-1][0][0]), "last_pos": rows[-1][0][2],
                      **(stored_row_fields([loose[0]]) if not task and "_reader_rank" in loose[0][1] else {})})
    return lane1, lane2


def _notes_by_room(store: ChronicleStore, room_id: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
    """My notes no page has sealed yet (``note:<id>`` outside the room's sealed set), by room."""
    by_room: Dict[str, List[Dict[str, Any]]] = {}
    for record in store.room_records(room_id, kinds=("note",)):
        by_room.setdefault(str(record["room_id"]), []).append(record)
    notes: Dict[str, List[Dict[str, Any]]] = {}
    for room in sorted(by_room):
        sealed = store.sealed_row_refs(room)
        kept = [{**({"lead_rule": record["metadata"]["lead_rule"]} if "lead_rule" in _mapping(record.get("metadata")) else {}),
                 "id": record["id"], "date": _minute(record.get("ts")).split(" ")[0], "ts": str(record.get("ts") or ""),
                 "author_kind": str(_mapping(record.get("author")).get("kind") or ""),
                 "task_id": str(record.get("author", {}).get("task_id") or ""),
                 "role": str(_mapping(_mapping(record.get("author")).get("focus")).get("role") or "mind"),
                 "origin": dict(_mapping(_mapping(record.get("author")).get("focus"))), **_record_words(record)}
                for record in by_room[room] if f"note:{record['id']}" not in sealed]
        if kept:
            notes[room] = kept
    return notes


def _origins(root: pathlib.Path, room: str, lane_rows: List[Entry], *, gaps=None) -> List[Dict[str, Any]]:
    """The owner's words that started this Project, when no open row of the room carries them (``opening_view``)."""
    from ouroboros.project_dialogue import _source_ref_identity, opening_view, project_origin_rows  # D03->D17 is lazy-only

    present = {tuple(key) for _address, meta, _pos in lane_rows for key in meta.get("source_keys") or ()}
    try:
        origins = project_origin_rows(root, int(room), gaps=gaps)
    except StoreError as exc:  # the retained openings cannot be read now: a named gap, never "none retained"
        if gaps is not None:
            gaps.add(f"The Project's retained openings could not be read now ({type(exc).__name__}).")
        return []
    return [{"ts": str(origin["ref"].get("ts") or ""), **opening_view(origin), "origin_ref": dict(origin["ref"]),
             "ref": f"chat {origin['ref'].get('chat_id')} / {origin['ref'].get('client_message_id') or 'no client id'}"}
            for origin in origins
            if not origin.get("text_placeholder") and _source_ref_identity(origin["ref"]) not in present]


def _capture_room(store: ChronicleStore, root: pathlib.Path, spec: ViewSpec, label: Callable[..., str],
                  entries: List[Entry], notes: Mapping[str, List[Dict[str, Any]]],
                  lineage: Mapping[str, Any], story: List[Dict[str, Any]] = (),
                  gaps: Optional[set] = None, *, summaries: Mapping[str, Any], placement_gap=None) -> Dict[str, Any]:
    """The current room: head, standing facts, page (retold records, pages under parts, notes), origins, lanes. A record
    whole in my story is not retold; a selected account carries its records, a part its members, at their source readers
    (``told`` counts them, ``told_here`` names them, folded records too). A standing part (the mind's, or a helper's
    draft not pending as a candidate) stands for its members as in my story, keeping period and address (``standing``)."""
    from ouroboros.memory_sealing import room_seals

    room = str(spec.room_id)
    records = store.room_records(room)
    whole = {e["id"] for e in story if e.get("kind") == "legacy" and e.get("text") and not e.get("told_by")}
    teller = {**told_map([e for e in story if e.get("kind") == "account"]), **tellings.held_in(story)}  # the latest shown selections; my tellings' holds
    told = set(teller)
    told |= {member for record in records if record["kind"] == "part" and record["id"] in told
             for member in store.folded_members(record["id"])}
    standing = {record["id"] for record in records if record["kind"] == "part"}  # room_records: no candidate or rejected
    sample = next((meta for _address, meta, _pos in reversed(entries)
                   if meta.get("transport") or meta.get("presence_provenance")), None)
    facts: Dict[str, Any] = {"room_id": room, "label": label(room, sample), "head": store.room_head(room),
                             "facts": memory_inventory.room_facts(store, room, entries, lineage, len(notes.get(room, ()))),
                             "legacy": [], "under_parts": [], "notes": [], "origins": [], "since": "",
                             "lane1": [], "lane2": [], "told": [], "project_words": None, "newest": "", "sealed_by": []}
    if gaps:
        facts["facts"]["gaps"] = sorted(gaps)
    if placement_gap:
        facts["facts"]["placement_incomplete"] = True  # the capture names the cause once for all rooms
    if entries and spec.role not in DELEGATED_FOCUS_ROLES:  # S1: what a page in my finishing response covers here
        facts["newest"] = chat_chain.format_address(max(entries, key=entry_reader_rank)[0])
    counts, facts["sealed_by"] = room_seals(store, room)
    facts["facts"].update(counts)
    if spec.room_page:
        units = {unit.record_id: unit for unit in memory_inventory.legacy_units(store, root)}
        retold = [record for record in records if record["kind"] in ("legacy", "gap")]
        pointer_records = records
        if room == MAIN_ROOM and spec.role != "nanny":  # the room-less retellings (the flat summary, a mixed
            # era) predate rooms and were Main's memory: whole and first for every focus that starts with the top
            # level of the life account (a child included); a nanny carries no life account and no story, so it
            # gets neither the text nor a pointer
            roomless = store.room_records(LEGACY_ROOM_ID)
            pointer_records = [*records, *roomless]
            retold[:0] = [record for record in roomless if record["kind"] == "legacy"
                          and _mapping(record.get("metadata")).get("legacy_type") not in ("gap", "cursor_gap")]
        facts["legacy"] = [_room_legacy(store, record, units) for record in retold
                           if not tellings.folded_here(record, units.get(record["id"]), spec.story)
                           and record["id"] not in whole and record["id"] not in told]
        own = {} if spec.story else {e["id"]: {**e, "part": None} for e in memory_sealing.with_answered(root, _story_pages(store, label, units, room))
                                      if e["room_id"] == room and e["kind"] != "account"}
        facts["under_parts"] = [own.get(record["id"]) or {"id": record["id"], "kind": record["kind"], "part": record["folded_into"],
                                 "period": _period((p := memory_inventory.record_period(store, record, units)).span, p.note()),
                                 "text": str(record.get("current_text") or ""), "revision": record["revision"],
                                 **({"standing": True} if record["folded_into"] in standing else {})}  # every view, a storyless nanny's too (owner, 6 Dec 2026)
                                for record in (records if spec.story else store.pages_of_room(room)) if record["kind"] in ("page", "part") and record["id"] not in told and (record.get("folded_into") or record["id"] in own)]
        facts["under_parts"] += [entry for entry in own.values() if entry["kind"] == "telling"]  # a storyless view's own
        facts["notes"] = list(notes.get(room, ()))
        main = room == MAIN_ROOM and spec.role != "nanny"  # Main's page carries the room-less retellings too
        # A folded record is no story entry, so it joins ``told_here`` from the room's own records.
        folded = [{"id": record["id"], "room_id": str(record["room_id"]), "told_by": teller[record["id"]],
                   "source_period": memory_inventory.record_period(store, record, units).span}
                  for record in pointer_records if record.get("folded_into")
                  and record["id"] in teller]
        folded += tellings.sections_under(pointer_records, story, lambda r: memory_inventory.record_period(store, r, units).span)
        facts["told"] = told_here([*story, *folded], {room, *((LEGACY_ROOM_ID,) if main else ())})
    sealed = spec.room_lanes and spec.role == "integrator"  # the root's own view of its project's sealed rows
    project = (spec.origin_words or sealed) and room.lstrip("-").isdigit() and int(room) in (
        memory_inventory.membership_facts(root).project_chat_ids)
    if spec.origin_words and project:
        origin_gaps = None if sealed else set()  # project_words already discloses these gaps for a root
        facts["origins"] = _origins(root, room, entries if spec.room_lanes else [], gaps=origin_gaps)
        if origin_gaps:
            facts["origin_gaps"] = sorted(origin_gaps)
    if spec.room_lanes and entries:
        facts["since"] = _minute(facts["facts"]["earliest"])  # the rows' first stored time, not the first row read
        facts["rows_upto"] = rows_upto(entries)
        facts["lane1"], facts["lane2"] = _lanes(root, entries, lineage, summaries, facts["room_id"], facts["rows_upto"])
        if store.sealed_row_refs(room) and any(r["owner_side"] for r in facts["lane1"]):  # my last reply may be a told one
            facts["replied"] = chat_chain.last_reply_position(root, room, lineage)
    if sealed and project:  # never Main: my human's project rows that left the open conversation, whole and dated
        from ouroboros.owner_words import project_words
        from ouroboros.unanswered_owner_mail import annotate_unanswered_project_words

        facts["project_words"] = annotate_unanswered_project_words(root, project_words(
            root, int(room), open_rows=[*facts["lane1"], *facts["origins"]], indent=INDENT, reported_gap=placement_gap))
    return facts


def _room_legacy(store: ChronicleStore, record: Mapping[str, Any], units: Mapping[str, Any]) -> Dict[str, Any]:
    """A retold or transferred record of a room page: its words, its period and, for a transfer, whose they are and
    how they came; a helper's room-less retelling keeps its "unknown provenance" label."""
    moved = memory_inventory.transfer_words(record)
    of = ("; ".join((memory_inventory.record_byline(record), moved)) if moved
          else LEGACY_ROOM_LABEL if str(record.get("room_id")) == LEGACY_ROOM_ID else "")
    period, meta = memory_inventory.record_period(store, record, units), _mapping(record.get("metadata"))
    return {"id": record["id"], "revision": record["revision"], "text": str(record.get("current_text") or ""), "of": of, "transfer": bool(moved),
            **({"gap": _gap_detail(store, {"node_id": record["id"]})} if record["kind"] == "gap" or meta.get("legacy_type") in ("gap", "cursor_gap") else {}),
            "period": _legacy_period(period, meta.get("legacy_range_text"))}


def _capture_live(store: ChronicleStore, root: pathlib.Path, spec: ViewSpec, label: Callable[..., str],
                  story: List[Dict[str, Any]], *, grouped: Callable[[], None]) -> tuple:
    """``(this room, my other conversations, marks, waiting, acting, lost)`` from the same captured rows, notes and
    active marks; ``acting`` is every room's acting marks as read here (None when this view reads none); ``lost`` names
    gaps in placement and the errors reading my other conversations (``store_status``): nothing where all was read."""
    from ouroboros import memory_view_conversations as conversations

    lineage = row_lineage(root)
    if (alone := marks_alone(store, root, spec, label, lineage)) is not None:
        return alone
    integrating = spec.role not in DELEGATED_FOCUS_ROLES
    notes = (_notes_by_room(store) if integrating or spec.other_conversations else
             _notes_by_room(store, spec.room_id) if spec.room_id is not None else {})
    gaps, quiet, sealed, ordered_seals = {}, {}, {}, set()  # gaps by room: ``room_appearances.GAP_DETAILS``
    by_room, waiting, projects, lost = {}, {}, [], {}
    if spec.other_conversations:  # running works and closure notices (``closed.delivery``) of my other conversations
        from ouroboros.projects_registry import list_projects

        with conversations.named_in(lost, "project_registry"):  # it makes no readable room history unavailable
            projects = list_projects(root, strict=True, oldest_first=True, dialogue_facts=False)
        by_room = memory_inventory.open_rows_by_room(root, gaps=gaps, quiet=quiet, sealed=sealed, lost=lost, ordered_seals=ordered_seals,
                                                      sealed_rooms=memory_inventory.conversation_seal_rooms(notes, projects))
    elif spec.room_id is not None:  # the room's facts are counted from its open rows, its lanes drawn or not
        by_room = {spec.room_id: memory_inventory.open_room_rows(root, spec.room_id, gaps=gaps.setdefault(spec.room_id, set()))}
    grouped()  # widening is complete; the remaining readers can reuse accepted room answers
    # The authors of rows written before the lineage epoch, read at once for every room (not one task at a time).
    for source in (by_room, quiet):
        warm_lineage(lineage, ((meta, pos) for entries in source.values() for _address, meta, pos in entries))
    from ouroboros.memory_sealing import held_finishes
    from ouroboros.memory_view_work import bind, gists
    held = held_finishes(root, by_room) if spec.room_lanes or spec.other_conversations else {}
    summaries, proofs = gists(held, chat_chain.format_address, by_room, quiet, sealed)
    room = (_capture_room(store, root, spec, label, by_room.get(spec.room_id, []), notes, lineage, story,
                          gaps.get(spec.room_id), summaries=summaries, placement_gap=lost.get("room_gap"))
            if spec.room_id is not None else None)
    marks = store.active_marks(None) if spec.marks != "none" or integrating else None
    groups = (conversations.capture(store, root, spec, label, by_room, notes, lineage, quiet=quiet, sealed=sealed,
                                    gaps=gaps, projects=projects, summaries=summaries,
                                    ordered_seals=ordered_seals, lost=lost) if spec.other_conversations else [])
    bind(room, groups, summaries, proofs)
    if integrating:
        from ouroboros.memory_waiting import measure

        waiting = measure(marks, notes, None if "held" in lost else groups, store.waiting_drafts())
    return room, groups, _capture_marks(store, spec, label, marks, lineage), waiting, marks, lost


def capture_memory_view(drive_root: Any, task: Mapping[str, Any], spec: ViewSpec, *,
                        rendered: Optional[list] = None, activate: bool = True, heads: bool = True) -> MemoryViewSnapshot:
    """One request's facts. While import is held, refused or unreadable, report the reason and room without story,
    lanes, other conversations or their chain read. The bound owner words are still read. A dialogue or task store that
    fails (``StoreError``: my journal raises none) takes the conversations; what the journal gave stays (``held``).

    Activate once, even at a helper's birth: the accepted capture lends its marks to the owner-words block
    (``owner_relay.task_words_text``). ``rendered`` receives the rows that block prints for the same request's brief
    (``context._capture_context_core``). An all-room view may try heads before retrying with whole facts.
    """
    root = pathlib.Path(drive_root)
    word_sources: Dict[str, Any] = {}
    def words(marks: Any = None) -> str:
        return _owner_words_block(task, root, marks=marks, sources=word_sources, rendered=rendered) if spec.owner_words else ""

    def room_entry():
        # Name this room from its latest inbound facts before a historical sample can name it.
        label = room_labeler(root)
        return label, {"room_id": spec.room_id, "label": label(spec.room_id)} if spec.room_id is not None else None

    status = _activation(ChronicleStore(root), activate=activate)
    label, bare = room_entry()
    if status["state"] != "active":
        return MemoryViewSnapshot(spec=spec, store_status=status, frontier={}, room=bare, owner_words=words(), owner_words_sources=word_sources)
    def read(candidate, label):
        store, pending, story, story_status, refusals = ChronicleViewReader(root), [], None, {}, []
        args = memory_inventory.view_capture_args(spec, heads=candidate and activate, name_alone=name_alone(spec, label))
        with capture(root, **args) as derived:
            frontier, sequence = legacy_frontier(store), store.newest_sequence()  # the marks below read this state
            try:
                with ExitStack() as proof:
                    if args["view_plan"].heads and derived is not None and derived.get("membership_proof") is None:
                        defer_membership(derived, proof)
                    seed_sealing = activate and (spec.room_id is not None or spec.other_conversations)
                    story, story_status, refusals = (capture_story(store, root, label, seed_sealing=seed_sealing, defer=pending.append)
                                                     if spec.story else ([], {}, []))
                    live = (_capture_live(store, root, spec, label, story, grouped=proof.close) if activate
                            else (None, [], _capture_marks(store, spec, label), {}, None, {}))  # passive: marks, no open dialogue
            except StoreError as exc:  # my journal stands pinned here
                live, story = journal_alone(store, spec, label, story, _notes_by_room, exc), story or []
        for remember in pending:
            remember()
        return (*live, frontier, sequence, story, story_status, refusals, memory_inventory.tail_filling(derived))

    try:
        for candidate in (True, False) if heads else (False,):
            try:
                (room, groups, marks, waiting, acting, lost,
                 frontier, sequence, story, story_status, refusals, filling) = read(candidate, label)
                break
            except HeadsUnproven as exc:
                if not candidate:
                    raise
                counted("heads_unproven")
                log.info("memory view: the tail heads were not proved (%s); read whole", str(exc))
            label, bare = room_entry()  # outside the exception: the abandoned buffers and memo can go
    except MemoryError:
        raise
    except Exception as exc:  # a journal that turns unreadable mid-capture still leaves a view with its reason
        log.warning("memory view: the chronicle could not be read", exc_info=True)
        return MemoryViewSnapshot(spec=spec, store_status={"state": "journal_unreadable",
                                                           "reason": f"{type(exc).__name__}: {exc}"},
                                  frontier={}, room=bare, owner_words=words(), owner_words_sources=word_sources)
    owner_words = words(acting)  # drawn once, with the marks this capture holds
    if room:
        from ouroboros.memory_forms import mark_reply_protection

        if room.get("origin_gaps") and word_sources.get("gaps"):
            # Only fold gaps the host already rendered, never similar text inside an owner's message.
            room["origin_gaps"] = [g for g in room["origin_gaps"] if f"[Host fact: {g}]" not in word_sources["gaps"]]
        mark_reply_protection(room["lane1"], task, room.get("replied", -1), room.get("project_words") or ())  # by identity
    status = {**status, **({"tail_facts": "filling"} if filling else {}), **lost}  # filling: read live, the stored tail lacks rows
    return present_view(MemoryViewSnapshot(spec=spec, store_status=status,
                              frontier={"status": frontier.get("status"), "pos": frontier.get("pos")},
                              story=tuple(story), room=room or (bare if "held" in lost else None), conversations=tuple(groups), marks=tuple(marks), waiting=waiting,
                              legacy_blocks=story_status, fallback_refusals=tuple(refusals), owner_words=owner_words, owner_words_sources=word_sources,
                              chronicle_sequence=sequence))


# --- rendering ------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class FloorLevel:
    """The physical floor's verdict: per step, the ids of the elements shown only by address.

    The empty level is the full view; ``memory_floor.fit_memory_view`` fills it in ladder
    order. ``by_budget`` counts the elements only an owner-selected mode target took (the
    window alone would have kept them).
    """
    addressed: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    by_budget: int = 0

    @property
    def steps(self) -> Tuple[Tuple[str, int], ...]:
        """``(("F1", 7), ("F2", 1))``: how many elements each step turned into addresses."""
        return tuple((step, len(ids)) for step, ids in self.addressed)


FULL_VIEW = FloorLevel()
_STORY_INTRO = ("My parts and my accounts, oldest first, then the sealed pages no part or account holds "
                "yet, in the order they were sealed; each is mine unless marked. "
                "Anything named here is one memory_read away by its id.")


def _page_pointer(entry: Mapping[str, Any]) -> str:
    selection = f"; selection {entry['selection']}" if entry.get("selection") else ""
    return f"- {entry['label']}; {entry['period']}; {entry['kind']}; memory_read(node_id='{entry['id']}'){selection}"


def _own_words(entry: Mapping[str, Any]) -> Tuple[str, str]:
    """``(own words, signed corrections)`` of a captured page, part or note (``_record_words``). Every form that prints
    its own words, whole or shorter, keeps the corrections beside them; a view saved before the split keeps none apart."""
    text, own = str(entry.get("text") or ""), entry.get("own_chars")
    return (text, "") if own is None else (text[:own], text[own:].removeprefix("\n\n"))


def _fix_lines(entry: Mapping[str, Any]) -> List[str]:
    """A part's signed corrections and rejections of its members, beside every form of the part's words."""
    return [f"- {'correction by me of' if fix['kind'] == 'correction' else 'my rejection of the draft'} {fix['target']}:\n"
            f"{_indented(fix['text'])}" for fix in entry.get("fixes") or ()]


def _page_label(entry: Mapping[str, Any]) -> str:
    """The page's first sentence, without a length cut or an invented summary, its signed corrections beside it
    (``_own_words``, ``_fix_lines``), and its reader. What goes no lower (``tellings.keeps_lead``) keeps the helper who
    drafted it and an ending of that work that is no plain success."""
    words, corrections = _own_words(entry)
    said = "\n\n".join(text for text in (first_sentence(words), corrections) if text)
    signer, status = entry.get('signer') or 'Light', entry.get('status')
    attribution = (f" (draft by {signer}, not yet accepted)" if status == 'draft' else f" (drafted by a helper ({signer}), accepted by me)"
                   if status == 'accepted' and tellings.keeps_lead(entry) else '')
    missing = " (record opening, no lead)" if "lead_rule" not in entry else ""
    return "\n".join([_page_pointer(entry) + attribution + missing, _indented(said), *_fix_lines(entry),
                      *change_lines(entry, short=True), *tellings.ending_lines(entry)])


def _page_short(entry, gone=(), *, lead=False):
    return "\n".join([_page_label(entry) if lead else _page_pointer(entry), *page_quote_lines(entry, gone, short=True)])


def account_run(entry, form, told, gone=()) -> List[str]:
    """An account as the story draws it in ``form``, then the one line of what is told through it (``told`` by teller)."""
    return story_record_lines(entry, form, gone, _page_lines, _page_short) + told_lines(entry["id"], told)


def _page_lines(entry: Mapping[str, Any], gone=(), *, quote_sink=None) -> List[str]:
    head = f"### {entry['label']} · {entry['period']} · {entry['kind']} {entry['id']}"
    if entry.get("kind") == "account":  # its words, compact composition, and new source changes in full
        return ["", head, *account_lines(entry, gone)]
    lines = ["", head, _indented(entry["text"])]
    if quote_sink is None:
        lines.extend(page_quote_lines(entry, gone))
    else:
        quote_sink()  # pricing consumes the selected quotes here, outside the fixed run
    if entry.get("status") == "draft":
        lines.append(f"(draft by a helper ({entry.get('signer') or 'Light'}), not yet accepted or rejected by me)")
    elif entry.get("status") == "accepted":
        lines.append(f"(drafted by a helper ({entry.get('signer') or 'Light'}), accepted by me)")
    if entry.get("stamp"):
        lines.append(f"({entry['stamp']})")
    lines.extend(entry.get("terminal_links") or ())
    return lines + _fix_lines(entry) + tellings.lines(entry)  # a record's own corrections stand inside its text (chronicle_store._interpret)


def _retold(item: Mapping[str, Any], short: bool = False) -> str:
    """A record of this room's page (retold, under a part, or a storyless view's own page with its evidence), whole or by address with its
    length (F4); what keeps its first sentence there is shorter by that sentence, as in the story."""
    if short and tellings.keeps_lead(item):  # a storyless view has no later stage for what it only kept from below
        return _page_short({**item, "quotes": [q for q in item.get("quotes") or () if not q.get("kept")]}, lead=True)
    head = (f"#### {item['kind']} {item['id']} — {item['period']} — under part {item['part']}" if item.get("part")
            else f"#### {item['id']} — {item['period']}" + (f" — {item['of']}" if item.get("of") else ""))
    if short:
        return f"{head} — {item.get('original_chars', len(item['text']))} chars — memory_read(node_id='{item['id']}')"
    return "\n".join([f"{head}\n{_indented(item['text'])}", *(_page_lines(item)[3:] if "stamp" in item else ())])


def room_record_form(item: Mapping[str, Any], retold: Any) -> str:
    """The form a record of this room's page takes under F4 (``retold``), as ``_retold`` draws it."""
    return ("address" if item.get("standing") else
            story_record_form(item, () if tellings.keeps_lead(item) else retold, retold))


def _repeat_tag(item: Mapping[str, Any]) -> str:
    n = int(item.get("occurrences") or 1)
    if n <= 1:
        return ""
    bounds = item.get("stored_bounds") or (item.get("first") or item["address"], item.get("last") or item["address"])
    return f", repeated ×{n}, {'..'.join(printed([item], *bounds))}"


def _row_pointer(item: Mapping[str, Any], what: str) -> str:
    if item.get("kind") == "place_fact":  # no words to size
        return f"{item['head']} (reaction — read by address)"
    return f"{item['head']} ({sized(item, what)}{_repeat_tag(item)} — read by address)"


def _row_opening(item: Mapping[str, Any], what: str) -> str:
    if item.get("kind") == "place_fact":
        return _row_pointer(item, what)
    opening = str(item.get("text") or item["line"].removeprefix(item["head"])).strip().splitlines()[0:1]
    return f"{item['head']} ({what}, {item['chars']} chars{_repeat_tag(item)}; opening, no retelling): " + " ".join(opening)[:160]


def rows_span(items: List[Dict[str, Any]]) -> Tuple[Any, ...]:
    """A range line's price key: counts by kind and the stored endpoints with their timestamps."""
    first, last = stored_row_extents(items)
    total = sum(int(item.get('occurrences', 1)) for item in items)
    hosts = sum(int(item.get('occurrences', 1)) for item in items if item['kind'] == 'host')
    return (total, sum(item['kind'] == 'ouroboros' for item in items), sum(item['kind'] == 'place_fact' for item in items),
            hosts, *first, *last)


def _rows_line(room: Mapping[str, Any], items: List[Dict[str, Any]]) -> str:
    count, mine, reactions, hosts, first_ts, first, last_ts, last = rows_span(items)
    first, last = printed(items, first, last)
    return (f"{count} earlier rows, oldest first, by address ({mine} my replies, "
            f"{count - mine - reactions - hosts} people's words{f', {reactions} reactions' if reactions else ''}"
            f"{f', {hosts} host notices' if hosts else ''}), "
            f"{_minute(first_ts)} → {_minute(last_ts)}; "
            f"memory_read(room_id='{room['room_id']}', rows=true, from='{first}', to='{last}'). "
            "Verbatim rows within this range remain below in place.")


def _story_line(items: List[Dict[str, Any]]) -> str:
    return (f"{len(items)} older {tellings.counted(items)} by address, {items[0]['period']} → {items[-1]['period']}; "
            "memory_read(story=true, start=0) lists every current id and its exact reader.")


def _facts_line(room: Mapping[str, Any], items: List[Dict[str, Any]]) -> str:
    """The earliest task lines of this room as one address line with their period (F1)."""
    (first_ts, first), (last_ts, last) = stored_row_extents(items)
    first, last = printed(items, first, last)
    return (f"{len(items)} earlier task{'' if len(items) == 1 else 's'}, {_minute(first_ts or '?')} → "
            f"{_minute(last_ts or '?')}: memory_read(room_id='{room['room_id']}', rows=true, from='{first}', to='{last}')")


# What a room's open rows may lack, including the room rule's gaps.
_GAP_WORDS = {**chat_chain.ROOM_RULE_GAPS,
              "appearances_deriving": "rows it shows from other rooms are still being indexed",
              "reply_target_unreadable": "a Reply whose target cannot be read may belong here"}


def _facts_text(facts: Mapping[str, Any], of: str = "this room") -> str:
    """The same wording of ``memory_inventory.room_facts`` wherever a room is named.
    A page can leave earlier rows open, so show the earliest open row beside the last covered one.
    """
    reactions = f"reactions {facts['reactions']}, " if facts.get("reactions") else ""
    reactions += f"host notices {facts['host_notices']}, " if facts.get("host_notices") else ""
    reactions += f"author not recorded {facts['unattributed']}, " if facts.get("unattributed") else ""
    rows = (f"open {_minute(facts['earliest'])} → {_minute(facts['latest'])}; people {facts['people']}, "
            f"mine {facts['mine']}, {reactions}task facts {facts['task_facts']}, ~{facts['chars']} chars" if facts["rows"]
            else "no open rows observed" if facts.get("gaps") or facts.get("placement_incomplete") else "no open rows")
    rows += "".join(f"; incomplete: {_GAP_WORDS.get(kind, kind)}" for kind in facts.get("gaps") or ())
    if facts.get("running_tasks"):
        rows += "; running work: " + ", ".join(f"get_task_result(task_id='{task}')" for task in facts["running_tasks"])
    notes = f"; my notes not yet sealed: {facts['notes']}" if of == "this room" else ""
    pages = (f"pages of {of}: {facts['pages']}, last covered row {_minute(facts['last_covered'])}" if facts["pages"]
             else f"no page of {of} yet")
    return f"{rows}{notes}; {pages}{tellings.room_words(facts)}"


def _rooms_line(rooms: List[Dict[str, Any]]) -> str:
    """A bounded aggregate with a directory reader, regardless of the room count."""
    facts = [room["facts"] for room in rooms]
    summed = {key: sum(item.get(key, 0) for item in facts) for key in ("rows", "people", "mine", "reactions", "host_notices", "task_facts", "chars", "notes", "pages")}
    summed["earliest"] = min((item["earliest"] for item in facts if item["earliest"]), default="")
    for key in ("latest", "last_covered"):
        summed[key] = max((item[key] for item in facts), default="")
    summed["placement_incomplete"] = any(item.get("placement_incomplete") for item in facts)
    return f"{len(rooms)} open rooms; {_facts_text(summed, 'these rooms')}; memory_read(room_id='*', start=0)"


def _pages_line(status: Mapping[str, Any]) -> str:
    """The story's standing last line: my pages (and when I last sealed one), a helper's drafts, parts, and my
    tellings from the first one on; zeros say zeros."""
    latest = f" (latest {status['latest_by_me']})" if status.get("latest_by_me") else ""
    return (f"Pages sealed by me: {status.get('pages_by_me', 0)}{latest}; drafted by a helper: "
            f"{status.get('helper_pages', 0)}; parts: {status.get('parts', 0)}{tellings.count_words(status)}.")


STORY_STEPS = ("F3", "F5l", "F5", "F5a", "F7")  # F7 affects only the story's human quotes


def render_story(snapshot: MemoryViewSnapshot, level: FloorLevel = FULL_VIEW, *, part=_rendered) -> str:
    """Draw ``## My story`` from its captured sources, whole by default (order: ``_story_pages``).
    F3 groups old retellings by room. F5l keeps first sentences; F5 addresses by age (``floor_order``), not display order;
    F5a lists a range. Human quotes stay until F7. Accounts keep their told periods and counts with a reader in both forms."""
    key = _story_key(level)
    counted("view_renders", key=("story", id(snapshot), key))
    return _story_text(snapshot, dict(key), part=part)


def _story_key(level: FloorLevel) -> Tuple[Any, ...]:
    return tuple((step, shown) for step, ids in level.addressed if step in STORY_STEPS
                 if (shown := tuple(i for i in ids if i.startswith("quote:")) if step == "F7" else ids))


def story_is_whole(level: FloorLevel) -> bool:
    """Whether ``level`` names no story step: its story is then the whole story's text, the same for every focus."""
    return not _story_key(level)


def story_chars(snapshot: MemoryViewSnapshot, level: FloorLevel = FULL_VIEW) -> int:
    """``json_chars(render_story(snapshot, level))`` from the snapshot's run prices, without drawing the level."""
    return story_block_chars(snapshot, _story_key(level), _story_runs, json_chars)


def _story_text(snapshot: MemoryViewSnapshot, gone: Mapping[str, Tuple[str, ...]], part=_rendered) -> str:
    lines = []
    _story_runs(snapshot, gone, lambda _key, make, *how, quotes=None: lines.extend(part(make(), *how)))
    return "\n".join(lines)


def _story_runs(snapshot, gone, put):
    """Emit these exact line runs and their source facts. A quoted run's maker accepts the local omission selection."""
    if not snapshot.spec.story:
        return
    if not snapshot.holds("story"):
        put(("unavailable",), lambda: [f"## My story — unavailable now ({snapshot.store_status.get('reason')})\n\n"
            + ("It stands in my journal as it was: memory_read reaches it once it answers." if unread(snapshot) else
               f"The old memory files are untouched: read_file(root='runtime_data', path='{LEGACY_FILE}').")], "unavailable")
        return
    told, pointers, accounts, pages, _standing = standing_story(snapshot)
    status = snapshot.legacy_blocks
    put(("story heading",), lambda: ["## My story", "", _STORY_INTRO, *tellings.order_lines(status)])
    shown, leads, quotes = (set(gone.get(step, ())) for step in ("F5", "F5l", "F7"))
    if accounts:
        put(("account heading",), lambda: ["", "### My account"])
        for entry in accounts:
            form = story_record_form(entry, (), leads)
            omit = tuple(ident for ident in gone.get("F7", ()) if ident.startswith(f"quote:{entry['id']}:"))  # only kept ones
            put(("account", id(entry), form, omit), lambda: account_run(entry, form, told, omit), "account", [entry], form)
    if pointers:
        retold_runs(pointers, set(gone.get("F3", ())), put)
    aggregate = [entry for entry in pages if entry['id'] in shown] if gone.get('F5a') else []
    # A selected form changes this entry alone, without regrouping unrelated entries or changing their headers.
    for entry in pages:
        form = story_record_form(entry, shown, leads)
        if aggregate and entry is aggregate[0]:
            name = tellings.counted(aggregate)
            put(("older", len(aggregate), id(entry), id(aggregate[-1]), name),
                lambda: ["", f"### My older {name}, by address", _story_line(aggregate)], "story_records", aggregate, "count")
        if not aggregate or form != "address":
            put(("story record", id(entry), form), lambda omit=quotes, quote_sink=None: story_record_lines(
                entry, form, omit, _page_lines, _page_short, quote_sink=quote_sink), "story_record", [entry], form, quotes=quotes)
        elif entry.get("quotes"):  # the count above names it; my human's words on it stay
            put(("story quotes", id(entry)), lambda omit=quotes: page_quote_lines(entry, omit, short=True),
                "story_quotes", [entry], "counted_record_quotes", quotes=quotes)
    put(("page status",), lambda: ["", _pages_line(status)], "story_status")
    if status.get("accounts"):
        put(("account status",), lambda: [accounts_line(status)], "account_status")
    retelling_status_runs(status, snapshot.fallback_refusals, put)


def _note_lines(notes: List[Dict[str, Any]]) -> List[str]:
    """Authored source bytes and their stamp only; the start allowance never changes a note's rendering."""
    return [f"note {note['id']} by {note['role']} on {note['date']}\n{_indented(note['text'])}" for note in notes]


def _note_pointer(note: Mapping[str, Any]) -> str:
    """A source-derived label, never a summary or a function of the start allowance; its signed corrections beside it."""
    words, corrections = _own_words(note)
    sentence = first_sentence(' '.join(words.split()))
    label = sentence + (" (record opening, no lead)" if "lead_rule" not in note else "")
    return (f"note {note['id']} by {note['role']} on {note['date']}: {label}; "
            f"memory_read(node_id='{note['id']}')") + ("\n" + _indented(corrections) if corrections else "")


def _notes_line(notes: List[Dict[str, Any]]) -> str:
    dates = sorted(note['date'] for note in notes)
    roles = ', '.join(sorted({note['role'] for note in notes}))
    return (f"{len(notes)} notes not yet sealed, {dates[0]} → {dates[-1]}, by {roles}; "
            f"ids: {', '.join(note['id'] for note in notes)} (memory_read(node_id=…))")


def _room_note_lines(notes: List[Dict[str, Any]], gone: Mapping[str, Any], part=_rendered, put=None) -> List[str]:
    """This room's unsealed notes; ``put``: each run goes through it instead (``_room_runs``), keyed by what it reads."""
    lines: List[str] = []
    put = put or (lambda _key, make, *how: lines.extend(part(make(), *how)))
    addressed = set(gone.get('F8', ()))
    members = [n for n, note in enumerate(notes) if note['id'] in addressed] if gone.get('F8a') else []
    aggregate = [notes[n] for n in members]
    for n, note in enumerate(notes):
        if aggregate and note is aggregate[0]:
            put(("note list", tuple(members)), lambda: [_notes_line(aggregate)], "notes", aggregate, "count")
        if note['id'] not in addressed:
            put(("note", n, "whole"), lambda: _note_lines([note]), "note", [note])
        elif not aggregate:
            put(("note", n, "label"), lambda: [_note_pointer(note)], "note", [note],
                "lead" if "lead_rule" in note else "opening")
    return lines


def _room_text(room: Mapping[str, Any], gone: Mapping[str, List[str]], part=_rendered, pages=None) -> str:
    """``## This room (<label> [chat_id=<id>]) — head <n>``: the room page, the words that started it, a project
    root's sealed rows of its human (``project_words``; folded by F7 into dated addresses), notes, two lanes, and last
    the standing facts that change with every row (so the room's earlier bytes stay a reusable prefix). The heading
    names the chat id its rows read in, which a ``row:`` address need not carry (``memory_view_work.row_reader``).
    ``pages``: where the record's closed pages end in it (``memory_view_parts.RoomLines``)."""
    lines = RoomLines(part, pages)
    _room_runs(room, gone, lines.put, lambda: len(lines.drawn))
    return lines.text()


def room_block_chars(snapshot: MemoryViewSnapshot, gone: Mapping[str, Tuple[str, ...]]) -> int:
    """``json_chars(_room_text(snapshot.room, gone))`` from its runs (``_room_runs``): each run's escaped characters and
    lines are taken once per key on this snapshot, and lines join by a newline, two escaped characters (the escape is
    per character). A new level so prices only the runs whose form it changed; delivery still draws the room whole."""
    from ouroboros.memory_view_work import snapshot_works

    runs, total = snapshot.__dict__.setdefault("_room_runs", {}), [0, 0]

    def put(key, make, *_how):
        if key not in runs:
            counted("view_pieces", key=(id(snapshot), ("room run", key)))
            drawn = make()
            runs[key] = sum(map(json_chars, drawn)), len(drawn)
        total[0], total[1] = total[0] + runs[key][0], total[1] + runs[key][1]
    _room_runs(snapshot.room, gone, put, lambda: total[1], snapshot_works(snapshot))
    return total[0] + 2 * (total[1] - 1)


def _room_runs(room: Mapping[str, Any], gone: Mapping[str, Any], put: Callable[..., None], drawn: Callable[[], int],
               works: Optional[List[Any]] = None) -> None:
    """The room block's runs of lines, in order, each through ``put(key, make, kind, sources, form)``: ``make()`` draws
    the run and ``key`` names it (its source by position in the captured room) with every fact of ``gone`` ``make``
    reads, so equal keys draw equal lines on one snapshot. ``drawn()``: the lines so far. ``works``: the room's works."""
    from ouroboros.owner_words import _FRAMES, _HEADINGS
    from ouroboros.memory_view_work import (task_line, task_gist_line, task_gists_before_work_lines, row_reader, taken_works, told_by_count,
                                            work_folds, work_line, works as works_of, works_by_address)

    works = works_of(room) if works is None else works
    retold, mine, owners, facts = (set(gone.get(step, ())) for step in ("F4", "F2", "F7", "F1"))
    people = owners | set(gone.get("F7p", ()))
    bare = {ident[5:] for ident in mine | people if ident.startswith("bare:")}
    mine |= {ident[5:] for ident in mine if ident.startswith("bare:")}
    people |= {ident[5:] for ident in people if ident.startswith("bare:")}
    put(("heading",), lambda: [f"## This room ({room_name(room)}) — head {room['head']}", *rows_legend(room)])
    for moved, heading in ((False, "### Retold before the update (helper retelling, not lived)"),
                           (True, "### Transferred memory (author and transfer named per record)")):
        if items := [item for item in room["legacy"] if item.get("transfer", False) is moved]:
            put(("legacy", moved), lambda: ["", heading])
            for n, item in enumerate(items):
                short = item["id"] in retold
                put(("legacy", moved, n, short), lambda: [_retold(item, short)], "room_record", [item],
                    "address" if short else "whole")
    if room["under_parts"]:
        put(("under",), lambda: ["", "### Pages under my parts" if all(i["part"] for i in room["under_parts"])
                                 else "### Pages of this room"])
        for n, item in enumerate(room["under_parts"]):
            form = room_record_form(item, retold)
            put(("under", n, form), lambda: [_retold(item, form != "whole")], "room_record", [item], form)
    if room.get("told"):
        put(("told",), lambda: ["", tellings.told_heading(room["told"])])
        for n, item in enumerate(room["told"]):
            put(("told", n), lambda: [told_here_line(item)], "told_records", [item], "count")
    if room["origins"]:
        put(("origins",), lambda: ["", "### Words that started this work (retention-proof)"])
        for n, item in enumerate(room["origins"]):
            put(("origins", n), lambda: [f"[{item['ts'] or 'time not recorded'}; owner; {display_text(item['ref'])}] "
                                         + _indented(item["text"]).lstrip(), *item.get("host_lines", ())],
                "origin", [item])  # the host's lines stand apart from the words
    if room.get("origin_gaps"):
        put(("origin gaps",), lambda: [f"[Host fact: {gap}]" for gap in room["origin_gaps"]])
    if room.get("project_words"):  # a project root: its human's rows that left the open conversation, whole and dated
        put(("project words",), lambda: ["", _HEADINGS["root"], _FRAMES["root"]])
        if told := told_by_count(room, gone):  # only a window that would else refuse the start
            put(("project words by count",), lambda: [
                f"{len(told)} messages by count, {_minute(told[0].get('ts') or '?')} → {_minute(told[-1].get('ts') or '?')}; memory_read(room_id='{room['room_id']}', "
                f"rows=true, from='{told[0]['address']}', to='{told[-1]['address']}')"], "project_words", told, "count")
        for index, item in enumerate(room["project_words"]):  # same blank-line join; a gap has no address
            if told and item.get("address") and not item.get("immune"):
                continue
            short = item.get("address") in people
            put(("project words", index, short), lambda: ([""] if index else []) + [item["short"] if short else item["line"]],
                "project_words", [item], "address" if short else "whole")
    if room["notes"]:
        put(("notes",), lambda: ["", "### My notes not yet sealed"])
        _room_note_lines(room["notes"], gone, put=put)
    aggregate = []  # the rows a range stands for: a range that holds none is none
    if room["lane1"]:
        work_rows, folds = work_folds(works, gone)
        addressed = mine | people | works_by_address(works, gone)
        aggregate = [item for item in room['lane1'] if item['address'] in addressed
                     and not item.get('immune')] if gone.get('F7a') else []
        omitted = work_rows.union(item['address'] for item in aggregate)
        folds = {at: fold for at, fold in folds.items() if not aggregate or fold[1] != "address"}
        description = "people and my replies" if folds else "verbatim: people and my replies"
        put(("open", description), lambda: ["", f"### Open conversation since {room['since']} ({description})"])
        if room.get("project_words") is not None:  # the root's frame over the open rows
            put(("frame",), lambda: [_FRAMES["root"]])
        if folds:
            put(("gists",), lambda: ["Completed work replies may stand as their gist. " + row_reader(room['room_id'])])
        for n, item in enumerate(room['lane1']):
            if aggregate and item is aggregate[0]:
                put(("rows", rows_span(aggregate)), lambda: [_rows_line(room, aggregate)], "room_rows", aggregate, "count")
            if item['address'] in folds:
                key, how, taken = folds[item['address']]
                put(("work", key, how), lambda: [work_line(taken, how == "address")], "work", [item],
                    "address" if how == "address" else "gist")
            if item['address'] not in omitted:
                pointer = item['address'] in bare or item['address'] in owners
                short = not item.get('immune') and (item['address'] in mine or item['address'] in people)
                what = 'my reply' if item['address'] in mine else 'words'
                put(("row", n, short and pointer, short and what),
                    lambda: [(_row_pointer if pointer else _row_opening)(item, what) if short else item['line']],
                    "room_row", [item], ("address" if pointer else "opening") if short else "whole")
    if room["lane2"]:
        early_at = [n for n, item in enumerate(room["lane2"]) if item["first"] in facts]
        early = [room["lane2"][n] for n in early_at]
        gists = [] if aggregate else task_gists_before_work_lines(room, gone, works)  # one another room shows names its reader
        folded = {key for key, _rows, _taken, form in taken_works(works, gone) if form != "address"}  # told by their own line
        an = "a row:… address" if room.get("rows_upto") is None else "a row"  # as its lines name one
        put(("tasks",), lambda: ["", f"### Task facts of this conversation (host; one line per task; {an} reads with "
                                 f"memory_read(room_id='{room['room_id']}', rows=true, from=<address>, to=<address>))"])
        if early:
            put(("early", tuple(early_at)), lambda: [_facts_line(room, early)], "task_facts", early, "count")
        for t in gists:  # a captured task row, alive with the snapshot that keeps the prices
            put(("gist", id(t)), lambda: [task_gist_line(t, room['room_id'])], "task_gist", [t], "gist")
        for n, item in enumerate(room["lane2"]):
            if item["first"] not in facts:
                short = item.get("task") in folded
                put(("task", n, short), lambda: [task_line(item, folded=short)], "task_fact", [item],
                    "without_gist" if short else "whole")
    if drawn() == 1 and not (room["facts"].get("gaps") or room["facts"].get("placement_incomplete")):
        put(("nothing",), lambda: ["", "Nothing open, retold or noted in this room."])
    put(("now",), lambda: ["", "### This room now", _facts_text(room["facts"])], "room_facts", [room["facts"]])
    if sealed := room.get("sealed_by"):
        put(("sealed",), lambda: [tellings.sealed_line(sealed, room["room_id"])], "sealed_by", sealed, "address")


def render_room(snapshot: MemoryViewSnapshot, level: FloorLevel = FULL_VIEW, *, floor_note: str = "", observe=None, part=_rendered,
                pages=None) -> str:
    """Block C's memory middle: a helper's owner words, late reviews, marks, this room, then my other conversations.
    ``part`` separates program data from selected forms; ``observe`` sees named pieces before join; ``floor_note`` closes the block.
    Before import completes, the room names the reason and a chronicle-free reader. ``pages``: ``placed_pages``."""
    counted("view_renders", key=("room", id(snapshot), level.addressed, floor_note))
    draw = (lambda key, make: observe(key, make())) if observe is not None else lambda _key, make: make()
    texts = _room_parts(snapshot, dict(level.addressed), draw, part=part, pages=(found := {} if pages is not None else None))
    return placed_pages(pages, found, texts, join_room_parts(texts, floor_note if snapshot.holds("marks") else ""))


def room_chars(snapshot: MemoryViewSnapshot, level: FloorLevel = FULL_VIEW, *, floor_note: str = "") -> int:
    """``json_chars(render_room(snapshot, level, floor_note=...))`` from the snapshot's pieces and the blank lines joining them."""
    sizes = snapshot.__dict__.setdefault("_room_sizes", {})
    key = tuple((step, ids) for step, ids in level.addressed if step in (*_ROOM_STEPS, 'F5w', 'F6w', 'F6g', 'F6a'))
    if key not in sizes:
        gone = dict(level.addressed)

        def price(piece, make):  # this room's block from its runs (``room_block_chars``), every other piece whole
            return snapshot.piece(piece, make, (lambda: room_block_chars(snapshot, gone)) if piece[0] == "room" else None)
        chars = [count for count in _room_parts(snapshot, gone, price) if count]
        sizes[key] = sum(chars) + 4 * max(0, len(chars) - 1), bool(chars)
    total, present = sizes[key]
    if floor_note and snapshot.holds("marks"):
        total += json_chars(floor_note) + (4 if present else 0)
    return total  # Only numeric prices are cached, never candidate texts.


_ROOM_STEPS = ("F1", "F2", "F4", "F7", "F7p", "F7a", "F8", "F8a")  # the steps ``_room_text`` reads


def _room_parts(snapshot: MemoryViewSnapshot, gone: Mapping[str, Tuple[str, ...]],
                piece: Callable[[Any, Callable[[], str]], Any], part=_rendered, pages=None) -> List[Any]:
    """The block's parts before the floor note, in order and joined by a blank line, each through ``piece``: its
    price (``snapshot.piece``) or its text. ``pages``: ``_room_text``'s, and the room's place among the parts (``at``)."""
    from ouroboros import memory_view_conversations as conversations

    parts = [piece(("owner_words",), lambda: snapshot.owner_words)]
    if gap := snapshot.store_status.get("room_gap"):
        parts.append(piece(("room_gap",), lambda: f"[Host fact: {_GAP_WORDS.get(gap, gap)}. "
                           "Rows may be misplaced and entire rooms may be missing from this view.]"))
    room = snapshot.room if snapshot.spec.draws_room else None
    if room and not snapshot.holds("room"):
        parts.append(piece(("inactive_room",), lambda: (
            f"## This room ({room_name(room)})\n\nOpen conversation unavailable {'now' if unread(snapshot) else 'until my memory is activated'} "
            f"({snapshot.store_status.get('reason')}); read it: chat_history(count=100) — every room, newest first.")))
    if not snapshot.holds("marks"):
        return parts
    # A snapshot persisted before other rooms' late reviews left this view (a pointer entry: ``own_room`` False, no
    # words) is re-rendered after an update (``context_fit``); such an entry draws nothing.
    late = [mark for mark in snapshot.marks if mark.get("late_review") and mark["late_review"].get("own_room") is not False]
    ordinary = [mark for mark in snapshot.marks if not mark.get("late_review")]
    if late:
        parts.append(piece(("late_reviews",), lambda: _late_reviews_text(late, snapshot.spec.role, part=part)))
    if ordinary:
        parts.append(piece(("marks",), lambda: _marks_text(ordinary, part=part)))
    if told := gone.get("F5w"):
        dropped = tuple(ident for ident in gone.get("F7", ()) if ident.startswith("quote:"))
        parts.append(piece(("beside", told, dropped), lambda: beside_text(snapshot, told, dropped, _page_lines, part)))
    if room and snapshot.holds("room"):
        parts.append(piece(("room", tuple((step, gone.get(step, ())) for step in _ROOM_STEPS)),
                           lambda: _room_text(room, gone, part=part, pages=pages)))
        if pages is not None:
            pages["at"] = len(parts) - 1
    if snapshot.spec.other_conversations and snapshot.conversations:
        parts.extend(conversations.pieces(list(snapshot.conversations), gone, piece,
                     index=conversations.source_index(snapshot), part=None if part is _rendered else part))
    return parts


# --- the role line ----------------------------------------------------------------------------------

def working_sources_line(spec: ViewSpec, snapshot: Optional[MemoryViewSnapshot] = None, *, governed: bool = True) -> str:
    """A helper's ``## Working sources`` section, listed from the same spec that drew its view.

    The list cannot disagree with the view: every loaded item is a field of ``spec``, and what a field leaves out is named
    as not loaded, with the readers that reach it. What the view could not read (an import that has not ended, a failed
    read) is named as not loaded with the reason, and so are the governing texts where one is missing (``governed``).
    """
    room = snapshot.room if snapshot is not None and isinstance(snapshot.room, dict) else {}
    where = str(room.get("label") or (f"chat {spec.room_id}" if spec.room_id is not None else ""))
    loaded = [*(["the Constitution and system prompt"] if governed else []), "the body map", "your identity"]
    missing, memory = [] if governed else ["the Constitution or the system prompt, as its place above says"], []
    if spec.story:
        memory.append(("story", "the top level of your story"))
    else:
        missing.append("the top level of your story")
    if spec.room_id is not None and spec.room_page:
        memory.append(("room", f"the page of your parent's room {where}"))
    if spec.room_id is not None and spec.room_lanes:
        memory.append(("room", f"the open conversation of {where}"))
    else:
        missing.append("raw conversations")
    if spec.room_id is not None and spec.origin_words and (snapshot is None or room.get("origins") != []):
        memory.append(("room", "the words that started that work"))
    if spec.marks != "none":
        memory.append(("marks", "the memory marks of that room and global ones" if spec.marks == "room_and_global" else "all memory marks"))
    if spec.other_conversations:
        memory.append(("conversations", "my other conversations"))
    else:
        missing.append("other conversations")
    loaded += [name for part, name in memory if snapshot is None or snapshot.holds(part)]
    if unheld := [name for _part, name in memory if name not in loaded]:
        why = "it could not be read at this start" if unread(snapshot) else "my memory is not activated yet"
        missing.append(f"{', '.join(unheld)} ({why}: {snapshot.store_status.get('reason')})")
    loaded.append("knowledge (overview, index, project journal and workpad)" if spec.knowledge
                  else "the knowledge outline (every note by address and title)")  # context.helper_navigation_sections
    if not spec.knowledge:  # the whole index rides the first accepted delegation's result (delegation_knowledge_index)
        missing.append("the overview, the whole knowledge index (it arrives with your first delegation), the project journal and workpad")
    if spec.owner_words and (snapshot is None or snapshot.owner_words):  # named only when the block was drawn
        loaded.append("my human's words for this work; my human's later words reach you at your next round")
    missing += ["the global scratchpad", "earlier task reports"]
    return ("## Working sources\n\n"
            f"Loaded above: {', '.join(loaded)}; your own recent process is loaded below. "
            f"Not loaded: {', '.join(missing)}; memory_read, chat_history, knowledge_list, knowledge_read, "
            "journal_read, workpad_read and get_task_result reach them, as they reach your parent.\n" + CHILD_ROLE_TEXT)
