"""What of my memory is still open and what is folded: one computation for every reader.

The memory view and the memory writers read these facts here and never compute
them a second time:

- An **open row** of a room is a chat row of that room after the legacy frontier
  (``chronicle_import.legacy_frontier``) that no acting page seals
  (``ChronicleStore.sealed_row_refs``). Under an ``unknown`` frontier the boundary
  is the chain end observed at activation. One row can be open in two rooms (the
  owner message that started a Project stays in Main too).
- A **legacy unit** is one ``legacy`` record (one block's section for one room, an
  import gap or the flat file) or a journal ``gap``. Its rows are its positional
  ``raw_range`` within its room. It is **folded** when it is a member of an acting
  part, when an acting telling holds it (a withdrawn telling lets go and it is open again),
  or when it has rows and every one of them is sealed. A unit without rows (an
  unknown range, a gap, the mixed pseudo-room ``legacy``, a room with no row in its
  block) folds only through a part or a telling: an empty set is never "all covered". A journal
  ``gap`` (a torn line of the chronicle itself) is not a member the store folds, so it
  stays a pointer: readable and correctable, never folded.
- A **period** (a block of the old memory) is folded when every unit of it is.
- A **story record's period and place** (``record_period``) are read from its room's own rows:
  a page's covers, a retold record's rows (without rows, its block's recorded period, or a
  transfer's period its source states; each labelled), a part's union over its members, an
  account's union over its sources (several rooms: their rows' span, which is not every event
  between and seals no row). The aggregate a part records is historical and not shown.
- A **stored moment** prints in one form (``minute``, a period as ``period_text``): UTC minutes with Z for zoned ISO dates, naive minutes as written.
  Older Python reads the same dates as CPython 3.12; the stored value stays whole.
- **Who wrote a record and how a transfer came** are printed in one form by every reader
  (``record_byline``, ``transfer_words``): a claim the record carries, never a confirmed identity;
  the words a transfer brought appear only ``quoted``, as data that never starts a line.
- The **standing facts** every reader prints are counted here once: the story's pages and parts
  (``story_counts``) and one room's open rows by lane, their size and times, its unsealed notes,
  its pages and the last row they cover (``room_facts``).
- An **open segment** is the oldest run of a room's open rows (after the frontier, or within
  one legacy unit's range) with no sealed row inside: what one page may seal without being
  refused ``already_sealed``. The sealed set is taken away before the choice.
- A **shortage** is the view's floor fact in a task's trace (``VIEW_TRACE_KEY``) read as a
  writer's cue: open rows of a room shown only by address, or old narrative shown only by
  pointer because the window could not hold it.
- The **journal changes** since an accepted wake are the records written after its accepted
  sequence, one line of text each with the exact read of the record and of its target.

Rows are addressed in ``state/dialog.sqlite`` by the legacy frontier's durable
stream position. A room query selects only that room's indexed candidates and
then applies current membership, so a later binding still moves earlier rows.
Whole-mind inventory reads the facts of every row after the frontier stored
beside the chronicle (``_tail``) plus the rows appended since; membership and
seals are applied at read. No reader walks JSONL or keeps a process-local copy.

Nothing here publishes a record or calls a model.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import re
import unicodedata
from contextlib import nullcontext
from dataclasses import dataclass
from itertools import islice, pairwise
from typing import AbstractSet, Any, Callable, Dict, FrozenSet, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Tuple

from ouroboros import chat_chain
from ouroboros.recorded_text import sha256_recorded
from ouroboros.chronicle_heads import fill_heads, tail_status
from ouroboros.chronicle_import import legacy_frontier
from ouroboros.chronicle_pages import FactPage, TASK_KEYS, ViewReadPlan
from ouroboros.chronicle_store import ChronicleStore, capture, capture_memo, draft_signer, source_time_span
from ouroboros.context_timing import counted, timed_section
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.dialogue_provenance import (agent_note_text, declared_author, in_reading_order, place_message_facts,
                                           recorded_person, rooms_read_by_time, row_class, row_provenance)
from ouroboros.host_notice import project_notice_skill

# The key of the memory view's last-capture fact in a task's ``llm_trace``.
VIEW_TRACE_KEY = "memory_view"

# Row facts for membership, attribution and host finality, including the host's room stamps. Preserve inputs
# to ``room_membership.row_rooms``, never its answer: bindings can change. Text and bulky payloads stay in the
# chain, read by address; ``row_meta`` keeps a secret request's attribution and a transport's selected facts.
_META_FIELDS = ("chat_id", "ts", "type", "kind",  # ``kind``: the display stamp (``stamped_room_echo``)
                "logical_room_chat_id", "schedule_report_only",
                "direction", "role", "card_row", "task_id", "parent_task_id", "root_task_id",
                "client_message_id", "subagent_task_id", "delegation_role", "subagent_role", "initiator",
                "summary_kind", "sender_label", "username", "author", "source", "transport",
                "declared_author",  # an agent's note keeps its recorded author: never the owner's words (#3873)
                "status", "outcome", "outcome_phase", "reason_code", "outcome_final", "outcome_authority",
                "result_ref", "presence", "presence_provenance", "host_fact", "historical_import", "source_order", "terminal_origin",
                "wake_summary",  # a finished root's closing sentence: how my other conversations know that turn
                "fold_read",  # and that its sentence stands for what it read there (``finish_task(fold_read=true)``)
                "read_spans",  # what that work was shown whole of its room: what its acts there count as read
                "wake_summary_own")  # that its finishing attempt staged that sentence (``task_finalization``)
# ``telegram_room_chat_id`` keeps the room the host decided for the bundled bridge's incoming Reply.
_REPLY_FIELDS = ("address", "chat_id", "task_id", "role", "target_home", "room_verified", "unresolved", "telegram_room_chat_id", "work_task_id")
# What a row's ``transport`` keeps: its scalars, which ``dialogue_provenance.place_row_facts`` spreads as the row's
# place facts (``place_activity`` reads the event, place and conversation keys) and which name its provider, account,
# conversation and thread (``dialogue_provenance``, ``RoomLabelResolver.label``), so a row that came over a transport
# still says so (``_with_transport``, the view's room label); of a nested value, only the keys named here, each whole.
# The provider's thread copy (``conversation.thread_history``, its lookups, topic and purpose), the delivered
# message's details and the event's identity stay in the dialogue row, read by address: on the owner's install they
# were four fifths of the stored tail. Of ``conversation`` only its name and audience scalars stay (about 70 bytes).
_TRANSPORT_NESTED = {
    "actor": ("display_name", "username", "platform_actor_id", "id",  # who spoke (``dialogue_speaker``)
              "kind",  # who made a wordless reaction (``row_author``)
              "authenticated", "is_bot", "origin"),  # author facts (``places.owner_confirmed_row``, ``row_author``)
    "identity": ("sends_as",),  # the account I send as (``_place_speaker``)
    "delivery": ("state",  # ``dialogue_provenance``, ``reaction_note``, the view's typed fact, ``place_activity``
                 "presence_provenance"),  # an older receipt's place facts (``place_row_facts``)
    "message": ("reaction",  # the typed reaction (``reaction_fact``): its words, or a row that is that act alone
                "message_id", "id", "ts",  # provider identity, as a thread snapshot names it (``memory_reading``)
                "forward_origin"),  # word authorship (``places.owner_author``)
    "origin": ("kind", "task_id"),  # the work that sent my delivered message (``memory_view``'s own-row head)
    "conversation": ("title", "name", "full_name", "username", "topic_id",  # its own name (``RoomLabelResolver``)
                     "chat_type", "channel_type", "is_im", "is_mpim", "is_private", "visibility",  # who reads it
                     "workspace_name"),
}
# The version of what is stored of a row: raise it with any change of what ``row_meta`` or ``terminal_status`` answers for a
# row an earlier body may have stored. A prefix of another version is another source, read live by every start until the job
# ``memory_tail`` refills it: ten minutes of first answers on a long-lived install, so a fact joins only if something must
# know it before the row is read (author, room, lane, repeat, terminal). What a shown row alone says comes from the row itself.
# A missing key reads as "no", never as "unknown": no reader takes another version's facts (#6340; the stored-facts golden).
_META_VERSION = 18

Entry = Tuple[Dict[str, Any], Dict[str, Any], int]


# --- rows and rooms ----------------------------------------------------------------------------

def row_meta(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A chat row without its text: the fields room membership and attribution read.

    ``text_chars`` is the text's length; an inbound row also carries ``text_sha256``
    and ``source_keys`` (its owner-message identities, the keys a Project binding's
    ``source_ref`` matches), so membership needs no text.
    """
    meta = {key: row[key] for key in _META_FIELDS if key in row}
    if isinstance(meta.get("transport"), Mapping):
        meta["transport"] = _transport_facts(meta["transport"])
    # An agent's note is compared and sized by its literal body as program data (the one projection every reader
    # shares, ``agent_note_text``), never the neutral receipt fact its ``text`` keeps for older readers.
    # A tail cached by an older kernel can still count a Project notice's receipt in metadata-only totals;
    # the model view prices every shown program body from its original row (``memory_view._spoken``).
    note = declared_author(row) or project_notice_skill(row)
    words = agent_note_text(row) if note else str(row.get("text") or "")
    meta["text_chars"] = len(words)
    if row.get("wake_silent") is True:
        from ouroboros.task_finalization import quiet_finish

        # Canonical terminal projections already carry the verdict before they drop delivery fields.
        meta["quiet_finish"] = (row["quiet_effective"] is True if "quiet_effective" in row else quiet_finish(dict(row)))
    if row.get("wake_summary"):  # the attempt whose finish that gist row records (``memory_view_work.gists``)
        from ouroboros.project_completion_facts import recorded_attempt
        if (attempt := recorded_attempt({"task_id": row.get("task_id"), "terminal_time": row.get("terminal_time")})) is not None:
            meta["finish_attempt"] = attempt
    if row.get("type") == "project_closure" and row.get("delivery_id"):  # the closing page that names it links it
        meta["delivery_id"] = str(row["delivery_id"])  # (``memory_sealing.closure_notices``)
    quiz = row.get("quiz") if isinstance(row.get("quiz"), dict) else {}
    if isinstance(contact := row.get("presence_contact") or quiz.get("presence_contact"), dict):
        meta["presence_contact"] = dict(contact)  # ``presence_owner_contact.private_main_row`` reads it
    if quiz.get("secret_request") and isinstance(outcome := quiz.get("secret_outcome"), dict):
        # ``row_author``'s fact: a secret request's form outcome is the host's, never the owner's words.
        meta["quiz"] = {"secret_request": {"plugin_name": str(quiz["secret_request"].get("plugin_name") or "")},
                        "secret_outcome": {key: outcome[key] for key in ("event", "pluginName", "fields") if key in outcome}}
    elif row.get("type") == "quiz_closed" and quiz.get("closed_actor") in ("owner", "model"):
        meta["quiz"] = {"closed_actor": quiz["closed_actor"]}
    # ``dialogue_provenance`` and ``memory_row_header`` say these from the facts alone, as from the whole row.
    if isinstance(surface := row.get("client_surface"), dict) and surface.get("channel") == "api_command":
        meta["client_surface"] = {"channel": "api_command"}
    if isinstance(first := row.get("version_of"), dict) and first.get("address"):
        meta["version_of"] = {"address": first["address"]}
    if isinstance(ref := row.get("reply_to"), dict):  # ``room_membership.reply_target_room`` reads these, a
        meta["reply_to"] = {key: ref[key] for key in _REPLY_FIELDS if key in ref}  # saved target by its address
    if str(row.get("direction") or "") == "in" or row.get("type") == "quiz_answer":
        from ouroboros.project_dialogue import _entry_source_identities, _text_sha256  # D15->D17 is lazy-only

        if row.get("direction") == "in":
            meta["text_sha256"] = _text_sha256(words)
            if facts := row_provenance(row) == "place" and place_message_facts(row):  # same words, different forwards/files: no repeat
                meta["message_facts_sha256"] = sha256_recorded(facts)
        if not note and (keys := _entry_source_identities(row)):  # a program's note is never an owner source
            meta["source_keys"] = tuple(sorted(keys))
    return meta


def _transport_facts(transport: Mapping[str, Any]) -> Dict[str, Any]:
    """A row's transport as its readers read it: its scalars, and of a nested value the keys ``_TRANSPORT_NESTED``
    names (a nested value that keeps none is left out, as a reader reads it absent)."""
    facts: Dict[str, Any] = {}
    for key, value in transport.items():
        if not isinstance(value, (Mapping, list)):
            facts[key] = value
        elif isinstance(value, Mapping) and (kept := {sub: value[sub] for sub in _TRANSPORT_NESTED.get(key, ())
                                                       if sub in value}):
            facts[key] = kept
    return facts


class MembershipFacts(NamedTuple):
    """The registry facts room membership reads, taken once per call; ``rooms`` is the room rule over the same
    ``bindings`` snapshot. The first three are compared as they are (``legacy_units``), never through a digest."""
    project_chat_ids: FrozenSet[int] | None  # None only in the checked recall projection, when the read failed
    bindings: Dict[str, int]
    projects_by_source_key: Dict[Tuple[Any, ...], FrozenSet[int]]
    rooms: Any


def membership_facts(root: Any) -> MembershipFacts:
    """Reserved Project rooms, task bindings and the bound owner messages, as ``iter_room_rows`` reads them;
    every reader of one capture (``chronicle_store.capture``) takes the same facts."""
    return capture_memo(root, "membership", lambda: _membership_facts(root))


def _membership_facts(root: Any) -> MembershipFacts:
    from ouroboros.project_dialogue import _source_ref_identity, physical_origin_refs  # D15->D17 is lazy-only
    from ouroboros.projects_registry import all_task_bindings, list_reserved_projects, RoomResolver

    projects = frozenset(int(project["chat_id"]) for project in list_reserved_projects(root))
    by_key: Dict[Tuple[Any, ...], set] = {}
    bound, rooms = [], RoomResolver(root)
    for binding in rooms.bindings.values():
        try:
            chat = int(binding.get("project_chat_id") or 0) if isinstance(binding, dict) else None
        except (TypeError, ValueError):
            continue
        if chat in projects:
            bound.append((chat, binding))
    # Every older partial address of the snapshot resolves in one read, never one lookup per binding.
    for (chat, _binding), ref in zip(bound, physical_origin_refs(root, [binding for _chat, binding in bound])):
        key = _source_ref_identity(ref) if ref else None
        if key is not None:
            by_key.setdefault(key, set()).add(chat)
    facts = MembershipFacts(projects, all_task_bindings(root, rooms.bindings),
                            {key: frozenset(chats) for key, chats in by_key.items()}, rooms)
    if proof := capture_memo(root, "membership_proof", lambda: None):
        proof.enter_context(facts.rooms.defer_answers())
    return facts


def rooms_of_row(meta: Mapping[str, Any], facts: MembershipFacts, *, on_unreadable=None) -> FrozenSet[str]:
    """Every room ``room_membership.row_rooms`` puts this row in, as room ids, plus the Projects
    whose binding names it as their origin owner message (it also stays where it was written)."""
    from ouroboros.room_membership import binding_origin_allowed, row_rooms  # D15->D17 is lazy-only

    chat = chat_chain._row_chat_id(meta)
    rooms = set(row_rooms(chat, meta, facts.project_chat_ids, facts.rooms, on_unreadable=on_unreadable))
    if facts.projects_by_source_key and binding_origin_allowed(chat, meta):
        for key in meta.get("source_keys") or ():
            rooms.update(facts.projects_by_source_key.get(tuple(key), ()))
    return frozenset(str(room) for room in rooms)


# --- the open-row projection --------------------------------------------------------------------

class Tail(NamedTuple):
    """Every chat row after the legacy frontier, ``(pos, address, row_meta, terminal_status)`` in append order;
    ``complete`` is False while the stored facts are not complete for this dialogue store (rows read live)."""
    rows: List[Tuple[int, Dict[str, Any], Dict[str, Any], Optional[str]]]
    complete: bool


def terminal_status(row: Mapping[str, Any]) -> Optional[str]:
    """A task's typed terminal row (a host summary or its final report): its status, ``""`` unrecorded; else None."""
    host = row.get("type") in ("task_summary", "project_completion_summary")
    final = row.get("direction") == "out" and not row.get("is_progress") and (
        row.get("terminal_origin") and row.get("delegation_role") != "subagent"  # a helper's names only its words' author
        or row.get("task_terminal_status") or row.get("task_phase") == "finalizing")
    return str(row.get("status") or row.get("task_terminal_status") or "") if host or final else None


def _tail_source(root: Any, frontier: Mapping[str, Any]) -> Dict[str, Any]:
    """The dialogue file after the frontier, with its text-revision generation.

    Appends preserve the prefix; a corrected earlier row changes its content address
    without moving the tail anchor, so the stored facts must be projected again.
    """
    from ouroboros import dialogue_store as ds
    from ouroboros.store import file_identity

    return {"store": list(file_identity(ds.path(root)) or ()), "frontier": int(frontier["pos"]),
            "text_revision": int(ds.meta(root, "chat_text_revision") or 0), "meta": _META_VERSION}


def _projected(entries: Iterable[Any], start: int) -> Iterator[List[Any]]:
    """Rows read now (``chat_chain.iter_stream``), each as read: ``[pos, seq, row_sha256, legacy, meta, terminal]``."""
    return ([pos, entry.seq, chat_chain.source_row_id(entry.row), None if legacy is None else list(legacy),
             row_meta(entry.row), terminal_status(entry.row)] for entry, legacy, pos in entries if pos >= start)


def _entry(fact: List[Any]) -> Tuple[int, Dict[str, Any], Dict[str, Any], Optional[str]]:
    """``(pos, address, meta, terminal)`` of a stored or just projected row: the address its live read gives. The
    fact is read, never written: its meta is shared with a capture's stored tail and every reader of the tail."""
    pos, seq, sha, legacy, meta, terminal = fact
    if "source_keys" in meta:  # stored as JSON lists; ``row_meta`` gives tuples (on a copy)
        meta = {**meta, "source_keys": tuple(tuple(key) for key in meta["source_keys"])}
    return pos, chat_chain.address_at(meta, seq, legacy, sha=sha), meta, terminal


def tail_read_plan(seal_room=None, *, legacy_seals=False, heads=False) -> ViewReadPlan:
    """A capture that reads the current tail's metadata does not fetch a superseded projection."""
    return ViewReadPlan(_META_VERSION, seal_room, legacy_seals, heads)


def view_capture_args(spec, *, heads=False, name_alone="") -> dict:
    """Keep record scope whole. A helper without other conversations reads its own seals (not of a room it holds by
    ``name_alone``) and exact legacy units. ``heads``: a view of every room may group its rows by ``chronicle_heads``."""
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES

    tail = ("all" if spec.other_conversations else
            "terminal" if spec.story or spec.room_id is not None and (spec.room_page or spec.room_lanes) else "none")
    narrow = spec.room_id is not None and not spec.other_conversations and spec.role in DELEGATED_FOCUS_ROLES
    seal_room = ("" if name_alone else str(spec.room_id)) if narrow else None
    plan = tail_read_plan(seal_room, legacy_seals=(spec.story or spec.room_page), heads=heads and tail == "all")
    return {"tail": tail, "view_plan": plan, "compact_pages": True}


def _anchored(root: Any, state: Mapping[str, Any]) -> bool:
    """Whether the stored prefix's last row is still the dialogue store's row at its coordinate."""
    from ouroboros import dialogue_store as ds

    anchor = state.get("anchor")
    row = ds.row_at(root, "chat", anchor[0]) if anchor else None
    return anchor is None or (row is not None and chat_chain.source_row_id(row.row) == anchor[1])


def _tail(store: ChronicleStore, frontier: Mapping[str, Any]) -> Tail:
    """Every chat row after the frontier, read once per capture: the facts stored beside the chronicle
    (``ChronicleStore.tail_facts``) when the source and its last row (anchor) still match, then any live suffix.
    Missing or incompatible facts come from the dialogue; ``memory_tail`` (``fill_tail``) refills them.
    An ordinary reader can extend a complete prefix; a passive capture or an unfinished fill writes nothing."""
    return capture_memo(store.data_root, "tail", lambda: _read_tail(store, frontier))


@timed_section("memory_view.tail")
def _read_tail(store: ChronicleStore, frontier: Mapping[str, Any], *, terminal_only: bool = False,
               tasks=None, after_pos=None) -> Tail:
    """``_tail``'s read; ``terminal_only`` keeps the rows with a terminal status (the stored ones read alone). The rows
    read live are projected as the dialogue gives them, a page at a time: only an extension holds their facts whole."""
    state, prefix, gap = _tail_input(store, frontier, terminal_only=terminal_only, tasks=tasks, after_pos=after_pos)
    rows = [_entry(fact) for source in (prefix, gap) for fact in source
            if _wanted(fact, terminal_only, tasks, after_pos)]
    counted("rows_read", 0 if terminal_only else len(rows))
    if state is not None:
        counted("rows_new", 0 if terminal_only else len(rows) - sum(page.count for page in prefix.pages))
    return Tail(rows, bool(state and state.get("complete")))


class _TailPrefix(NamedTuple):
    pages: list[FactPage]
    terminal_only: bool

    def __iter__(self):
        return (fact for page in self.pages for fact in (page.terminals() if self.terminal_only else page.rows()))


def _wanted(fact, terminal_only, tasks, after_pos):
    return ((not terminal_only or fact[5] is not None) and (after_pos is None or fact[0] > after_pos)
            and (tasks is None or str(fact[4].get("task_id") or "") in tasks))


def _tail_edge(root, frontier):
    from ouroboros import dialogue_store as ds

    return _tail_source(root, frontier), ds.stream_end(root, "chat")


_WRITER_PROBE_BATCH = 200  # one indexed dialogue page; do not rebuild a larger writer set for every page


def _terminal_stream(root, lower, upper, tasks, *, covered_from=None):
    from ouroboros import dialogue_store as ds

    # Pos is an ordinal, not a coordinate. Keep the import check before relying on the index or an empty suffix.
    ds.require_imported(root, "chat", lower=lower if covered_from is None else covered_from, upper=upper)
    if lower >= upper or not tasks:
        return ()
    if len(tasks) <= _WRITER_PROBE_BATCH and all(not tid.startswith(("[", "{")) for tid in tasks):
        rows = ds.iter_probes(root, "chat", (("task_id", task) for task in tasks), lower=lower, upper=upper,
                              batch=_WRITER_PROBE_BATCH)
    else:  # dense writer sets, or legacy IDs the scalar dialogue index cannot represent
        rows = ds.iter_rows(root, "chat", lower=lower, upper=upper)
    return chat_chain.paged_rows(root, rows, lambda entry: terminal_status(entry.row) is not None
                                 and str(entry.row.get("task_id") or "") in tasks)


def _tail_input(store, frontier, *, terminal_only=False, tasks=None, after_pos=None):
    """A matching captured prefix plus one live range; only a full suffix may advance the stored tail."""
    from ouroboros.dialogue_positions import position_window

    root = store.data_root
    source, end = capture_memo(root, "tail_edge", lambda: _tail_edge(root, frontier))
    start = source["frontier"]
    held = store.tail_fact_pages(source, terminal_only=terminal_only, after_pos=after_pos)
    writers_only = terminal_only and tasks is not None
    if held is not None and held[0]["upper"] <= end:
        state, stored = held
        anchor = state.get("anchor")
        lower = anchor[0] if anchor else state["upper"]
        extend = state.get("complete") and end > state["upper"] and not store._passive_capture()
        if writers_only and not extend:
            if _anchored(root, state):
                # The pinned upper is the end of the coordinate prefix, not the highest ordinal's coordinate.
                gap = _terminal_stream(root, state["upper"], end, tasks, covered_from=lower)
                return state, _TailPrefix(stored, terminal_only), _projected(gap, start)
        else:
            live = chat_chain.iter_stream(root, lower=lower, upper=end)
            first = next(live, (None,))[0] if anchor else None
            if anchor is None or (first is not None and [first.seq, chat_chain.source_row_id(first.row)] == anchor):
                gap = _projected(live, start)
                if extend:
                    gap = list(gap)
                    store.extend_tail(state, gap, {**state, "upper": end, "anchor": gap[-1][1:3] if gap else anchor})
                return state, _TailPrefix(stored, terminal_only), gap
    lower, _ = position_window(root, start, upper=end)
    live = (_terminal_stream(root, lower, end, tasks) if writers_only else chat_chain.iter_stream(root, lower=lower, upper=end))
    return None, _TailPrefix([], terminal_only), _projected(live, start)


class _ViewTail(NamedTuple):
    pages: list[FactPage]
    complete: bool


@timed_section("memory_view.tail")
def _view_tail(store, frontier):
    """Freeze the view's suffix once so story terminals, grouping and a Reply retry use the very same facts."""
    state, prefix, gap = _tail_input(store, frontier)
    stored, pages = sum(page.count for page in prefix.pages), list(prefix.pages)
    source = iter(gap)
    chunk = list(islice(source, _FILL_ROWS))
    while chunk:
        later = list(islice(source, _FILL_ROWS))
        pages.append(FactPage.from_facts(chunk, pack=bool(later)))
        chunk = later
    count = sum(page.count for page in pages)
    counted("rows_read", count)
    if state is not None:
        counted("rows_new", count - stored)
    return _ViewTail(pages, bool(state and state.get("complete")))


_FILL_ROWS = 2_000  # rows per index transaction: bounds one publication-lock hold, so publishers interleave


def tail_owed(root: Any) -> bool:
    """The active chronicle owes a tail if its source or anchor changed, or its prefix is unfinished.
    A complete tail can still owe ordinary heads. The due check needs only state and the anchor row."""
    store = ChronicleStore(root)
    frontier = _active_frontier(store)
    if frontier is None:
        return False
    state, heads_due = tail_status(store)
    return not (isinstance(state, dict) and state.get("complete")
                and state.get("source") == _tail_source(root, frontier) and _anchored(root, state)
                and not heads_due)


def fill_tail(root: Any, should_stop: Callable[[], bool]) -> Dict[str, Any]:
    """The ``memory_tail`` job builds or resumes the tail after the legacy frontier, ``_FILL_ROWS`` per transaction.
    Finish any heads that tail still owes. Count facts and heads committed this run; an interactive turn never pays it."""
    from ouroboros import dialogue_store as ds
    from ouroboros.dialogue_positions import position_window
    from ouroboros.store import StoreMigrating

    store = ChronicleStore(root)
    frontier = _active_frontier(store)
    if frontier is None:
        return {"state": "done", "items": 0}
    try:
        source, end, state = _tail_source(root, frontier), ds.stream_end(root, "chat"), store.tail_state()
        resume = isinstance(state, dict) and state.get("source") == source and _anchored(root, state)
        if resume and state.get("complete"):
            return fill_heads(store, state, should_stop)  # the heads an older writer's rows lack, if any
        anchor = state.get("anchor") if resume else None
        first = source["frontier"]
        start = (anchor[0] if anchor else state["upper"]) if resume else position_window(root, first, upper=end)[0]
        skip = start if anchor else None  # the stored prefix's last row, read again, stored once
        expected, replace, chunk, items = state, not resume, [], 0
        for read in chat_chain.iter_stream(root, lower=start, upper=end):
            if read[0].seq == skip or read[2] < first:
                continue
            chunk.append(read)
            if len(chunk) == _FILL_ROWS:
                rows = list(_projected(chunk, first))
                anchor, new = rows[-1][1:3], {"source": source, "upper": chunk[-1][0].end, "complete": False}
                if not store.extend_tail(expected, rows, {**new, "anchor": anchor}, replace=replace, wait_sec=10):
                    return {"state": "pending", "items": items}
                expected, replace, chunk, items = {**new, "anchor": anchor}, False, [], items + len(rows)
                if should_stop():
                    return {"state": "pending", "items": items}
        rows = list(_projected(chunk, first))
        done = {"source": source, "upper": end, "anchor": rows[-1][1:3] if rows else anchor, "complete": True}
        if not store.extend_tail(expected, rows, done, replace=replace, wait_sec=10):
            return {"state": "pending", "items": items}
        items += len(rows)
        if should_stop():
            return {"state": "pending" if tail_owed(root) else "done", "items": items}
        report = fill_heads(store, done, should_stop)
        return {**report, "items": items + report["items"]}
    except StoreMigrating:  # positions settle with the archive import: the job before this one
        return {"state": "pending", "items": 0}


def _projection_rows(store: ChronicleStore, frontier: Mapping[str, Any]) -> List[Entry]:
    return [(address, meta, pos) for pos, address, meta, _terminal in _tail(store, frontier).rows]


def terminal_rows(root: Any, *, tasks=None, after_pos=None, store=None) -> List[Tuple[Dict[str, Any], Dict[str, Any], int, str]]:
    """``(address, row_meta, pos, status)`` of the requested terminal rows, in dialogue coordinate order."""
    store = store or ChronicleStore(root)
    if (frontier := _active_frontier(store)) is None:
        return []
    snapshot = store._pinned()
    memo = snapshot.memo if snapshot is not None else {}
    whole = memo.get("tail_scope") == "all"
    if memo.get("view_tail") and (whole or "view_pages" in memo):
        tail = _view_tail_once(store, frontier)
        return [(address, meta, pos, status) for pos, address, meta, status in (
            _entry(fact) for page in tail.pages for fact in page.terminals() if _wanted(fact, True, tasks, after_pos))]
    if whole:
        tail = _tail(store, frontier)
    elif memo.get("view_tail") or snapshot is None:
        key = ("terminal_tail", frozenset(tasks) if tasks is not None else None, after_pos)
        tail = capture_memo(root, key, lambda: _read_tail(store, frontier, terminal_only=True, tasks=tasks, after_pos=after_pos))
    else:
        tail = capture_memo(root, "terminal_tail", lambda: _read_tail(store, frontier, terminal_only=True))
    return [(address, meta, pos, terminal) for pos, address, meta, terminal in tail.rows if terminal is not None
            and (after_pos is None or pos > after_pos) and (tasks is None or str(meta.get("task_id") or "") in tasks)]


def _view_tail_once(store, frontier):
    return capture_memo(store.data_root, "view_pages", lambda: _view_tail(store, frontier))


def tail_filling(memo):
    return any(not read.complete for key, read in (memo or {}).items()
               if key in ("tail", "terminal_tail", "view_pages") or isinstance(key, tuple) and key[0] == "terminal_tail")


def _active_frontier(store: ChronicleStore) -> Optional[Dict[str, Any]]:
    """The legacy frontier, or ``None`` before activation (a reader never creates the chronicle)."""
    if not store.log_path.exists():
        return None
    frontier = legacy_frontier(store)
    return frontier if type(frontier.get("pos")) is int else None


def rows_after_frontier(root: Any) -> List[Entry]:
    """``(address, row_meta, pos)`` of every chat row after the legacy frontier, in append order.

    Empty before activation: without the frontier nothing is known to be open.
    """
    store = ChronicleStore(root)
    frontier = _active_frontier(store)
    return [] if frontier is None else _projection_rows(store, frontier)


def conversation_seal_rooms(notes, projects) -> set[str]:
    """Notes and possible Project running-work destinations can name rooms without open rows."""
    return set(notes) | {str(project["chat_id"]) for project in projects}


def open_rows_by_room(root: Any, gaps: Optional[Dict[str, set]] = None,
                      quiet: Optional[Dict[str, List[Entry]]] = None,
                      sealed: Optional[Dict[str, List[Entry]]] = None, *,
                      lost: Optional[dict] = None,
                      ordered_seals: Optional[set[str]] = None, store: Optional[ChronicleStore] = None,
                      sealed_rooms: Optional[AbstractSet[str]] = None) -> Dict[str, List[Entry]]:
    """The open rows of every room that has one: after the frontier, outside the room's sealed set, in
    reading order (``open_room_rows``). ``gaps`` collects, by room, what its rows may lack: a Reply whose
    saved target cannot be read is Main's here and a gap of each Project it could join
    (``room_membership.unknown_target_rooms``). ``quiet`` collects typed quiet finishes, including sealed ones,
    from the same tail; they can consider earlier words, never seal them. ``sealed`` collects sealed rows in dialogue
    coordinate order for rooms whose latest row has Place provenance. With ``sealed_rooms`` real Places get full
    seals only for that set, open rooms, reply gaps and possible binding destinations; inactive ones supply gists.
    Main and Projects supply selected conversation facts. ``ordered_seals`` names monotone full histories.
    ``lost`` collects gaps affecting the entire capture, even a room with no remaining rows."""
    store = store or ChronicleStore(root)
    with capture(store, view_plan=tail_read_plan()):
        frontier = _active_frontier(store)
        if frontier is None:
            return {}
        facts = membership_facts(root)
        pages = (_view_tail_once(store, frontier).pages if capture_memo(root, "view_tail", lambda: False)
                 else [_projection_rows(store, frontier)])
        return _group_open(store, facts, pages, gaps, quiet, sealed, ordered_seals, sealed_rooms, lost)


def _addressed_fact(fact):
    pos, address, meta, _ = _entry(fact)
    return address, meta, pos


def _group_inputs(page):
    if isinstance(page, FactPage):
        return ((fact[2], fact[4], fact[0], None, fact) for fact in page.facts())
    return ((address["row_sha256"], meta, pos, (address, meta, pos), None) for address, meta, pos in page)


def _in_reader_order(entries: List[Entry]) -> List[Entry]:
    """Carry coordinate rank across display-time sorting only where it differs from the stored ordinal.

    The ordinal still governs coverage. The rank compares bounds within this open room's captured sequence.
    """
    if not any(left[2] > right[2] for left, right in pairwise(entries)):
        return entries
    return [(address, {**meta, "_reader_rank": rank} if rank != pos else meta, pos)
            for (address, meta, pos), rank in zip(entries, sorted(entry[2] for entry in entries))]


@timed_section("memory_view.open_rows")
def _group_open(store, facts, pages, gaps, quiet, sealed, ordered_seals, sealed_rooms, lost):
    from ouroboros.memory_sealing import LocalSealFacts, WholeRows, materialize_seals
    from ouroboros.room_appearances import REPLY_TARGET_UNREADABLE  # D15->D17 is lazy-only
    from ouroboros.room_membership import capture_reply_targets, unknown_target_rooms

    # As before, one read per lineage generation for the entire captured set, before the first membership answer.
    # The frame's task IDs are small; no decoded copy of the ordinary tail needs to stand beside them.
    tasks = set()
    for page in pages:
        tasks.update(page.tasks() if isinstance(page, FactPage) else
                     (str(meta.get(key) or "") for _address, meta, _pos in page for key in TASK_KEYS))
    facts.rooms.warm(tasks - {""})
    refs, whole = {}, WholeRows.of(store, pages)  # heads stand for the stored rows until their rows are read whole
    local_rooms = ({str(WEB_UI_CHAT_ID), *(str(chat) for chat in facts.project_chat_ids or ())}
                   if sealed_rooms is not None else set())

    def group():
        opened, considered, closed, last_place, gists, missing = {}, {}, {}, {}, {}, set()
        local = {}
        rank = -1
        for page in pages:
            for sha, meta, pos, entry, fact in _group_inputs(page):
                rank += 1
                rooms = rooms_of_row(meta, facts)
                if gaps is not None and isinstance(meta.get("reply_to"), dict):
                    missing.update(unknown_target_rooms(meta, facts.project_chat_ids, facts.rooms))
                is_place = sealed is not None and row_provenance(meta) == "place"
                is_quiet = quiet is not None and meta.get("quiet_finish") is True
                for room in sorted(rooms):  # a set's own order differs from process to process
                    kept = opened.setdefault(room, [])  # first appearance orders even a room's later open rows
                    if room not in refs:
                        refs[room] = store.sealed_row_refs(room)
                    held = sha in refs[room]
                    if not held or is_quiet:
                        if entry is None:
                            entry = _addressed_fact(fact) if whole is None else whole.entry(fact)
                        if not held:
                            kept.append(_event_reader_rank(entry, rank) if sealed is not None else entry)
                        if is_quiet:
                            considered.setdefault(room, []).append(entry)
                    if sealed is not None:
                        last_place[room] = is_place
                        if held:
                            if room in local_rooms:
                                if room not in local:
                                    local[room] = LocalSealFacts()
                                local[room].keep(rank, entry, fact, page, meta, pos)
                                continue
                            # Keep a handle until we know the room needs the history, regardless of the row's origin.
                            gist = sealed_rooms is not None and meta.get("wake_summary") and meta.get("task_id")
                            row = rank, entry if entry is not None else fact if gist else (page, pos)
                            closed.setdefault(room, []).append(row)
                            if gist:
                                gists.setdefault(room, []).append(row)
        return opened, considered, missing, last_place, closed, gists, local

    # A failed widening retries from a new capture. Its first rows must not see answers learnt from later heads.
    with facts.rooms.defer_answers() if whole is not None else nullcontext():
        opened, considered, missing, last_place, closed, gists, local = capture_reply_targets(facts.rooms, group)
        if whole is not None:  # one bulk read of the rows shown and the quiet finishes, before any owner-speech reading
            opened, considered = whole.entries(opened, considered)
        for room in missing:
            gaps.setdefault(str(room), set()).add(REPLY_TARGET_UNREADABLE)
        if lost is not None and not facts.rooms.complete:
            lost["room_gap"] = "rooms_unreadable_bindings"
        for room, entries in considered.items():
            quiet.setdefault(room, []).extend(entries)
        # Preserve first appearance order: a gist with equal positions can appear in more than one room.
        from_place = [room for room, place in last_place.items() if place and (room in closed or room in local)]
        if from_place:
            full = None
            if sealed_rooms is not None:
                full = ({*sealed_rooms, *(room for room, rows in opened.items() if rows),
                         *(room for room, kinds in (gaps or {}).items() if kinds), *map(str, facts.bindings.values())}
                        - local_rooms)
            selected = {room: local[room].select(opened[room]) if room in local else
                        (closed if full is None or room in full else gists).get(room)
                        for room in from_place}
            sealed.update(materialize_seals({room: rows for room, rows in selected.items() if rows}, ordered_seals, full,
                                            whole))
        timed = rooms_read_by_time(store.data_root, (meta for rows in opened.values() for _a, meta, _p in rows))
        rooms = {room: in_reading_order(_in_reader_order(entries), timed, lambda entry: entry[1])
                 for room, entries in opened.items() if entries}
        counted("rows_open", len({entry[0]["row_sha256"] for entries in rooms.values() for entry in entries}))
        return rooms


def _event_reader_rank(entry, rank):
    """Keep one coordinate order across open and sealed arrivals, including those with legacy address hints."""
    address, meta, pos = entry
    return (address, {**meta, "_event_reader_rank": rank}, pos) if meta.get("direction") == "in" else entry


def _room_entries(root: Any, store: ChronicleStore, room: str,
                  pos_range: Optional[Tuple[int, int]] = None, gaps: Optional[set] = None, *,
                  crossings: Optional[set] = None) -> List[Entry]:
    """One room's row metadata in physical order, including seals, within its ordinal window.

    With ``crossings``, also keep rows outside the ordinal window but inside its coordinate envelope,
    marking their positions as separators for exact address ranges. Before activation and for a
    room-less retelling there are no rows.
    """
    from ouroboros.dialogue_positions import position_window

    if not str(room).lstrip("-").isdigit():
        return []
    if pos_range is None:
        frontier = _active_frontier(store)
        if frontier is None:
            return []
        start, end = int(frontier["pos"]), None
    else:
        if not store.log_path.exists():
            return []
        start, end = pos_range
    lower, upper = position_window(root, start, end)
    entries = []
    for address, row, pos in chat_chain.iter_room_rows(root, room, lower=lower, upper=upper, gaps=gaps):
        if pos < start or (end is not None and pos >= end):
            if crossings is None:
                continue
            crossings.add(pos)
        entries.append((address, row_meta(row), pos))
    return entries


def open_candidate_rows(root: Any, room_id: Any, entries: List[Entry], *, every: bool = False, store=None) -> List[Entry]:
    """The rows of ``entries`` (already read from the room: a task page's selection), in their order, whose identity
    ``open_room_rows`` holds: outside the sealed set (``every``: or in it) and with a copy at or past the frontier. A row read by
    coordinate with an eligible position answers itself; other copies are checked by their keys (``held_from``)."""
    from ouroboros.dialogue_positions import position_window

    store, room = store or ChronicleStore(root), str(room_id)
    frontier = _active_frontier(store)
    if frontier is None or not entries or not room.lstrip("-").isdigit():
        return []
    sealed, start = set() if every else store.sealed_row_refs(room), int(frontier["pos"])
    unsealed = [entry for entry in entries if entry[0]["row_sha256"] not in sealed]
    held = {entry[0]["row_sha256"] for entry in unsealed
            if type((entry[0].get("hint") or {}).get("seq")) is int and entry[2] >= start}
    rest = {entry[0]["row_sha256"]: entry for entry in unsealed if entry[0]["row_sha256"] not in held}
    if rest:
        held |= chat_chain.held_from(root, room, rest.values(), position_window(root, start)[0], start_pos=start)
    return [entry for entry in unsealed if entry[0]["row_sha256"] in held]


def open_room_rows(root: Any, room_id: Any, gaps: Optional[set] = None, *, store: Optional[ChronicleStore] = None,
                   runs: Optional[List[List[Entry]]] = None, every: Optional[List[Entry]] = None) -> List[Entry]:
    """``(address, row_meta, pos)`` of one room's open rows in reading order: append order, or in a room
    holding imported earlier messages its time order, though pages sealed them all
    (``dialogue_provenance.in_reading_order``), so lanes and the floor's oldest-first walk follow time;
    ``room_facts`` bounds their stored times. Addresses and positions stay physical. ``runs`` collects, from the
    same one read, the maximal untold runs in reading order. ``every`` receives the physical sequence,
    including seals and crossings, so each untold run can name exact room readers (``memory_members``)."""
    store, room = store or ChronicleStore(root), str(room_id)
    crossings = set() if every is not None else None
    entries = _room_entries(root, store, room, gaps=gaps, crossings=crossings)
    if every is not None:
        every.extend(entries)
    inside = [entry for entry in entries if entry[2] not in crossings] if crossings else entries
    if not inside:
        return []
    sealed = store.sealed_row_refs(room)
    kept = [entry for entry in inside if entry[0]["row_sha256"] not in sealed]
    if runs is not None:
        run: List[Entry] = []
        for entry in [*in_reading_order(inside, rooms_read_by_time(root, (e[1] for e in inside)), lambda e: e[1]), None]:
            if entry is not None and entry[0]["row_sha256"] not in sealed:
                run.append(entry)
            elif run:
                runs.append(run)
                run = []
    return in_reading_order(_in_reader_order(kept), rooms_read_by_time(root, (entry[1] for entry in kept)), lambda entry: entry[1])


# --- legacy units -------------------------------------------------------------------------------

@dataclass(frozen=True)
class LegacyUnit:
    """One record of the old memory and whether it is folded (the one rule of this module)."""
    record_id: str
    block: Optional[int]  # the legacy block (period); None for the flat file and gaps
    room_id: str
    raw: str  # "exact" | "unknown": whether the rows of the retelling are established
    rows: int  # rows of raw_range within the room
    uncovered: int  # of them, outside the room's sealed set
    retelling_chars: int  # the imported retelling's length (a later correction is not counted)
    folded: bool
    refusal: Optional[Dict[str, Any]]  # the fallback writer's refusal receipt for this unit, if any
    ts_span: Optional[Dict[str, Any]] = None  # ``source_time_span`` of the room's own rows; None without rows
    stream_span: Tuple[int, ...] = ()  # the stream positions of the room's first and last row in the range; () without rows


_RowSet = Tuple[FrozenSet[str], Optional[Dict[str, Any]], Tuple[int, ...]]  # row_sha256 set, time span, first and last position
_RETELLING_CHARS: Dict[str, Dict[str, int]] = {}
_Triple = Tuple[str, str, str]  # a row's (task, parent, root) ids, as the room rule takes them
_UNITS: Dict[str, Tuple[Tuple[Any, ...], Tuple[_Triple, ...], Optional[Tuple[int, ...]], List[LegacyUnit]]] = {}
_SPAN_ROWS: Dict[str, Dict[Tuple[int, int], List[Entry]]] = {}


FALLBACK_REFUSAL_PREFIX = "fallback_refusal:"


def fallback_refusals(scan: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Read per-unit receipts over the old whole map; a null key clears its receipt.

    The journal's top-level scan deltas already provide per-unit replacement;
    old authority stays readable without rewriting its accumulated maps.
    """
    old = scan.get("fallback_refusals")
    found = dict(old) if isinstance(old, dict) else {}
    found.update((name[len(FALLBACK_REFUSAL_PREFIX):], value) for name, value in scan.items()
                 if name.startswith(FALLBACK_REFUSAL_PREFIX))
    return {key: receipt for key, receipt in found.items() if isinstance(receipt, dict)}


def _exact_range(pointer: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
    raw = (pointer.get("covers") or {}).get("raw_range") or {}
    span = raw.get("pos")
    if raw.get("status") != "exact" or not isinstance(span, list) or len(span) != 2 \
            or not all(type(value) is int for value in span):
        return None
    return span[0], span[1]


def _span_rows(root: pathlib.Path, spans: Iterable[Tuple[int, int]]) -> Dict[Tuple[int, int], List[Entry]]:
    """Every stream row of each retained span, read once a process: a unit's exact range holds rows the
    old memory had already read, and a new row lands after every range, so a span's rows never change
    (on the owner's install 23 spans over the stream's first 12,400 rows, about 10 MB held until exit)."""
    from ouroboros.dialogue_positions import position_window

    known = _SPAN_ROWS.setdefault(str(root.resolve()), {})
    for start, end in sorted(set(spans) - set(known)):
        lower, upper = position_window(root, start, end)
        known[(start, end)] = [(address, row_meta(row), pos) for address, row, pos in
                               chat_chain.iter_rows(root, lower=lower, upper=upper) if start <= pos < end]
    return known


def _legacy_row_sets(root: pathlib.Path, ranges: Dict[str, Tuple[str, Tuple[int, int]]],
                     facts: MembershipFacts) -> Dict[str, _RowSet]:
    """Each retained unit's own room and ordinal interval, without reading the preceding chain: its span's
    rows (``_span_rows``) that the room rule puts in its room under the current membership facts, the
    rows' task lineages read together first, so a recovered lineage or a new binding counts at once."""
    spans = _span_rows(root, {bounds for _room, bounds in ranges.values()})
    facts.rooms.warm({str(entry[1].get(key) or "") for bounds in {bounds for _room, bounds in ranges.values()}
                      for entry in spans[bounds] for key in ("task_id", "parent_task_id", "root_task_id")} - {""})
    rooms: Dict[Tuple[int, int], List[FrozenSet[str]]] = {}
    sets = {}
    for record_id, (room, bounds) in ranges.items():
        if not str(room).lstrip("-").isdigit():  # the room-less retelling names no chat (``_room_entries``)
            sets[record_id] = (frozenset(), None, ())
            continue
        if bounds not in rooms:
            rooms[bounds] = [rooms_of_row(entry[1], facts) for entry in spans[bounds]]
        entries = [entry for entry, held in zip(spans[bounds], rooms[bounds]) if room in held]
        stamps = [row.get("ts") for _addr, row, _pos in entries]
        sets[record_id] = (frozenset(address["row_sha256"] for address, _row, _pos in entries),
                           source_time_span(stamps) if stamps else None, (entries[0][2], entries[-1][2]) if entries else ())
    return sets


def _task_triples(entries: Iterable[Entry]) -> Tuple[_Triple, ...]:
    """The distinct (task, parent, root) ids of the rows that name a task: what the room rule asks the lineage."""
    return tuple(sorted({(str(meta.get("task_id") or ""), str(meta.get("parent_task_id") or ""),
                          str(meta.get("root_task_id") or "")) for _address, meta, _pos in entries if meta.get("task_id")}))


def _lineage_answers(facts: MembershipFacts, triples: Tuple[_Triple, ...]) -> Optional[Tuple[int, ...]]:
    """The room rule's answer for each triple, the one membership input the registry facts leave out: a
    task result admitted later, or a lineage the store could not read under contention, changes it with
    no row written. ``None`` while the store cannot answer every task: a count made then is not reused."""
    if not facts.rooms.warm({task_id for triple in triples for task_id in triple} - {""}):
        return None
    return tuple(int(facts.rooms(*triple) or 0) for triple in triples)


def _retelling_chars(store: ChronicleStore, ids: set) -> Dict[str, int]:
    key = str(store.data_root.resolve())
    known = _RETELLING_CHARS.get(key, {})
    if not ids <= set(known):
        known = {record["id"]: len(str(record.get("text") or ""))
                 for record in store.records(kinds=("legacy", "gap"))}
        _RETELLING_CHARS[key] = known
    return known


def legacy_pointer_rows(store: ChronicleStore) -> List[Dict[str, Any]]:
    """One compact row per legacy section or gap: room, label, period and how to open it; the activation
    import's by block, then room, then sequence; a transfer's (``chronicle_import``) after them all, by sequence."""
    pointers = []
    for row in store.interpreted(kinds=("legacy", "gap")):
        meta = row.get("metadata") or {}
        pointers.append({"node_id": row["id"], "kind": row["kind"], "room_id": row["room_id"],
                         "label": meta.get("label"), "legacy_type": meta.get("legacy_type"),
                         "legacy_block": meta.get("legacy_block"), "range_text": meta.get("legacy_range_text"),
                         "messages": meta.get("room_message_count"),  # the old writer's own count for the room
                         "covers": row.get("covers"), "revision": row["revision"], "transfer": meta.get("transfer"),
                         "folded_into": row["folded_into"], "sequence": row["sequence"],
                         **({"held_by": row["held_by"]} if row.get("held_by") else {})})  # under a telling, when it is
    return sorted(pointers, key=lambda p: (p["legacy_block"] if type(p["legacy_block"]) is int else float("inf"),
                                           bool(p["transfer"]), "" if p["transfer"] else p["room_id"], p["sequence"]))


def legacy_pointers(store: ChronicleStore) -> List[Dict[str, Any]]:
    """``legacy_pointer_rows``, read once per capture for its readers (shared: never changed)."""
    return capture_memo(store.data_root, "legacy_pointers", lambda: legacy_pointer_rows(store))


def legacy_units(store: ChronicleStore, root: Any) -> List[LegacyUnit]:
    """Every legacy record and journal gap, in the store's pointer order, with its folded verdict.

    The verdicts depend only on the chronicle's authority, the registry facts and the room rule's
    answers for the tasks of the units' rows (the rows themselves never change, ``_span_rows``), so the
    last answer is reused while all three are unchanged: a row written since changes none of them.
    """
    if not store.log_path.exists():
        return []
    root = pathlib.Path(root)
    authority, facts = store.journal_size(), membership_facts(root)  # the append-only journal's size projects one index
    from ouroboros import dialogue_store as ds
    ds.require_imported(root, "chat")
    key = (authority, facts[:3])  # the registry facts themselves: equal values, the same verdicts
    cached = _UNITS.get(str(root.resolve()))
    if cached is not None and cached[0] == key and cached[2] is not None \
            and _lineage_answers(facts, cached[1]) == cached[2]:
        return list(cached[3])
    # Every verdict reads one chronicle state: ``authority``'s, or a later one recounted next call (no tail fact).
    with capture(root, tail="none"):
        pointers = legacy_pointers(store)
        refusals = fallback_refusals(store.scan_state())
        chars = _retelling_chars(store, {pointer["node_id"] for pointer in pointers}) if pointers else {}
        ranges = {pointer["node_id"]: (str(pointer["room_id"]), span) for pointer in pointers
                  if (span := _exact_range(pointer)) is not None}
        bounds = {span for _room, span in ranges.values()}
        spans = _span_rows(root, bounds)
        triples = _task_triples(entry for span in bounds for entry in spans[span])
        answers = _lineage_answers(facts, triples)  # before the rows are counted: a lineage moving meanwhile recounts next call
        row_sets = _legacy_row_sets(root, ranges, facts)
        units = []
        for pointer in pointers:
            record_id, room = pointer["node_id"], str(pointer["room_id"])
            rows, span, ends = row_sets.get(record_id, (frozenset(), None, ()))
            uncovered = len(rows - store.sealed_row_refs(room)) if rows else 0
            refusal = refusals.get(record_id)
            block = pointer.get("legacy_block")
            units.append(LegacyUnit(
                record_id=record_id, block=block if type(block) is int else None, room_id=room,
                raw="exact" if record_id in ranges else "unknown", rows=len(rows), uncovered=uncovered,
                retelling_chars=chars.get(record_id, 0),
                folded=bool(pointer.get("folded_into") or pointer.get("held_by")) or (bool(rows) and uncovered == 0),
                refusal=dict(refusal) if isinstance(refusal, dict) else None, ts_span=span, stream_span=ends))
    _UNITS[str(root.resolve())] = (key, triples, answers, units)
    return list(units)


def legacy_progress(units: List[LegacyUnit]) -> Dict[str, Any]:
    """``{"periods", "folded", "pending"}``: a period (block) counts as folded only when all its units are."""
    blocks: Dict[int, bool] = {}
    for unit in units:
        if unit.block is not None:
            blocks[unit.block] = blocks.get(unit.block, True) and unit.folded
    pending = sorted(block for block, folded in blocks.items() if not folded)
    return {"periods": len(blocks), "folded": len(blocks) - len(pending), "pending": pending}


# --- a stored moment as every reader prints it --------------------------------------------------
# A 3.12 writer admits ISO forms an older reader's ``fromisoformat`` refuses (``chronicle_import._iso``). These
# follow CPython 3.12's own parser (Modules/_datetimemodule.c) step by step, so a reader never guesses a date.

_ISO_DATE = re.compile(r"([0-9]{4})(-?)(?:W([0-9]{2})(?:\2([0-9]))?|([0-9]{2})\2([0-9]{2}))")
_ISO_DIGITS = re.compile(r"[0-9]*")
_ISO_ZONE = re.compile(r"[Z+-]")


def _iso_clock(text: str, pos: int, end: int) -> Tuple[List[int], bool]:
    """3.12's ``parse_hh_mm_ss_ff`` over ``text[pos:end]``: ``[h, m, s, us]`` and whether ``text`` goes on after it.
    A fraction may follow any component; digits past the sixth are dropped, never rounded."""
    values, colon = [0, 0, 0, 0], True
    for index in range(3):
        if _ISO_DIGITS.match(text, pos, pos + 2).end() != pos + 2:
            raise ValueError(text)
        values[index], char, pos = int(text[pos:pos + 2]), text[pos + 2:pos + 3], pos + 3
        if not char.isascii():  # the native parser advances one UTF-8 byte here, not a whole code point
            raise ValueError(text)
        colon = char == ":" if index == 0 else colon
        if pos >= end:
            return values, char != ""
        if colon and char == ":":
            continue
        if char in (".", ","):
            break
        if colon:
            raise ValueError(text)
        pos -= 1
    count = min(end - pos, 6)
    if _ISO_DIGITS.match(text, pos, pos + count).end() != pos + count:
        raise ValueError(text)
    values[3] = int(text[pos:pos + count]) * 10 ** (6 - count)
    return values, _ISO_DIGITS.match(text, pos + count).end() < len(text)


def _iso_312(text: str) -> datetime.datetime:
    """``datetime.fromisoformat(text)`` as CPython 3.12 parses it, on any Python; ValueError where 3.12 refuses
    (a lone surrogate, never admitted as printable, is refused here wherever it stands)."""
    text.encode("utf-8")
    if len(text) < 7:
        raise ValueError(text)
    if len(text) == 7:
        sep = 7
    elif text[4] == "-":  # YYYY-MM-DD, YYYY-Www, YYYY-Www-D; a digit after YYYY-Www- starts the time
        sep = 10 if text[5] != "W" else 8 if len(text) < 10 or text[8] != "-" or (
            len(text) > 10 and text[10] in "0123456789") else 10
        if len(text) == 9 and text[5] == "W" and text[8] == "-":
            raise ValueError(text)
    elif text[4] == "W":  # YYYYWww or YYYYWwwD: the time comes in digit pairs
        run = _ISO_DIGITS.match(text, 7).end()
        sep = run if run < 9 else 7 if run % 2 == 0 else 8
    else:
        sep = 8
    date = _ISO_DATE.fullmatch(text, 0, sep)
    if date is None:
        raise ValueError(text)
    year, _, week, weekday, month, day = date.groups()
    day_of = (datetime.date.fromisocalendar(int(year), int(week), int(weekday or 1)) if week
              else datetime.date(int(year), int(month), int(day)))
    clock, zone, end = [0, 0, 0, 0], None, len(text)
    if end > sep:  # the time after one separator character, then Z or an offset read to the end
        found = _ISO_ZONE.search(text, sep + 1)
        at = found.start() if found else end
        clock, rest = _iso_clock(text, sep + 1, at)
        if at == end:
            if rest:
                raise ValueError(text)
        elif text[at] == "Z":
            if at + 1 != end:
                raise ValueError(text)
            zone = datetime.timezone.utc
        else:  # an offset of zero whole seconds is UTC whatever its fraction, as 3.12 builds it
            offset, rest = _iso_clock(text, at + 1, end)
            sign = -1 if text[at] == "-" else 1
            seconds = sign * (offset[0] * 3600 + offset[1] * 60 + offset[2])
            if rest:
                raise ValueError(text)
            zone = (datetime.timezone(datetime.timedelta(seconds=seconds, microseconds=sign * offset[3]))
                    if seconds else datetime.timezone.utc)
    return datetime.datetime(day_of.year, day_of.month, day_of.day, *clock, tzinfo=zone)


def minute(value: Any) -> str:
    """A zoned moment as ``YYYY-MM-DD HH:MMZ`` in UTC, a naive minute as written;
    anything that is no such date (or leaves the calendar in UTC) is printed as it is."""
    text = str(value)
    try:
        try:
            moment = datetime.datetime.fromisoformat(text)  # this reader's own parser first, as before
        except ValueError:
            moment = _iso_312(text)
        if moment.tzinfo is not None:
            # a moment whose source names a zone is that instant in UTC: say so compactly
            return moment.astimezone(datetime.timezone.utc).strftime("%Y-%m-%d %H:%MZ")
    except (ValueError, OverflowError):
        return text
    return moment.strftime("%Y-%m-%d %H:%M")


def period_text(span: Any, note: str = "") -> str:
    """``start → end`` of a time span in ``minute``s, then ``note`` (a ``Period``'s: a block's period is labelled as
    the block's); a span with unknown bounds says so."""
    span = span if isinstance(span, Mapping) else {}
    if not span.get("start") and not span.get("end"):
        return "period unknown"
    text = f"{minute(span.get('start') or '?')} → {minute(span.get('end') or '?')}"
    return (text + " (incomplete)" if span.get("incomplete") else text) + note


# --- the period and place of a story record ----------------------------------------------------

_BASIS_WORDS = {"block": "block period", "stated": "stated by its source"}


class Period(NamedTuple):
    """A story record's period as read from its room's rows: ``span`` (``source_time_span`` form, None when no
    row and no block or stated period is known), ``first`` (the stream position its story order starts from; -1
    unknown) and ``source``: ``rows`` (the room's own rows), ``block`` (a retold record without rows: its block's
    recorded period and position), ``stated`` (a transfer without rows: the period of events its source states, never
    when it was written) or ``mixed`` (a part or account over several, each named in ``bases``)."""
    span: Optional[Dict[str, Any]]
    first: int
    source: str
    bases: Tuple[str, ...] = ()
    last: int = -1  # the stream position of its newest row; -1 unknown

    def note(self) -> str:
        """What a reader prints after the period: nothing for the room's own rows, else whose period it is."""
        named = [_BASIS_WORDS[basis] for basis in self.bases or (self.source,) if basis in _BASIS_WORDS]
        return f" ({'partly ' if self.source == 'mixed' else ''}{', partly '.join(named)})" if self.span and named else ""


def record_period(store: ChronicleStore, record: Mapping[str, Any], units: Mapping[str, LegacyUnit], *,
                  records: Optional[Mapping[str, Any]] = None, memo: Optional[Dict[str, Period]] = None) -> Period:
    """The period and place of a page, part or retold record, from its room's own rows, never the journal's aggregate.

    A page: its own covers. A retold record: its unit's rows (``units``: the ready legacy map of one reader);
    without rows, its block's recorded period and position, labelled ``block``. A part: the union over its
    members, recursively, so a room that takes the tail of a block is dated and ordered by its own rows; the
    ``covers.ts_span`` the part recorded (its members' block aggregate) is not read. An account: the union
    over its sources the same way, whatever their rooms (a missing source adds nothing and leaves it incomplete).
    A telling: the union over the records it holds and the span its write recorded for the rows it took
    (``over.scope``; rows without a recorded span leave it incomplete).
    A reader may supply its complete source-record snapshot to avoid reopening the index for every member.

    A chain of records each standing over the one before (a continuing matter told again at every close) has no
    maximum depth: the members are walked with an explicit stack, never the interpreter's, and each record's
    period is computed once and kept (``memo``: the caller's own map for a listing; by default one a capture and
    a ``units`` map, ``_period_memo``), so a start over a chain of N costs N member reads, not N squared.
    """
    if record.get("kind") not in _COMPOSITE:
        return _own_period(record, units)
    known = _period_memo(store, units) if memo is None else memo
    get = records.get if records is not None else store.get
    top = str(record.get("id") or "")
    if top and top in known:
        return known[top]
    pending: List[List[Any]] = [[top, record, None]]  # [id, record, its members once read]
    path: set = set()
    while pending:
        ident, current, members = pending[-1]
        if ident and ident in known and current is not record:
            pending.pop()
            continue
        if members is None:
            over = current.get("over") if isinstance(current.get("over"), Mapping) else {}
            covers = current.get("covers") if isinstance(current.get("covers"), Mapping) else {}
            ids = covers.get("member_ids") if current.get("kind") == "part" else [
                (ref.get("id") if isinstance(ref, Mapping) else ref) for ref in over.get("tellings") or current.get("sources") or ()]
            members = pending[-1][2] = [_member(get, units, str(member_id)) for member_id in ids or ()]
            path.add(ident)
            deeper = [[str(member["id"]), member, None] for member in members if member is not None
                      and member.get("kind") in _COMPOSITE and str(member["id"]) not in known and str(member["id"]) not in path]
            if deeper:
                pending.extend(deeper)
                continue
        pending.pop()
        path.discard(ident)
        period = _union_period(current, [
            known.get(str(member["id"]), _UNKNOWN) if member.get("kind") in _COMPOSITE else _own_period(member, units)
            for member in members if member is not None], missing=None in members)
        if ident:
            known[ident] = period
        if current is record:
            return period
    return known[top]


_COMPOSITE = ("part", "account", "telling")  # a record whose period is the union over what stands under it
_UNKNOWN = Period(None, -1, "rows")  # a member that cannot be dated: its holder's period is incomplete


def _period_memo(store: ChronicleStore, units: Mapping[str, LegacyUnit]) -> Dict[str, Period]:
    """The periods already computed in this capture for this ``units`` map (held, so its identity names it); a
    fresh map outside a capture."""
    held = capture_memo(store.data_root, "record_periods", dict)
    return held.setdefault(id(units), (units, {}))[1]


def _union_period(record: Mapping[str, Any], members: List[Period], *, missing: bool) -> Period:
    """A part's, account's or telling's period over its members' (``missing``: a member not in this chronicle
    leaves it incomplete) and, for a telling, the span its write recorded for the rows it took."""
    over = record.get("over") if isinstance(record.get("over"), Mapping) else {}
    members = list(members)
    if missing:
        members.append(_UNKNOWN)  # a source not in this chronicle: an incomplete period
    scope = over.get("scope") if isinstance(over.get("scope"), Mapping) else {}  # a telling's own rows, or those it left open
    if "stream_span" in scope or any(not str(ref).startswith("note:") for refs in (over.get("rooms") or {}).values() for ref in refs):
        members.append(_rows_period(scope.get("ts_span"), scope.get("stream_span")))
    spans = [period.span for period in members if period.span]
    bases = {basis for period in members if period.span for basis in period.bases or (period.source,)}
    span = source_time_span([span[key] for span in spans for key in ("start", "end") if span.get(key)],
                            incomplete=any(not period.span or period.span.get("incomplete") for period in members)
                            ) if spans else None
    first = min((period.first for period in members if period.first >= 0), default=-1)
    return Period(span, first, "mixed" if len(bases) > 1 else next(iter(bases), "rows"), tuple(sorted(bases))
                  if len(bases) > 1 else (), max((period.last for period in members), default=-1))


def _own_period(record: Mapping[str, Any], units: Mapping[str, LegacyUnit]) -> Period:
    """The period of a record that stands over no other: a retold record's or a page's own."""
    covers = record.get("covers") if isinstance(record.get("covers"), Mapping) else {}
    if record.get("kind") in ("legacy", "gap"):
        unit = units.get(str(record.get("id")))
        if unit is not None and unit.ts_span:
            return _rows_period(unit.ts_span, unit.stream_span)
        meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
        if meta.get("transfer"):  # never a block's: the period its source states, if it states one
            span = meta.get("stated_period") if isinstance(meta.get("stated_period"), Mapping) else {}
            return Period(dict(span) if span.get("start") or span.get("end") else None, -1, "stated")
        raw = covers.get("raw_range") if isinstance(covers.get("raw_range"), Mapping) else {}
        span, pos = raw.get("ts_span") if raw.get("status") == "exact" else None, _exact_range(record)
        ends = [pos[0], pos[1] - 1 if pos[0] < pos[1] else -1] if pos else ()  # its end is not a row; a block without one has no last
        return _rows_period(span, ends)._replace(source="block")
    return _rows_period(covers.get("ts_span"), covers.get("stream_span"))


def _rows_period(span: Any, stream: Any) -> Period:
    """The period of rows by the time and stream spans their record keeps (its first and its last row)."""
    bounds = [at for at in stream if type(at) is int] if isinstance(stream, (list, tuple)) else []
    return Period(dict(span) if isinstance(span, Mapping) and (span.get("start") or span.get("end")) else None,
                  bounds[0] if bounds else -1, "rows", last=bounds[-1] if bounds else -1)


def _member(get: Callable[[str], Any], units: Mapping[str, LegacyUnit], member_id: str) -> Any:
    """A part's or account's member as ``record_period`` reads it: a retold record whose unit holds its rows
    answers from the unit, its retelling not read; any other record is read."""
    unit = units.get(member_id)
    return {"id": member_id, "kind": "legacy"} if unit is not None and unit.ts_span else get(member_id)


# --- the standing facts --------------------------------------------------------------------------

def story_counts(store: ChronicleStore) -> Dict[str, Any]:
    """``{"pages_by_me", "latest_by_me", "helper_pages", "parts"}`` over every room's acting pages and parts.

    Folded records count (they still seal their rows), rejected drafts do not; ``latest_by_me`` is the
    date (``YYYY-MM-DD``) the mind last sealed a page, ``""`` before the first. A helper's pages are
    counted apart: on an installation without consciousness the helper writes them, and "none by me"
    alone would mislead.
    """
    counts: Dict[str, Any] = {"pages_by_me": 0, "latest_by_me": "", "helper_pages": 0, "parts": store.acting_parts()}
    for page in store.acting_pages():  # counted in the index, no page read whole
        if page["author_kind"] == "mind":
            counts["pages_by_me"] += 1
            counts["latest_by_me"] = max(counts["latest_by_me"], str(page["ts"] or "")[:10])
        else:
            counts["helper_pages"] += 1
    return counts


def room_facts(store: ChronicleStore, room: str, entries: List[Entry], lineage: Mapping[str, Any],
               notes: int, classes: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """One room's standing facts, counted once for every reader that prints them.

    ``entries`` are the room's open rows (``open_room_rows``): ``people`` and ``mine`` are lane 1 by author
    (``dialogue_provenance.row_class``, with the chronicle's ``lineage``), ``task_facts`` lane 2, ``chars``
    their text; ``earliest`` and ``latest`` bound the open rows' stored times (``source_time_span``): in a room
    read by time a row received now can read first and an import sent long ago last. ``notes`` are the room's
    notes no page sealed. ``pages`` are the room's acting pages (folded ones too) and ``last_covered`` the latest
    row time among their covers — not a boundary: a page covers a set of rows and an earlier row can stay open, so
    the gap shows from ``earliest`` beside it and no sealing frontier is computed. ``classes`` are the rows'
    ``row_class`` when the caller already has them.
    """
    classes = classes if classes is not None else [row_class(meta, pos=pos, **lineage) for _a, meta, pos in entries]
    authors = [cls["author"] for cls in classes if cls["lane"] == 1]
    spoken = [author.get("kind") for author in authors]
    unattributed = sum(1 for author in authors if author.get("unattributed"))
    pages = store.acting_pages(room)
    ends = [page["covered_end"] for page in pages if page["covered_end"]]
    span = source_time_span(meta.get("ts") for _address, meta, _pos in entries)
    return {"rows": len(entries), "people": sum(1 for author in authors if recorded_person(author)),
            "mine": spoken.count("ouroboros"), "task_facts": len(entries) - len(spoken),
            **({"host_notices": hosts} if (hosts := spoken.count("host")) else {}),
            **({"reactions": reactions} if (reactions := spoken.count("place_fact")) else {}),
            **({"unattributed": unattributed} if unattributed else {}),
            "chars": sum(int(meta.get("text_chars") or 0) for _address, meta, _pos in entries),
            "earliest": str(span["start"] or ""), "latest": str(span["end"] or ""), "notes": notes, "pages": len(pages),
            "last_covered": str(source_time_span(ends).get("end") or "") if ends else "",
            **({"place": place} if (place := place_activity(entries)) else {})}


def place_activity(entries: List[Entry]) -> Dict[str, Any]:
    """Index facts from open place rows; delivered event ids are facts, not an inferred obligation.

    Counts cover the open rows only. Multipart receipts count their source event once;
    failed receipts do not mark an event answered; imported earlier messages are history,
    not arrivals; a wordless typed reaction is neither an arrival owing an answer nor one, while words
    sent beside a reaction answer as any reply does. ``latest`` bounds the rows' stored times (as
    ``room_facts``), ``last_address`` names the last row as the room reads. No transcript text enters this index.
    """
    from ouroboros.dialogue_provenance import place_row_facts, wordless_reaction

    rows = [entry for entry in entries if row_provenance(entry[1]) == "place"]
    if not rows:
        return {}
    facts = [place_row_facts(meta) for _address, meta, _pos in rows]
    worded = [not wordless_reaction(meta) for _address, meta, _pos in rows]
    arrivals = {fact["source_event_id"] for (_address, meta, _pos), fact, words in zip(rows, facts, worded)
                if words and fact.get("source_event_id") and meta.get("direction") == "in"
                and not isinstance(meta.get("historical_import"), dict)}
    answered = {fact["source_event_id"] for (_address, meta, _pos), fact, words in zip(rows, facts, worded)
                if words and fact.get("source_event_id") and meta.get("type") == "presence_delivery"
                and (meta.get("transport") or {}).get("delivery", {}).get("state") in {"delivered", "accepted"}}
    return {"place_id": next((fact["place_id"] for fact in reversed(facts) if fact.get("place_id")), ""),
            "conversation_key": next((fact["conversation_key"] for fact in reversed(facts)
                                      if fact.get("conversation_key")), ""),
            "answered_events": len(answered), "unanswered_events": len(arrivals - answered),
            "arrivals": len(arrivals), "rows": len(rows),
            "latest": str(source_time_span(meta.get("ts") for _address, meta, _pos in rows)["end"] or ""),
            "last_address": chat_chain.format_address(rows[-1][0])}


def place_room_index(root: Any) -> List[Dict[str, Any]]:
    """Open conversation facts for the own-wake places line; zero rows means no open activity.

    The caller joins these rooms to its place registry for labels and current state.
    Unanswered counts mean arrivals without a recorded accepted/delivered receipt.
    """
    return [{"room_id": room, **facts} for room, entries in open_rows_by_room(root).items()
            if (facts := place_activity(entries))]


# --- open segments --------------------------------------------------------------------------------

@dataclass(frozen=True)
class OpenSegment:
    """The oldest run of one room's open rows with no sealed row inside: what one page may seal."""
    room_id: str
    from_addr: Dict[str, Any]  # with ``to_addr``, the inclusive bounds ``tools/chronicle.page_covers`` takes
    to_addr: Dict[str, Any]
    # ``(address, row_meta, pos)`` in physical order, one per distinct row; texts are read by address.
    rows: Tuple[Entry, ...]
    head_sequence: int  # the room head when read (a part's ``expected_sequence``)


def _is_row(address: Mapping[str, Any], bound: Mapping[str, Any]) -> bool:
    """Whether a full row address is the row a (possibly 12-hex) address names."""
    return (address["chat_id"] == bound["chat_id"] and address["ts"] == bound["ts"]
            and str(address["row_sha256"]).startswith(bound["row_sha256"]))


def oldest_open_segment(root: Any, store: ChronicleStore, room_id: Any, *,
                        pos_range: Optional[Tuple[int, int]] = None,
                        until: Any = None) -> Optional[OpenSegment]:
    """The room's oldest run of open rows; ``None`` when nothing is open there.

    The rows are the room's rows after the legacy frontier, or, with ``pos_range`` (a
    legacy unit's half-open ``raw_range.pos``), that unit's rows of the room. Runs stop
    at seals and at out-of-window rows between eligible rows in physical order.
    ``until`` (a row address, e.g. ``newest_addressed_row``) ends the read at
    that row inclusive; when it names no row of these, or one before the first open row,
    there is no run. People's words and short replies inside the run stay in it.
    """
    return next(open_segments(root, store, room_id, pos_range=pos_range, until=until), None)


def open_segments(root: Any, store: ChronicleStore, room_id: Any, *,
                  pos_range: Optional[Tuple[int, int]] = None, until: Any = None) -> Iterator[OpenSegment]:
    """The room's runs of open rows, oldest first (``oldest_open_segment`` is the first).

    A writer that cannot read the oldest run (one row larger than its window) takes the
    next one instead of stopping the room's open rows for good.
    """
    room = str(room_id)
    bound = None
    if until is not None:
        try:
            bound = chat_chain._normalized(until)
        except ValueError:
            return
    crossings: set = set()
    entries = _room_entries(root, store, room, pos_range, crossings=crossings)
    if len(entries) == len(crossings):
        return
    if bound is not None:
        hits = [index for index, (addr, _row, pos) in enumerate(entries) if pos not in crossings and _is_row(addr, bound)]
        entries = entries[:hits[-1] + 1] if hits else []
    if not entries:
        return
    sealed = store.sealed_row_refs(room)
    head = store.room_head(room)
    run: List[Entry] = []
    seen = set()
    for entry in [*entries, None]:
        sha = entry[0]["row_sha256"] if entry is not None else None
        if entry is None or entry[2] in crossings or sha in sealed:
            if run:
                yield OpenSegment(room_id=room, from_addr=dict(run[0][0]), to_addr=dict(run[-1][0]),
                                  rows=tuple(run), head_sequence=head)
                run, seen = [], set()
            continue
        if sha not in seen:  # a byte-identical redelivered row is one member of a page's set
            seen.add(sha)
            run.append(entry)


# --- the view's floor fact as a writer's shortage ---------------------------------------------------

@dataclass(frozen=True)
class ShortageFact:
    """What a task's view showed only by address, when that asks a writer for a page or a part."""
    kind: str  # "open_rows" | "narrative" | "other_room": the first of the facts below, which a writer tries in this order
    room_id: str
    newest_addressed_row: Optional[Dict[str, Any]] = None
    pointer_records: Tuple[str, ...] = ()
    folded_rooms: Tuple[str, ...] = ()
    window_tokens: Optional[int] = None
    mode: str = ""


_ROW_STEPS = frozenset({"F2", "F7"})  # this room's rows a step took: my replies (addresses or work lines) and its people
_NARRATIVE_STEPS = frozenset({"F4", "F5l", "F5"})  # this room's retold page, story labels and pointers


def shortage_from_trace(trace: Any) -> Optional[ShortageFact]:
    """The floor fact of a task's last view (``trace[VIEW_TRACE_KEY]``, written by the view) as a shortage.

    ``open_rows``: the floor showed my replies or this room's people only by address (F2,
    F7) and names the newest addressed row of this room. ``narrative``: it showed old
    narrative by label or pointer (F4, F5l, F5), names those records, and the window alone took
    them (``by_budget == 0``; an owner-selected mode target is no shortage of the window).
    ``other_room``: neither, but the floor folded the words or the line of a room of my other
    conversations where my human or I spoke, beyond unread host/window facts (``folded_rooms``). Later facts stay beside the first.
    Fact lines (F1), retold pointers (F3) alone, a foreign shape or no fact: ``None``.
    """
    fact = trace.get(VIEW_TRACE_KEY) if isinstance(trace, Mapping) else None
    floor = fact.get("floor") if isinstance(fact, Mapping) else None
    if not isinstance(floor, Mapping) or not isinstance(floor.get("steps"), Mapping):
        return None
    room = fact.get("room_id")
    if room is None or not str(room).strip():
        return None
    steps = {str(step) for step, count in floor["steps"].items() if type(count) is int and count > 0}
    window = floor.get("window_tokens")
    common = {"room_id": str(room), "window_tokens": window if type(window) is int else None,
              "mode": str(floor.get("mode") or "")}
    newest, records = None, ()
    if steps & _ROW_STEPS and floor.get("newest_addressed_row") is not None:
        try:
            newest = chat_chain._normalized(floor["newest_addressed_row"])
        except ValueError:
            pass
    pointers, by_budget, folded = floor.get("pointer_records"), floor.get("by_budget"), floor.get("folded_rooms")
    folded = tuple(each for each in folded if isinstance(each, str) and each.strip()) if isinstance(folded, (list, tuple)) else ()
    if steps & _NARRATIVE_STEPS and type(by_budget) is int and by_budget == 0 and isinstance(pointers, (list, tuple)):
        records = tuple(dict.fromkeys(str(ident) for ident in pointers if isinstance(ident, str) and ident.strip()))
    kind = "open_rows" if newest else "narrative" if records else "other_room" if folded else ""
    return ShortageFact(kind, newest_addressed_row=newest, pointer_records=records, folded_rooms=folded, **{
        **common, "room_id": folded[0] if kind == "other_room" else str(room)}) if kind else None


# --- journal changes since an accepted wake -----------------------------------------------------------

# What a wake observes of the journal: the records that change what my memory says or keeps in
# view. A mark's release is one, with who released it: any focus, a helper included, may release
# any mark, a global one too. The import's legacy sections, gaps and activation receipt
# are standing inventory (the view's pointers), and a mark's view only changes how much of an
# observed mark is shown. A telling is one, a helper's draft and an offer named as such: an offer is drawn in no
# view and waits in no list, so this line is where a wake learns of one its parent never decided.
CHANGE_KINDS = ("page", "part", "telling", "note", "correction", "decision", "mark", "mark_release", "account", "selection")


def _read_call(record_id: Any) -> str:
    return f"memory_read(node_id='{record_id}')"


_ATTESTED = {"source": "signed in the source", "importer": "stated by the importer"}
# A transfer's facts its readers carry beside its author (``chronicle_import``): (entry key, metadata key).
TRANSFER_FACTS = (("transfer", "transfer"), ("written_at", "legacy_written_at"), ("stated_period", "stated_period"))
_UNPRINTED = frozenset({"Cc", "Cf", "Zl", "Zp"})  # control, format and line/paragraph separator characters


def quoted(value: Any) -> str:
    """Words a transfer brought (a name, a model, a title) inline as data: one JSON string literal with every line
    break, control and format character escaped, so in a header it never starts a line, a heading or a role. The
    stored value stays whole; this is only how a reader prints it."""
    return "".join(f"\\u{ord(char):04x}" if unicodedata.category(char) in _UNPRINTED else char
                   for char in json.dumps(str(value), ensure_ascii=False))


def author_byline(author: Any, *, carried: bool = False) -> str:
    """Who wrote a record, as every reader prints it: ``mind (root, task t1)``; a delegated focus's draft
    ``helper (child, task X)``; a transfer's ``source_author ("<label>"; model "<model>"; signed in the source)``
    (``stated by the importer``; an unstated field says so) or ``source_author (author unknown; model unknown)``;
    the signature of an old writer a transfer ``carried``, ``legacy_helper (recorded writer "…"; attribution "…")``:
    its own fields as data, never this installation's account of an upgrade; any other kind with its distinct
    writer, operation and attribution."""
    author = author if isinstance(author, Mapping) else {}
    kind = str(author.get("kind") or "unknown author")
    if kind == "source_author":
        if author.get("basis") not in _ATTESTED:  # neither the source nor the importer states who or which model
            return "source_author (author unknown; model unknown)"
        label = quoted(author["label"]) if author.get("label") else "author not stated"
        model = quoted(author["model"]) if author.get("model") else "not stated"
        return f"source_author ({label}; model {model}; {_ATTESTED[author['basis']]})"
    if carried:
        recorded = "; ".join(f"{key} {quoted(author[key])}" for key in ("writer", "operation", "attribution") if author.get(key))
        return f"{kind} (recorded {recorded})" if recorded else f"{kind} (nothing more recorded)"
    if kind == "mind" or kind == "helper" and isinstance(author.get("focus"), Mapping):
        return f"{kind} ({draft_signer(author)})"
    details = "; ".join(dict.fromkeys(str(author[key]) for key in ("writer", "operation", "attribution") if author.get(key)))
    return f"{kind} ({details})" if details else kind


def record_byline(record: Mapping[str, Any]) -> str:
    """``author_byline`` of a stored record: a transfer's old writer as its carried signature."""
    meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    return author_byline(record.get("author"), carried=bool(meta.get("transfer")))


def transfer_words(record: Mapping[str, Any]) -> str:
    """How a transfer came here and when its source says its words were written: date-only stays date-only,
    a time prints in ``minute``s, and the stored value stays whole. ``''`` for any other record; ``ts`` is the local
    publication, never the source's date; who ran it is ``quoted``."""
    meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
    moved = meta.get("transfer") if isinstance(meta.get("transfer"), Mapping) else {}
    if not moved:
        return ""

    def named(key: str, missing: str) -> str:
        return quoted(moved[key]) if moved.get(key) else missing

    written = meta.get("legacy_written_at")
    if written and not (isinstance(written, str) and _ISO_DATE.fullmatch(written)):
        written = minute(written)
    return (f"transferred {str(record.get('ts') or '')[:10] or 'date not recorded'} by "
            f"{named('operator', 'operator not recorded')} with {named('tool', 'tool not recorded')}, "
            f"task {named('task_id', 'not recorded')}; written {written or 'date not stated'}")


def _change_line(record: Mapping[str, Any], released: Optional[Mapping[str, Any]] = None) -> str:
    """One journal record as a line of text: what it is, whose, and the exact reads of it and its target.

    ``released`` is the mark a ``mark_release`` takes away; its scope says where the release acts.
    """
    kind, author = str(record.get("kind")), record.get("author")
    covers = record.get("covers") if isinstance(record.get("covers"), Mapping) else {}
    helper = isinstance(author, Mapping) and author.get("kind") == "helper"
    offer = kind == "telling" and bool((record.get("metadata") or {}).get("candidate"))  # it takes nothing until accepted
    draft = " offer" if offer else " draft" if kind in ("page", "part", "telling") and helper else ""
    scoped = record if kind == "mark" else released if isinstance(released, Mapping) else {}
    where = "global" if scoped.get("scope") == "global" else f"in room {record.get('room_id')}"
    rows, members = covers.get("count", len(covers.get("rows") or ())), len(covers.get("member_ids") or ())
    sources, replaced = len(record.get("sources") or ()), len(record.get("replaces") or ())
    what = {"page": f"seals {rows} row{'' if rows == 1 else 's'}", "telling": _stands_over(record, offer),
            "part": f"folds {members} record{'' if members == 1 else 's'}",
            "account": f"is based on {sources} source{'' if sources == 1 else 's'} (nothing sealed or folded)",
            "selection": (f"shows the account in the common view in place of {replaced} record{'' if replaced == 1 else 's'}"
                          if record.get("shown") else "withdraws the account from the common view"),
            "decision": "accepts the draft" if record.get("accepted") else "rejects the draft",
            "correction": "corrects its target", "mark_release": "releases its target mark"}.get(kind, "")
    target = record.get("target_id")
    if kind == "mark":
        ref = record.get("target_ref") if isinstance(record.get("target_ref"), Mapping) else {}
        target = ref.get("id") if ref.get("kind") == "chronicle" else None
    return (f"- {kind}{draft} {record.get('id')} {where}, by {author_byline(author)}" + (f": {what}" if what else "")
            + f"; {_read_call(record.get('id'))}" + (f"; target {_read_call(target)}" if target else ""))


def _stands_over(record: Mapping[str, Any], offer: bool) -> str:
    """What a telling stands over, by the refs and records it recorded; an offer says that it takes nothing yet."""
    over = record.get("over") if isinstance(record.get("over"), Mapping) else {}
    rooms = over.get("rooms") if isinstance(over.get("rooms"), Mapping) else {}
    rows = sum(not str(ref).startswith("note:") for refs in rooms.values() for ref in refs)
    held = len(over.get("tellings") or ())
    what = (f"{rows} row{'' if rows == 1 else 's'} of {len(rooms)} room{'' if len(rooms) == 1 else 's'} and "
            f"{held} record{'' if held == 1 else 's'}")
    return (f"offers to stand over {what}, and takes nothing until the integrating mind accepts it" if offer
            else f"stands over {what}")


def memory_changes(root: Any, boundary: Any, gaps: set) -> Tuple[List[Tuple[str, None, str]], Any, Optional[Dict[str, Any]]]:
    """``(events, boundary to accept, window)``: the journal records written since an accepted wake.

    Each event is ``("memory_change", None, line)`` for a record of ``CHANGE_KINDS`` after the
    accepted ``{sequence, record_id}``, in publication order; source dates do not order
    publication. Without an accepted position the current one is the baseline and nothing
    earlier is inventoried (the window says so). Without a journal there are no events and
    nothing is created: the boundary is sequence 0. A read failure, or an accepted position
    whose record no longer matches, is a disclosed gap and the accepted boundary stays.
    """
    empty = {"sequence": 0, "record_id": None}
    store = ChronicleStore(root)
    try:
        if not store.log_path.exists():
            if isinstance(boundary, Mapping) and boundary.get("sequence"):
                raise ValueError("accepted memory source is missing")
            return [], empty, None  # an empty install gets no memory directory or index
        records, current = store.observation_snapshot(boundary)
        window = {"lower": boundary.get("sequence") if isinstance(boundary, Mapping) else current["sequence"],
                  "upper": current["sequence"], "last_record_id": current["record_id"],
                  "basis": "accepted_sequence" if boundary is not None else "initial_baseline"}
        events = [("memory_change", None, _change_line(record, store.get(str(record.get("target_id") or ""))
                                                       if record.get("kind") == "mark_release" else None))
                  for record in records if record.get("kind") in CHANGE_KINDS]
        return events, current, window
    except Exception as exc:  # a disclosed gap beats a missing wake
        gaps.add(f"memory changes unreadable: {type(exc).__name__}; accepted sequence retained")
        lower = boundary.get("sequence") if isinstance(boundary, Mapping) else None
        return [], boundary, {"basis": "unreadable", "lower": lower}
