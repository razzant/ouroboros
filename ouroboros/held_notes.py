"""Captured heads of the global notes that claim the acting focus's situation, and of the notes their heads link."""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import asdict, dataclass, fields, replace
from inspect import signature
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping

from ouroboros import knowledge, knowledge_versions
from ouroboros.contracts.task_contract import task_input_sources
from ouroboros.markdown_source import MarkdownSource
from ouroboros.memory_view_events import situation_names
from ouroboros.section_floor import HostSection, section_views

log = logging.getLogger(__name__)
_HEADING = "## Held knowledge notes"
_HEAD_END = re.compile(rb"^## ", re.MULTILINE)
_INDEX_FIELDS = ("topic", "title", "state", "archive_error", "read_error", "parse_error")
CAPTURE_KEY = "held_note_capture"
# The start's own shelf reading for its running tail (``held_note_relay``): the publication stamp taken before the
# inventory (``context_sections``), the names, the heads with their notes and their recorded links. A tail whose stamp
# still equals it reads nothing more. A reading that left something unread (``unread_shelf``) dates this view's heads
# but stands for no names, so the first tail reads the shelf again. This process only, never saved.
SEED_ATTR = "_held_note_seed"
UNCLAIMED_ROOM = "unclaimed_room"  # the section id of ``_unclaimed_room``'s line: no head, so never ``held_note:…``


@dataclass(frozen=True, eq=False, repr=False)
class HeldNoteSection(HostSection):
    """One entry within the held-notes section, with its captured window forms."""

    topic: str = ""
    revision: str = ""
    window_label: str = ""  # the label backed by a verified revision
    summary: str = ""
    outline_has_summary: bool = False
    index_has_summary: bool = False
    source_chars: int = 0
    index_row: Mapping[str, Any] | None = None
    reader_restriction: str = ""
    carried_by: tuple[str, ...] = ()  # the held heads linking a note no claim of its own holds here: it yields first
    matched: tuple[str, ...] = ()  # the names its own claims hold here: this capture's alone, neither saved nor hashed

    def __new__(cls, section_id, full_text, *_args, **_kwargs):
        return super().__new__(cls, section_id, full_text)

    def __getnewargs__(self):
        return (*super().__getnewargs__(), self.topic, self.revision, self.window_label,
                self.summary, self.outline_has_summary, self.index_has_summary, self.source_chars, self.index_row,
                self.reader_restriction, self.carried_by)

    @classmethod
    def restored(cls, entry: Mapping, carried: Mapping) -> HeldNoteSection:
        """A saved entry, read by the fields this build knows (a capture a later build saved resumes here too), with
        its carriers from the entry, else from the map ``continuation_capture`` keeps beside the entries."""
        known = {item.name: entry[item.name] for item in fields(cls) if item.name in entry}
        return cls(**{**known, "carried_by": tuple(entry.get("carried_by") or carried.get(entry["section_id"], ()))})

    def with_index(self, row: Mapping, navigation: Mapping) -> HeldNoteSection:
        """Locate the authored summary in either captured form of the index."""
        same = row.get("summary") == self.summary and row.get("state") == "active"
        outline = navigation.get("outline", False) and same and knowledge.outline_keeps_summary(row.get("type"))
        resident = same if navigation.get("whole") else outline
        index_row = self.index_row
        if row:
            index_row = {key: row[key] for key in _INDEX_FIELDS if key in row}
            index_row["type"] = "person" if knowledge.outline_keeps_summary(row.get("type")) else None
            index_row["summary"] = row.get("summary") if isinstance(row.get("summary"), str) else None
        return replace(self, operative_view=self._summary_view(resident), outline_has_summary=outline,
                       index_has_summary=resident, index_row=index_row)

    def recheck_reader(self, ctx: Any, root: Path) -> HeldNoteSection:
        if not self.reader:
            return self
        restriction = _reader_restriction(ctx, root, self.topic, self.revision, self.source_chars)
        if restriction == self.reader_restriction:
            return self
        previous = _reader_line(self.reader, self.reader_restriction)
        prefix = (self.window_label.removesuffix(_reader_line(self.reader, "")) if self.window_label else
                  self.full_text.rsplit("\n", 1)[0].removesuffix(previous))  # the overview ends with one reference line
        return replace(self, full_text=prefix + _reader_line(self.reader, restriction) +
                       self.full_text[len(prefix) + len(previous):], operative_view=None,
                       reader_restriction=restriction)

    @property
    def available_window_label(self) -> str:
        return "" if self.reader_restriction else self.window_label

    def summary_is_resident(self, addressed: Mapping) -> bool:
        return self.outline_has_summary if "knowledge_index" in addressed else self.index_has_summary

    def _summary_view(self, resident: bool) -> str | None:
        if not (label := self.available_window_label) or not self.summary.strip():
            return None
        marker = "[Head shortened to its authored summary for the physical window.]"
        if resident:
            return f"{label}\n\n{marker} The summary is in the knowledge index."
        return f"{label}\n\n{self.summary}\n\n{marker}"

    def summary_saves(self, addressed: Mapping) -> bool:
        """Whether the summary form, as ``addressed`` places the summary, is shorter than the whole entry."""
        from ouroboros.memory_floor import view_tokens

        summary = self.view_for_receipt({}, addressed)
        return summary is not None and view_tokens(summary) < view_tokens(self.full_text)

    def view_for_receipt(self, row: Mapping, addressed: Mapping) -> str | None:
        if row.get("held_note_form") == "reader":  # a carried head no summary shortens takes it first (head_steps)
            why = (" at the physical window's emergency floor" if not self.carried_by or self.summary_saves(addressed)
                   else ": its summary form saves no room" if self.summary.strip()
                   else " for the physical window: this note has no authored summary")
            return f"{label}\n\n[Head omitted{why}.]" if (label := self.available_window_label) else None
        return self._summary_view(self.outline_has_summary) if "knowledge_index" in addressed else self.operative_view

    def window_receipt(self, form: str) -> dict:
        return {"section_id": self.section_id, "held_note_form": form, "reader": self.reader,
                "source_ref": {"kind": "knowledge_version", "revision": self.revision,
                               "read": {"tool": "knowledge_read", "arguments": {
                                   "topic": self.topic, "scope": "global", "version": self.revision}}}}


def frame_key(mode: str, owner: str, window: int, record: Any, reserve: int, ratio: float, request_tokens: int) -> list:
    """The mode, its physical frame and the uncut request price used to fit it."""
    if record and record.usable is not None:
        window = replace(record, reserve=reserve).total_equivalent
    return [mode, owner, window, record.boundary if record else None, reserve, ratio, request_tokens]


def can_replay_frame(core: Any, saved: list, current: list, receipts: Mapping) -> bool:
    if saved != current or any(not part.available_window_label for part in core.dynamic_sections
                               if isinstance(part, HeldNoteSection) and part.section_id in receipts):
        return False
    if index_receipt := receipts.get("knowledge_index"):
        index = next(part for part in core.dynamic_head_sections if part.section_id == "knowledge_index")
        return index_receipt["source_ref"]["sha256"] == hashlib.sha256(index.full_text.encode("utf-8")).hexdigest()
    return True


def restored_capture(state: Mapping) -> dict:
    """The continuation's held-note capture, with the book maps its Low projection or last accepted Low view held as
    Body Map parts list (``book_maps``: receipts ``section_floor.replay_book_maps`` keeps at the current full Map) and
    whether its saved view declared the common opening a cached send may move (``section_floor._system_blocks``), and
    what of its tools' texts had stepped aside (``start_frames.TOOL_FRAMES``)."""
    from ouroboros.llm_messages import COMMON_HEAD_KEY
    from ouroboros.memory_floor import BOOK_MAPS

    capture = dict(state.get(CAPTURE_KEY) or {"entries": state.get("held_note_sections", [])})
    shown = ((state.get("messages") or [{}])[0] or {}).get("content")
    capture["common_head"] = isinstance(shown, list) and any(
        isinstance(block, dict) and COMMON_HEAD_KEY in block for block in shown)
    if frame := state.get("tool_frame"):  # its short tool list and the map that describes the rest return together
        capture["tool_frame"] = frame
    if "book_maps" not in capture:
        observed = (state.get("context_observations") or {}).get("_last_context_observation") or {}
        if observed.get("memory_mode") == "low":
            rows = (observed.get("memory_facts") or {}).get("host_sections_addressed") or ()
            capture["book_maps"] = [row for row in rows if row.get("section_id") in BOOK_MAPS]
    if capture["entries"]:
        return {**capture, "messages": state.get("messages"), "tool_schemas": state.get("tool_schemas")}
    return capture


def continuation_capture(plan: Any, mode: str | None) -> dict:
    """Carry the sent forms, their captured index and overview, and ``low_projection``'s chapter-list receipts in the
    ordinary continuation. An entry holds only the fields a build since P1 restores, which refuses any other key;
    carriage stands beside the entries, only where a head is carried, so a work saved here still resumes after a Rollback."""
    from ouroboros.context_budget import context_mode_limits
    from ouroboros.memory_floor import BOOK_MAPS

    core = getattr(plan, "core", None)
    entries = [part for part in getattr(core, "dynamic_sections", ()) if isinstance(part, HeldNoteSection)]
    low_facts = getattr(getattr(plan, "low_projection", None), "memory_facts", None) or {}
    book_maps = [row for row in low_facts.get("host_sections_addressed", ())
                 if row.get("section_id") in BOOK_MAPS and not row.get("predicted")]
    if not entries:
        return {CAPTURE_KEY: {"entries": [], "book_maps": book_maps}} if book_maps else {}
    mode = mode if mode in {"max", "low", "nano"} else plan.initial_mode
    companions = {}
    if any(part.topic == knowledge.OVERVIEW_TOPIC for part in entries):
        companions["shared_understanding"] = asdict(core.dynamic_head_sections[0])
    _, reserve = context_mode_limits(mode, plan.preferred_mode, plan.output_reserve_tokens,
                                     working_reserve_tokens=plan.working_reserve_tokens)
    projection = plan.projection(mode)
    facts = projection.memory_facts
    request_tokens = facts.get("held_note_request_tokens")
    carried = {part.section_id: list(part.carried_by) for part in entries if part.carried_by}
    return {CAPTURE_KEY: {
        "entries": [{key: value for key, value in asdict(part).items() if key not in ("carried_by", "matched")}
                    for part in entries],
        **({"carried": carried} if carried else {}), **({"book_maps": book_maps} if book_maps else {}),
        "companions": companions,
        "frame": frame_key(mode, plan.preferred_mode, plan.window_tokens, plan.window_record, reserve,
                           projection.calibration_ratio, request_tokens) if request_tokens is not None else None,
        "receipts": [row for row in facts.get("host_sections_addressed", ())
                     if row.get("held_note_form") or row["section_id"] == "knowledge_index"],
    }}


# Stands after the heads a helper holds, native or external; the reader line of a head an external session receives.
HELPER_NOTE = ("[Host: the held notes above are my working notes, my account and not evidence: apply their facts, but "
               "do not quote or copy them into code, commits, files or messages, and report any contradiction.]")
EXTERNAL_READER = "an external session cannot call knowledge_read."
LATE_LETTER_LOCAL = "this turn considers a late letter locally and may call no tool but finish_task."


def claimed_topics(root: Path, names: tuple[str, ...], inventory: tuple | None = None,
                   claims: Mapping | None = None) -> list[str]:
    """The topics of the active global notes whose recorded claims (``knowledge.active_claims``) name one of ``names``."""
    if names and claims is None:
        claims = knowledge.active_claims(root, inventory=inventory)
    return sorted({address.topic for name in names for address in (claims or {}).get(name, ())})


def carried_situation(ctx: Any, root: Path, *, declared: bool) -> tuple[dict, str]:
    """``({CARRIED_NAMES: names}, the parent's line)`` for a helper this work schedules, ``({}, "")`` when this work
    has no names to pass. The names travel whether or not a claim names them yet: a claim or a link written while the
    helper waits or runs reaches it by them, and its view reads my room. Names that hold a place carry the place
    revision this work was admitted under beside them (``memory_view_events.admitted_place_revision``): connecting that
    place again ends what the helper hears by them, as it ends this work's. Where this install records no claim now
    (or its claims cannot be read), or this work carries its own names apart already, they go apart from the helper's
    view (``CARRIED_NAMES_ONLY``): its room and marks stay what they were without names. The line names the notes that
    claim them now (a queued helper reads their heads, at their revisions then, in its own start); an install that
    records no claim says nothing."""
    from ouroboros.memory_view_events import (CARRIED_NAMES, CARRIED_NAMES_ONLY, CARRIED_PLACE_REVISION,
                                              admitted_place_revision, helper_names, names_only)

    try:
        names = helper_names(ctx, root)
    except (OSError, ValueError):  # an unreadable registry schedules the helper as before, without names
        log.warning("Could not read the situation names a scheduled helper would carry", exc_info=True)
        return {}, ""
    if not names:
        return {}, ""
    carried: dict = {CARRIED_NAMES: list(names)}
    revision = admitted_place_revision({"metadata": getattr(ctx, "task_metadata", None)})
    if revision is not None and any(name.startswith("place:") for name in names):
        carried[CARRIED_PLACE_REVISION] = revision
    try:
        claims = knowledge.active_claims(root)
        topics = ", ".join(claimed_topics(root, names, claims=claims)) or "none"
    except (OSError, ValueError):
        claims, topics = None, "not readable now"
    if not claims or names_only({"metadata": getattr(ctx, "task_metadata", None)}):
        carried[CARRIED_NAMES_ONLY] = True
    if claims == {}:
        return carried, ""
    holds = ("its input is declared, so it holds no head and hears no linked source" if declared else
             "it holds the heads of the notes that claim them and of the notes their heads link, read at its start; "
             "run here, it then hears their head changes and the new rows of the sources they link to its exact "
             "room; an external session hears nothing while it runs, and each of its starts, new or continued, "
             "can carry eligible linked rows whole. Only a fresh ASK start checks a matching catalog text limit: "
             "it refuses with ranges rather than cutting rows; otherwise the engine can refuse the complete input")
    return carried, (f"\nheld notes: the child carries my situation names ({', '.join(names)}); "
                     f"{holds} (claiming now: {topics}).")


def sent_heads(entries: list[HeldNoteSection]) -> list[dict]:
    """Each head an external session receives whole (its reader ``EXTERNAL_READER``), by address and revision, a
    zero-character one (a note that starts with ``## ``) included; the overview stands as a reference, no head."""
    line, heads = _reader_line("", EXTERNAL_READER) + "\n\n", []
    for part in entries:
        _label, after_reader, head = part.full_text.partition(line)
        if after_reader:
            heads.append({"topic": part.topic, "revision": part.revision, "chars": len(head), "text": head})
    return heads


def note_head(source: MarkdownSource) -> str:
    """Read physical lines of the body, using the Markdown parser's fenced ranges."""
    start = cursor = source.body_span.start_byte
    end = source.body_span.end_byte
    for fence in source.code_blocks:
        if heading := _HEAD_END.search(source.raw, cursor, fence.start_byte):
            return source.raw[start:heading.start()].decode("utf-8")
        cursor = fence.end_byte
    heading = _HEAD_END.search(source.raw, cursor, end)
    return source.raw[start:heading.start() if heading else end].decode("utf-8")


def linked_heads(note: knowledge.KnowledgeNote, *,
                 strict: bool = False) -> tuple[dict[str, knowledge.KnowledgeNote], list[str]]:
    """The active global notes this note's head links, by topic, and its head's other links to a knowledge address,
    each named with why it holds nothing. The head is ``note_head``'s: a link below its first `## ` line, in a fenced
    block or in a code span is not in it (``MarkdownSource.links``); a link to the note itself, or to the overview,
    which stands in its own place, is neither. ``strict``: a target unreadable now raises instead of being named."""
    end = note.source.body_span.start_byte + len(note_head(note.source).encode("utf-8"))
    carried, unheld = {}, {}
    for link in knowledge.knowledge_links(note, before_byte=end):
        where = link.get("address")
        if where is None or (where["scope"], where["topic"]) in {(note.address.scope, note.address.topic),
                                                                  ("global", knowledge.OVERVIEW_TOPIC)}:
            continue
        if where["scope"] != "global":
            why = "project shelf"
        elif link["status"] != "present":
            why = "no such note"
        else:
            try:
                target = knowledge.read_knowledge_note(replace(note.address, topic=where["topic"]))
                why = "malformed" if target.source is None else "archived" if target.state != "active" else ""
            except (OSError, ValueError):
                if strict:
                    raise
                why = "unreadable"
            if not why:
                carried.setdefault(where["topic"], target)
                continue
        unheld.setdefault(f"{Path(where['path']).relative_to(where['canonical_root']).as_posix()} ({why})", None)
    return carried, list(unheld)


def _head_tokens(shelf: knowledge.KnowledgeAddress, topic: str, written: knowledge.KnowledgeNote | None = None) -> int | None:
    """Host tokens of one active note's head now; None where it is not active or cannot be read."""
    from ouroboros.memory_floor import view_tokens

    try:
        note = (written if written is not None and written.address.topic == topic
                else knowledge.read_knowledge_note(replace(shelf, topic=topic)))
    except (ValueError, OSError):
        return None  # the source changed or disappeared since the shelf was read
    return view_tokens(note_head(note.source)) if note.source is not None and note.state == "active" else None


def heaviest_heads(root: Path, most: int = 3) -> list[tuple[str, int]]:
    """The heaviest heads that stand whole somewhere (``standing``), by topic with their tokens as ``standing_heads``
    counts them; none from a shelf that cannot be read. No start reads it: only the occasion my body opens for my memory
    (``memory_occasion``), about as rarely as that opens."""
    shelf = knowledge.resolve_knowledge_address(root, knowledge.OVERVIEW_TOPIC, "global")
    try:
        topics = [topic for topic in standing(root) if topic != knowledge.OVERVIEW_TOPIC]
    except (OSError, ValueError):
        return []
    sizes = ((topic, _head_tokens(shelf, topic)) for topic in topics)
    return sorted(((topic, tokens) for topic, tokens in sizes if tokens), key=lambda row: (-row[1], row[0]))[:most]


def standing_heads(root: Path, names, *, written: knowledge.KnowledgeNote | None = None,
                   holding: dict[str, dict[str, list[str]]] | None = None) -> dict[str, tuple[int, int]]:
    """``(heads, host tokens)`` standing whole wherever each name is present: the head of every active global note
    whose own recorded claims hold that name, and of every one a held head links where that head's claims hold it
    (``standing``, the selection ``turn_sections`` makes), each note once; the overview, which stands in its own
    place, aside. ``written``, a note just written, counts from its own bytes; ``holding`` is ``standing(root)``
    when the caller already read it. A write receipt's measure (``memory_floor.view_tokens``, as the held heads fact
    counts); no start reads it."""
    shelf, sizes = knowledge.resolve_knowledge_address(root, knowledge.OVERVIEW_TOPIC, "global"), {}
    holding = standing(root) if holding is None else holding

    def size(topic: str) -> int | None:
        if topic not in sizes:
            sizes[topic] = _head_tokens(shelf, topic, written)
        return sizes[topic]

    found = {}
    for name in names:
        held = [tokens for topic, holders in holding.items() if topic != knowledge.OVERVIEW_TOPIC
                and any(name in held_by for held_by in holders.values()) and (tokens := size(topic)) is not None]
        found[name] = (len(held), sum(held))
    return found


def tool_restriction(ctx: Any, tool: str, args: Mapping[str, Any]) -> tuple[dict, str]:
    """``(the arguments this actor's call of ``tool`` binds, why it may not make that call, or "")``: an actor without
    the tool (``held_reader_unavailable``: ``EXTERNAL_READER``), a turn that considers a late letter locally, its
    Presence argument bindings, the capability guard and the workspace mode. The actor's own grant, never an audience;
    a caller compares the bound arguments with its own where it needs that exact call."""
    from ouroboros.tool_access_paths import workspace_mode_block_reason
    from ouroboros.tools.registry_core import _presence_bound_args
    from ouroboros.tools.registry_guards import _capability_resource_guard_result

    if unavailable := getattr(ctx, "held_reader_unavailable", ""):
        return dict(args), unavailable
    if getattr(ctx, "_late_report_ref", "") and tool != "finish_task":
        # The dispatcher runs nothing else in such a turn (``extension_late_result.local_finish_call``, a module of
        # skills this one does not import); the same host fact decides here, as for its schemas (``tool_policy``).
        return dict(args), LATE_LETTER_LOCAL
    bound, refusal = _presence_bound_args(ctx, tool, dict(args))
    if refusal:
        return bound, refusal
    if denied := _capability_resource_guard_result(ctx, tool, bound):
        return bound, denied.text
    try:
        if problem := workspace_mode_block_reason(ctx):
            return bound, f"Workspace restriction ({problem})."
    except (OSError, TypeError, ValueError):
        return bound, "The workspace restriction could not be read."
    return bound, ""


def version_reader(ctx: Any, root: Path, topic: str, revision: str, length: int) -> str:
    """The exact reader of one whole version of a global note that this actor may call, or ``""``."""
    if _reader_restriction(ctx, root, topic, revision, length):
        return ""
    return f"knowledge_read(topic={topic!r}, scope='global', version={revision!r})"


def _reader_restriction(ctx: Any, root: Path, topic: str, revision: str, length: int) -> str:
    from ouroboros.tools.knowledge import _address, _knowledge_read, _range

    bound, refusal = tool_restriction(ctx, "knowledge_read", {"topic": topic, "scope": "global", "version": revision})
    if refusal:
        return refusal
    try:
        call = signature(_knowledge_read).bind(ctx, **bound)
        call.apply_defaults()
        effective = call.arguments
        address = _address(ctx, effective["topic"], effective["scope"])
        start, end, _ = _range(length, effective["start_char"], effective["end_char"])
        if (address.canonical_root == root.resolve() and address.scope == "global" and address.topic == topic
                and effective["version"] == revision and effective["view"] in ("note", None, "")
                and effective["fingerprint"] in (None, "") and (start, end) == (0, length)):
            return ""
    except (OSError, TypeError, ValueError):
        pass
    return "Presence argument bindings do not request the complete note at this address and revision."


def _reader_line(reader: str, restriction: str) -> str:
    return f"Exact reader unavailable: {restriction}" if restriction else f"Exact reader: {reader}"


def _label_title(note: knowledge.KnowledgeNote, head: str) -> str:
    """The YAML title, else an H1 the head itself carries, else the topic: never a heading below the head."""
    value = note.metadata.get("title")
    if isinstance(value, str) and value.strip():
        return value
    start = note.source.body_span.start_byte
    end = start + len(head.encode("utf-8"))
    return next((heading.title for heading in note.source.headings
                 if heading.level == 1 and start <= heading.span.start_byte < end), note.address.topic)


def _reasons(carriers: tuple, unheld: tuple) -> str:
    """The label lines naming each held head that links this note, and under a carrier its head links held nowhere."""
    return "".join(f"Linked from the head of {title} (memory/knowledge/{topic}.md), held by "
                   + ", ".join(repr(name) for name in names) + "\n" for topic, title, names in carriers) + (
        f"Linked from this head, not held: {', '.join(unheld)}\n" if unheld else "")


def _entry(note: knowledge.KnowledgeNote, matched: list[str], *, first: bool, ctx: Any,
           carriers: tuple = (), unheld: tuple = (), read_only: bool = False) -> HeldNoteSection:
    topic, revision, head = note.address.topic, note.revision, note_head(note.source)
    names = ", ".join(repr(name) for name in matched)
    label = (f"{_HEADING}\n\n" if first else "") + (
        f"### {_label_title(note, head)}\n\nGlobal note: memory/knowledge/{topic}.md\n"
        + (f"Matched claims: {names}\n" if matched else "") + _reasons(carriers, unheld) + f"Revision: {revision}\n")
    reader = f"knowledge_read(topic={topic!r}, scope='global', version={revision!r})"
    length = len(note.text)
    restriction = _reader_restriction(ctx, note.address.canonical_root, topic, revision, length)
    if not restriction and not read_only:
        try:
            knowledge_versions.retain_held_version(note, revision)
        except OSError:
            log.warning("Could not retain held note %s at %s", topic, revision, exc_info=True)
            restriction = "This revision could not be retained and is unavailable in the journal."
    if restriction:
        reader = ""
    label += _reader_line(reader, restriction)

    window_label = ""
    if topic == knowledge.OVERVIEW_TOPIC:
        full = label + "\nShared understanding reference."
    else:
        full = label + "\n\n" + head
        if reader:
            window_label = label
    return HeldNoteSection("held_note:" + topic, full, reader=reader, topic=topic, revision=revision,
                           window_label=window_label, summary=note.summary, source_chars=length,
                           carried_by=() if matched else tuple(carrier for carrier, _title, _names in carriers),
                           matched=tuple(matched))


def unread_shelf(inventory: tuple | None, gaps: Any) -> bool:
    """Whether one listing left part of the shelf unread: it failed (``None``), skipped a folder (``gaps``) or could not
    open a note, any of which may hide a claim. Bytes that do not decode were read: they are that note's own state."""
    return inventory is None or bool(gaps) or any(
        row.get("read_error") not in (None, "", "UnicodeDecodeError") for row in inventory)


def room_opening(env: Any, view: Any, task: Mapping[str, Any]) -> bool:
    """Whether this start opens its Project room.

    Two records prove an opening. ``start_task`` registered the room for this work on my human's order: ``_room_made``,
    kept with the queue row, still names the room the work is admitted to. Or the first row the room holds is my human's
    own message that started this turn (``opening_owner_turn``), which cannot tell the room's age: one registered long
    ago and never used opens here too."""
    if view.spec.role != "integrator" or not task.get("project_id"):
        return False
    made, admitted = task.get("_room_made") or {}, (task.get("_project_admission") or {}).get("project") or {}
    if str(made.get("chat_id")) == view.spec.room_id and made == {key: admitted.get(key) for key in made}:
        return True
    from ouroboros.context_input_selection import opening_owner_turn

    typed_here = task.get("_is_direct_chat") and str(task.get("chat_id")) == view.spec.room_id  # the room it names
    return bool(typed_here and opening_owner_turn(env, view, task))


def _unclaimed_room(root: Path, room_id: str, inventory: tuple) -> str:
    """The host's line where no active note claims the room this start opens (``room_opening``), else ``""``.

    It states the start's own whole listing, never that a note should claim the room or which one. A claim acts only
    where a note's text and its record both name it, so a room no active text names is unclaimed whatever the records
    hold. An active note naming it without a record leaves it unsaid, as does a note whose metadata cannot be read; an
    archived one claims nothing. An install where no claim of anything stands (its own-time note was never seeded and
    no note was carried anywhere) does not use claims yet: its starts hear nothing of them."""
    name = f"room:{room_id}"
    unsaid = any(row.get("read_error") or row.get("parse_error") or row.get("archive_error")
                 or (row.get("state") == "active" and name in (row.get("claims") or ())) for row in inventory)
    if unsaid or not knowledge.active_claims(root, inventory=inventory):
        return ""
    return f"[Host: No active global note claims {name} at this start.]"


def turn_sections(root: Path, task: Mapping[str, Any], spec: Any, navigation: Mapping,
                  *, ctx: Any = None) -> list[HostSection]:
    """Select recorded global claims from the same inventory the knowledge index used, and say where none names the
    room this start opens (``_unclaimed_room``); a declared input holds none."""
    if task_input_sources(task) == "declared":
        return []
    inventory = navigation.get("inventory", ())
    if (captured := getattr(ctx, "_held_note_capture", None)) is not None:
        if not captured["entries"]:
            return []
        rows, carried = {row["topic"]: row for row in inventory}, captured.get("carried") or {}
        return [HeldNoteSection.restored(entry, carried).recheck_reader(ctx, root)
                .with_index(rows.get(entry["topic"], {}), navigation) for entry in captured["entries"]]

    names = navigation["names"] if "names" in navigation else situation_names(task, spec.room_id)
    work = ctx
    if ctx is None:
        from ouroboros.contracts.task_contract import build_task_contract

        ctx = SimpleNamespace(drive_root=root, task_metadata=task.get("metadata") or task,
                              task_contract=build_task_contract(dict(task)), project_id=task.get("project_id"))
    if navigation.get("read_only"):
        # Quote the ordinary reader's wire spelling for the meter. This projection is never delivered to a mind.
        return [entry for entry, _ in held_selection(root, names, inventory, navigation, ctx, strict=True)]
    whole = not unread_shelf(navigation.get("inventory"), navigation.get("gaps"))
    try:
        pairs = held_selection(root, names, inventory, navigation, ctx, strict=True)
        recorded = recorded_links(pairs, strict=True)
    except (OSError, ValueError):
        pairs, recorded, whole = held_selection(root, names, inventory, navigation, ctx), [], False
    entries, stamp = [entry for entry, _note in pairs], navigation.get("publication")
    if work is not None and stamp is not None and stamp == _stamp_now(root):
        # No write stood between the stamp and these reads: they are one shelf. What they left unread is unknown, never
        # absent: the seed then names no situation it stands for, and the first tail reads it again under the lock.
        setattr(work, SEED_ATTR, {"stamp": stamp, "names": tuple(names) if whole else (), "pairs": pairs,
                                  "recorded": recorded})
        if whole and navigation.get("opens") and (line := _unclaimed_room(root, spec.room_id, inventory)):
            entries.append(HostSection(UNCLAIMED_ROOM, line if entries else f"{_HEADING}\n\n{line}"))
    return entries


def chosen_note_unheld(task: Mapping[str, Any], core: Any) -> dict[str, Any]:
    """The existing source-unavailable refusal where this start was accepted with a note linked to its room
    (``_opening_claim``, kept with the queue row) and the view captured for its first request does not hold that note
    by its recorded claim of that room (``matched``), else ``{}``.

    That one capture decides: an edit that kept the link goes with its new head; a link withdrawn, a note archived or
    unreadable meanwhile never lets the work begin unnoticed, and the note stays as its last writer left it. Nor does
    another hold stand in for it: a head's link (``carried_by``) brings the note without the pages its own head links,
    and a second name, such as the place the start came from, keeps it for that name's reason. A retry with no saved
    work sends the first request itself and is asked too (``governing_continuation``): the loop saves before it sends.
    Saved work goes on with the heads it captured, and a link withdrawn since is ordinary; a move leaves the choice
    behind."""
    from ouroboros.owner_wait import governing_continuation

    chosen = task.get("_opening_claim") or {}
    if (not chosen or core.delegated_focus or governing_continuation(task)
            or str(chosen["chat_id"]) != core.memory_view.spec.room_id
            or any(isinstance(part, HeldNoteSection) and part.topic == chosen["topic"]
                   and f"room:{chosen['chat_id']}" in part.matched for part in core.dynamic_sections)):
        return {}
    topic, room = chosen["topic"], f"room:{chosen['chat_id']}"
    return {"reason_code": "authority_source_unavailable",
            "source": {"kind": "knowledge_note", "path": f"memory/knowledge/{topic}.md"},
            "human_label": f"this start with its chosen note {topic!r}",
            "detail": (f"The view captured for its first request does not hold that note in {room} by its own claim: "
                       "since it was linked, the claim was withdrawn, the note was archived, or it cannot be read now. "
                       f"This start sent no request; the note stays as it is. Link a note to {room} again or choose "
                       f"none, then start anew with start_task(project_id={str(task.get('project_id') or '')!r})."),
            "recovery_choices": ["retry_after_source_recovery", "start_explicit_fresh_task"]}


def pin_publication(address: Any, capture: dict | None) -> None:
    """The global shelf's publication stamp (``capture["publication"]``), taken once before a start reads that shelf
    and under its writers' lock: a writer journals its capture before it replaces the note, both under that lock, so
    no write is half done at it. ``None`` without a shelf or when unreadable; the first tail then reads it itself."""
    if capture is None or "publication" in capture:
        return
    capture["publication"] = None
    try:
        if address.shelf.is_dir():
            with knowledge.knowledge_write_lock(address.shelf):
                capture["publication"] = knowledge_versions.publication_view_stamp(address)
    except OSError:
        pass


def _stamp_now(root: Path) -> Any:
    """The shelf's publication stamp now (``None`` unread). Equal to the pinned one after the start's selection, no
    write stood between them (any write's journal row moves it), so that stamp dates that selection."""
    try:
        return knowledge_versions.publication_view_stamp(
            knowledge.resolve_knowledge_address(root, knowledge.OVERVIEW_TOPIC, "global"))
    except OSError:
        return None


def recorded_links(pairs: list, *, strict: bool = False, unread: list | None = None) -> list[tuple[str, list]]:
    """``[(topic, the source entries its last publication recorded)]`` of each held note whose text writes any
    (``knowledge_versions.recorded_sources``), the overview too: how its head is shown does not change what it links.
    ``strict``: an unreadable record raises; with ``unread``, a caller's list, its note is named there instead as
    ``(topic, error name)`` and the other notes' links go on."""
    found = []
    for _entry, note in pairs:
        if not note.metadata.get("sources"):
            continue
        try:
            found.append((note.address.topic, knowledge_versions.recorded_sources(
                note.address.shelf, note.address.topic, note.metadata.get("sources"), strict=strict)))
        except (OSError, ValueError) as exc:
            if unread is None:
                raise
            unread.append((note.address.topic, type(exc).__name__))
    return found


def held_selection(root: Path, names, inventory: tuple, navigation: Mapping, ctx: Any, *, strict: bool = False,
                   unread: list | None = None) -> list[tuple[HeldNoteSection, knowledge.KnowledgeNote]]:
    """The heads ``names`` hold on this shelf now, each with the note read for it: the start's selection, which a
    running work's tail repeats (``held_note_relay``) to hear what changed since its capture. ``strict``: a claim
    record, a held note or a linked head unreadable now raises, never reads as no longer held. Only the records of
    notes whose text claims one of ``names`` are read: no other record can hold a head for them. ``unread``, a
    caller's list: a claim record or held note unreadable now names its note there as ``(topic, error name)``, held
    or not unknown, and the other heads go on; a linked head unreadable now is named in its carrier's label."""
    names = tuple(names)
    wanted = frozenset(names)
    claims = _claims(root, tuple(row for row in inventory if not wanted.isdisjoint(row.get("claims") or ())),
                     strict, unread)
    matches: dict[knowledge.KnowledgeAddress, list[str]] = {}
    for name in names:
        for address in claims.get(name, ()):
            matches.setdefault(address, []).append(name)
    if not matches:
        return []
    rows = {row["topic"]: row for row in inventory}
    bodies = navigation.get("bodies", {})
    held = []
    for address in sorted(matches, key=lambda item: item.topic):
        try:
            note = navigation.get("overview") if address.topic == knowledge.OVERVIEW_TOPIC else None
            if note is None:
                note = knowledge.read_knowledge_note(address, captured=bodies.get(address))
        except (ValueError, OSError) as exc:
            if unread is not None:
                unread.append((address.topic, type(exc).__name__))
                continue
            if strict:
                raise
            continue  # the source changed or disappeared between navigation and capture
        if note.source is None or note.state != "active":
            continue
        written = set(knowledge_versions.claim_names(note.metadata.get("claims")))
        matched = [name for name in matches[address] if name in written]
        if note.revision != rows[address.topic].get("revision"):
            current = _claims(root, (knowledge.note_descriptor(note),), strict, unread)
            matched = [name for name in matched if address in current.get(name, ())]
        if matched:
            held.append((note, matched))
    return _with_links(held, rows, navigation, ctx, strict and unread is None)


def _claims(root: Path, rows: tuple, strict: bool, unread: list | None) -> dict[str, list[knowledge.KnowledgeAddress]]:
    """``knowledge.active_claims`` of ``rows``; with ``unread``, each record read by itself, one unreadable now named
    there as ``(topic, error name)`` while the others are read, never read again leniently."""
    if unread is None:
        return knowledge.active_claims(root, inventory=rows, strict=strict)
    found: dict[str, list[knowledge.KnowledgeAddress]] = {}
    for row in rows:
        try:
            part = knowledge.active_claims(root, inventory=(row,), strict=True)
        except (OSError, ValueError) as exc:
            unread.append((row["topic"], type(exc).__name__))
            continue
        for name, addresses in part.items():
            found.setdefault(name, []).extend(addresses)
    return found


def _with_links(held: list, rows: Mapping, navigation: Mapping, ctx: Any, strict: bool = False) -> list[tuple]:
    """The claimed heads in address order, then the active global notes their heads link, one hop: a linked head links
    nothing further and ``overview`` carries nothing. A note stands once and its label names every reason."""
    carriers, linked, unheld = {}, {}, {}
    for carrier, matched in held:
        if carrier.address.topic == knowledge.OVERVIEW_TOPIC:
            continue
        targets, unheld[carrier.address.topic] = linked_heads(carrier, strict=strict)
        reason = (carrier.address.topic, _label_title(carrier, note_head(carrier.source)), matched)
        for topic, note in targets.items():
            carriers.setdefault(topic, []).append(reason)
            linked.setdefault(topic, note)
    entries, read_only = [], bool(navigation.get("read_only"))
    for note, matched in held:
        topic = note.address.topic
        entry = _entry(note, matched, first=not entries, ctx=ctx, carriers=tuple(carriers.pop(topic, ())),
                       unheld=tuple(unheld.get(topic, ())), read_only=read_only)
        entries.append((entry.with_index(rows[topic], navigation), note))
    for topic in sorted(carriers):
        entry = _entry(linked[topic], [], first=not entries, ctx=ctx, carriers=tuple(carriers[topic]), read_only=read_only)
        entries.append((entry.with_index(rows.get(topic, {}), navigation), linked[topic]))
    return entries


def standing(root: Path, *, names: dict[str, list[knowledge.KnowledgeAddress]] | None = None) -> dict[str, dict[str, list[str]]]:
    """Every global note held somewhere, to what holds it: under ``""`` its own recorded claims, under each carrier's
    topic the claims of that active held note whose head links it (``linked_heads``). Reuse the writer's active names."""
    claimed: dict[knowledge.KnowledgeAddress, list[str]] = {}
    for name, addresses in (knowledge.active_claims(root) if names is None else names).items():
        for address in addresses:
            claimed.setdefault(address, []).append(name)
    held = {address.topic: {"": names} for address, names in claimed.items()}
    for address, names in claimed.items():
        try:
            carrier = knowledge.read_knowledge_note(address)
        except (OSError, ValueError):
            continue
        if carrier.source is not None and carrier.state == "active" and address.topic != knowledge.OVERVIEW_TOPIC:
            for topic in linked_heads(carrier)[0]:
                held.setdefault(topic, {})[address.topic] = names
    return held


def head_steps(sections, receipts, fits, *, form="summary"):
    """The last host forms to yield: the captured heads in address order, one at a time until ``fits``, a head only a
    link holds (``carried_by``) before every claimed one.

    In a map frame each steps to its authored summary beside its exact reader, once the physical window has left no
    index or registry it could still outline and the request with memory at its shortest forms still exceeds the
    heads' bound (``memory_floor._host_steps``); there a claimed head without a summary stays whole, while a carried one whose
    summary form saves no room (or that has none) keeps only its exact reader where that is shorter, so it still
    yields first; a head shorter than its reader form stays whole. At the emergency floor only the exact reader
    remains. A head whose reader the actor cannot open has no shorter form at either step: it stays whole.
    """
    from ouroboros.memory_floor import view_tokens  # the request estimator's own count

    addressed = section_views(sections, receipts)
    positions = {row["section_id"]: index for index, row in enumerate(receipts)}
    entries = [part for part in sections if isinstance(part, HeldNoteSection)]
    # At the emergency floor a resident summary already kept its meaning: spend the label's small saving last.
    entries.sort(key=lambda part: (form == "reader" and part.section_id in positions
                                   and part.summary_is_resident(addressed), not part.carried_by))
    saved = 0
    for part in entries:
        position = positions.get(part.section_id)
        if position is not None and (form != "reader" or receipts[position].get("held_note_form") != "summary"):
            continue
        row = part.window_receipt(form)
        short = part.view_for_receipt(row, addressed)
        if form == "summary" and part.carried_by and not part.summary_saves(addressed):  # its reader yields first
            row = part.window_receipt("reader")
            short = part.view_for_receipt(row, addressed)
        current = addressed.get(part.section_id, part.full_text)
        if short is None or (delta := view_tokens(current) - view_tokens(short)) <= 0:
            continue
        if fits(addressed):
            break
        addressed[part.section_id] = short
        if position is None:
            receipts.append({**row, "tokens_saved": delta})
        else:
            receipts[position] = {**row, "tokens_saved": receipts[position]["tokens_saved"] + delta}
        saved += delta
    return saved
