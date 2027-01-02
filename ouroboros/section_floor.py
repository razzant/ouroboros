"""Gives each section the host writes into a request a shorter form that names the saved exact text.

Host section views, exact source retention and required-book yields.

Captures use existing task source handles and their retention/promotion lifecycle,
not a second context-view store or cleanup loop. Unknown producers stay whole.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple, Union

from ouroboros.context_layout import GLOBAL_NAVIGATION, INDEX_STEPS, TIER0_ALWAYS_FULL

log = logging.getLogger(__name__)
PROTECTED = TIER0_ALWAYS_FULL

# What a receipt's ``start_room`` names when a Nano start's held-forward rooms, not its window, took the section.
NANO_RESERVES_ROOM = "nano reserves"

# Optional references stay whole beside tellings, subject to the owned Nano start's reserves.
OPTIONAL_STEPS = ("design_bible",)
# The resident Body Map where a frame may step it down to its parts and addresses (``context_layout.body_map_section``:
# every frame but the owner's Max, which holds it whole). One order in every frame below Max (BIBLE P1; ``map_test``):
# whole wherever every memory item of that frame stands at a telling or better beside it, at its parts before the
# frame's limit would put any item below one; never for a target, a desired work room or a requested saving that my
# memory at its tellings can pay (#3649, the owner's "keep both maps whole"). A cold return keeps the parts list it
# held, retaining the current full Map when a chapter changed (``replay_book_maps``). A directly required handbook's
# first request that cannot go out takes it after the optional maps (owner 23.11.2026, 1; ``yield_for_book``).
BOOK_MAPS = ("body_map",)


def reserve_memory_section(section: Union[str, HostSection]) -> bool:
    """Memory carried in an owned Nano start; a report family can keep its ordinary inventory address."""
    name = getattr(section, "report_family", "") or getattr(section, "section_id", section)
    return name.startswith("held_note:") or name in (
        "identity", "scratchpad", "memory_marks", "shared_understanding", "owner_rules", "project_workpad",
        *INDEX_STEPS, "story", "room", "program")


@dataclass(frozen=True, eq=False, repr=False)
class HostSection(str):
    """A producer's text plus its explicit window view, still usable by string callers.

    The string value is exactly ``full_text``: legacy joins, cache blocks and
    public builders keep their bytes. The frozen fields survive in ContextCore
    for fitting; plain strings enter the capture with no operative view.
    ``reader`` names the original source; relocation always reads the retained
    capture with read_file, so a later change at that source cannot change it.
    """

    section_id: str
    full_text: str
    operative_view: Optional[str] = None
    reader: str = ""

    def __new__(cls, section_id: str, full_text: str, operative_view: Optional[str] = None, reader: str = ""):
        return str.__new__(cls, full_text)

    def __getnewargs__(self):
        return self.section_id, self.full_text, self.operative_view, self.reader

    def view_for_receipt(self, row: Mapping, addressed: Mapping) -> Optional[str]:
        if self.operative_view is None:
            return None
        return relocated_text(self, row["reader"], start_room=row.get("start_room", False))


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class _ReportSection(HostSection):
    """A report label on otherwise anonymous text; excluded from the captured core identity."""

    report_family: str

    def __new__(cls, section_id, full_text, operative_view=None, reader="", *, report_family=""):
        return super().__new__(cls, section_id, full_text, operative_view, reader)


def report_text(text: str, family: str) -> HostSection:
    return _ReportSection("", text, report_family=family)


@dataclass(frozen=True, eq=False, repr=False, kw_only=True)
class BindingSection(HostSection):
    """A section with, beside its text, what that text cannot say of a task tree: the holds admission enforces on it,
    by their identities, whatever page of its notes is shown (``binds``: ``start_lease.stated_authority``), and where one
    of the shown notes ends (``notes``: ``start_lease.return_changes``)."""

    binds: Tuple[str, ...] = ()
    notes: Tuple[str, ...] = ()

    def __new__(cls, section_id, full_text, operative_view=None, reader="", *, binds=(), notes=()):
        return super().__new__(cls, section_id, full_text, operative_view, reader)


def capture_sections(parts: Iterable[str], *, prefix: str) -> tuple[HostSection, ...]:
    """Keep structural section boundaries without guessing an unknown producer's meaning."""
    from ouroboros.recorded_text import display_text

    def captured(i, part):
        if not isinstance(part, HostSection):
            return HostSection(f"{prefix}_{i}", display_text(part))
        whole = display_text(part.full_text)
        short = None if part.operative_view is None else display_text(part.operative_view)
        name = f"{prefix}_{i}" if isinstance(part, _ReportSection) and not part.section_id else part.section_id
        if whole is part.full_text and short is part.operative_view and name == part.section_id:
            return part
        return replace(part, section_id=name, full_text=whole, operative_view=short)

    return tuple(captured(i, part) for i, part in enumerate(parts))


def labelled_section(section: str, label: Callable[[str], str]) -> str:
    """Apply the same snapshot label to both forms without losing the captured metadata."""
    if not isinstance(section, HostSection):
        return label(section)
    return replace(section, full_text=label(section.full_text),
                   operative_view=None if section.operative_view is None else label(section.operative_view))


def relocated_text(section: HostSection, reader: str, *, start_room: Union[bool, str] = False) -> str:
    """``start_room``: the step paid this start's allowance while the physical window held the whole request;
    a mode name says the owner's budget for that mode framed it, ``True`` the start's own room. An empty ``reader``:
    this actor can open no pointer (``OPTIONAL_STEPS`` alone step so), and the section keeps only its
    heading and that it is unavailable to this actor: no path or reading instruction it could not follow. A reader
    that is the section's own (``section.reader``: no capture was retained for this actor) is named as the book's
    entry, beside the addresses above that hold each part's opening."""
    soft = ("the rooms a Nano start holds for memory and work" if start_room == NANO_RESERVES_ROOM else
            f"the owner's {start_room.capitalize()} mode budget" if isinstance(start_room, str) else "this start's room")
    bound = f"{soft}, not for the physical window" if start_room else "the physical window"
    if not reader:
        heading = next((line for line in section.full_text.splitlines() if line.startswith("## ")), section.section_id)
        return f"{heading}\n\n[Omitted for {bound}; unavailable to this actor.]"
    held = "each part's opening is at its address above; the book's entry" if reader == section.reader else "retained full text"
    return section.operative_view + "\n\n" + f"[Host section details omitted for {bound}; {held}: {reader}.]"


_RETAINED: contextvars.ContextVar[Optional[Dict[tuple, dict]]] = contextvars.ContextVar("start_retained_sections", default=None)


@contextlib.contextmanager
def retained_once() -> Iterator[None]:
    """One start walks the same host sections several times (Max, Low, each trial of a shorter tool list): a text this
    block has retained is not written again, which cost a store lock and a database opening each time."""
    token = _RETAINED.set({})
    try:
        yield
    finally:
        _RETAINED.reset(token)


def retain_section(section: HostSection, *, root: str, task_id: str) -> dict:
    """Capture before publishing its pointer; existing source custody owns lifetime. Inside ``retained_once`` a text
    already captured gives the same row; a failed capture is tried again."""
    from ouroboros.artifacts import store_actor_source_bytes

    held, key = _RETAINED.get(), (str(root), task_id, section.section_id, section.full_text)
    if held is not None and key in held:
        return dict(held[key])
    ref = store_actor_source_bytes(root, task_id, category="context_checkpoints",
                                   source_id="host-" + section.section_id,
                                   data=section.full_text.encode("utf-8"), extension="md")
    row = {"section_id": section.section_id, "source_ref": ref, "reader": _reader(ref)}
    if held is not None:
        held[key] = row
    return dict(row)


def predicted_section(section: HostSection, *, root: str = "", task_id: str = "") -> dict:
    """``retain_section``'s row for a fit that writes nothing: the digest-named address its capture would publish
    for these bytes (``artifacts.actor_source_reference``), so the pointer costs what it would. It holds only if
    that capture succeeds (a failed one keeps the section whole); ``predicted`` keeps it out of every sent view."""
    from ouroboros.artifacts import actor_source_reference

    ref = actor_source_reference(category="context_checkpoints", source_id="host-" + section.section_id,
                                 data=section.full_text.encode("utf-8"), extension="md")
    return {"section_id": section.section_id, "source_ref": ref, "reader": _reader(ref), "predicted": True}


def _reader(ref: Mapping[str, Any]) -> str:
    return f"read_file(root='artifact_store', path={ref['path']!r})"


def section_views(sections: Iterable[HostSection], receipts: Iterable[Mapping]) -> dict[str, str]:
    rows = {row["section_id"]: row for row in receipts}  # a receipt without the flag renders as recorded before it
    return {part.section_id: text for part in sections if part.section_id in rows
            if (text := part.view_for_receipt(rows[part.section_id], rows)) is not None}


def tokens_of(chars: int) -> int:
    """The host's estimate of a text of ``chars`` JSON-escaped characters inside a request (``view_tokens``)."""
    return max(1, (chars + 5) // 4) if chars else 0


def view_tokens(text: str) -> int:
    """The host's estimate of a text inside a request: its JSON-escaped characters / 4."""
    from ouroboros.memory_view import json_chars

    return tokens_of(json_chars(str(text))) if text else 0


def address_section(part, receipts, addressed, *, root, task_id, retain=None, start_room=False):
    """Take one host section to its shorter view, its full text retained behind a pointer; for an actor with no
    reader of a retained text (``root`` empty) the Body Map is pointed at its own source (``HostSection.reader``) and
    an optional attachment keeps only its heading, named unavailable to this actor (``relocated_text``).
    ``start_room``: what the step paid when not the physical window (``memory_floor._host_steps``). Returns tokens saved; 0 where
    the capture failed (the section stays whole) or the shorter view saves nothing."""
    if part.operative_view is None or len(part.operative_view) >= len(part.full_text):
        return 0
    row = {"section_id": part.section_id, "source_ref": None, "reader": part.reader if part.section_id in BOOK_MAPS else ""}
    if root and task_id:
        try:
            row = (retain or retain_section)(part, root=root, task_id=task_id)
        except (OSError, ValueError):
            log.warning("Host section capture unavailable; keeping %s whole", part.section_id, exc_info=True)
            return 0
    short = relocated_text(part, row["reader"], start_room=start_room)
    saved = view_tokens(part.full_text) - view_tokens(short)
    if saved <= 0:
        return 0
    addressed[part.section_id] = short
    receipts.append({**row, "tokens_saved": saved, **({"start_room": start_room} if start_room else {})})
    return saved


def optional_for_book(sections, receipts, *, root, task_id, retain=None):
    """A start whose directly required handbook would not fit beside its view: each optional attachment takes its map
    for the window, once, so the admission check runs again on a request no optional attachment holds whole."""
    receipts, addressed = list(receipts), section_views(sections, receipts)
    for part in sections:
        if part.section_id in OPTIONAL_STEPS and part.section_id not in addressed:
            address_section(part, receipts, addressed, root=root, task_id=task_id, retain=retain)
    return receipts


def yield_for_book(sections, receipts, core, *, retain=None, maps=False):
    """A required handbook's first request that cannot go out: ``receipts`` with its next yield, or None when none is
    left. Every optional attachment takes its map first (``optional_for_book``); then, with ``maps`` (an unread
    integrating Low start), the Body Map at its parts beside its retained full text (owner 23.11.2026, 1). Memory,
    mode, schemas, reserves and the book stay as chosen."""
    root, task_id = core.section_root, core.section_task_id
    stepped = optional_for_book(sections, receipts, root=root, task_id=task_id, retain=retain)
    if len(stepped) == len(receipts) and maps:
        stepped = lowered_maps(sections, core, stepped, retain=retain)
    return stepped if len(stepped) > len(receipts) else None


def lowered_maps(sections, core, receipts, *, retain=None):
    """``receipts`` with the Body Map at its parts and addresses beside its retained full text: the step a measured
    recount takes before any of my memory goes below a telling (BIBLE P1), all the ``books`` rung of a refusal has to
    give, a refused first send's lowered frame, and a required handbook's last yield. A start's own frame decides
    by ``map_test``. Unchanged where the Map has no shorter form here or this actor has neither a reader of a
    retained text nor the Map's own source reader; a failed capture keeps the Map whole."""
    root, task_id = core.section_root, core.section_task_id
    stepped, addressed = list(receipts), section_views(sections, receipts)
    for name in BOOK_MAPS:
        part = next((part for part in sections if part.section_id == name), None)
        if part is not None and name not in addressed and (root and task_id or part.reader):
            address_section(part, stepped, addressed, root=root if task_id else "", task_id=task_id, retain=retain)
    return stepped


def replay_book_maps(sections, saved, core, *, retain=None):
    """The parts list a cold return's Low projection or accepted Low view held (``held_notes.restored_capture``).
    An unchanged Map reuses its verified retained source without writing; when its text changed (or its handle is
    absent here), the current full Map is retained behind a fresh reader so the short list points to the current Map."""
    from ouroboros.artifacts import read_actor_source_bytes

    root, task_id = core.section_root, core.section_task_id
    maps = {part.section_id: part for part in sections
            if part.section_id in BOOK_MAPS and part.operative_view is not None and len(part.operative_view) < len(part.full_text)}
    kept, seen = [], set()
    for row in saved.get("book_maps", ()) if root and task_id else ():
        name = row.get("section_id") if isinstance(row, Mapping) and not row.get("predicted") else None
        if name not in maps or name in seen:
            continue
        part, expected, current = maps[name], predicted_section(maps[name]), None
        if retain is None and (row.get("source_ref"), row.get("reader")) == (expected["source_ref"], expected["reader"]):
            try:
                read_actor_source_bytes(root, task_id, row["source_ref"])
                current = {"section_id": name, "source_ref": row["source_ref"], "reader": row["reader"]}
            except (OSError, ValueError):
                current = None
        if current is None:
            try:
                current = (retain or retain_section)(part, root=root, task_id=task_id)
            except (OSError, ValueError):
                log.warning("Book map replay capture unavailable; keeping %s whole", name, exc_info=True)
                continue
        start_room = row.get("start_room", False)
        tokens = view_tokens(part.full_text) - view_tokens(relocated_text(part, current["reader"], start_room=start_room))
        if tokens > 0:
            seen.add(name)
            kept.append({**current, "tokens_saved": tokens, **({"start_room": start_room} if start_room else {})})
    return kept


def render_sections(sections: Iterable[HostSection], fallback: str, addressed: Mapping[str, str]) -> str:
    parts = tuple(sections)
    return "\n\n".join(addressed.get(part.section_id, part.full_text) for part in parts) if parts else fallback


def rendered_texts(core: Any, addressed: Mapping[str, str]) -> Any:
    """The core with its captured texts as sent under ``addressed``: a measure of parts reads what the request carries."""
    return replace(core, semi_stable_text=render_sections(core.semi_stable_sections, core.semi_stable_text, addressed),
                   dynamic_head_text=render_sections(core.dynamic_head_sections, core.dynamic_head_text, addressed),
                   dynamic_text=render_sections(core.dynamic_sections, core.dynamic_text, addressed))


def shown_core(plan: Any, mode: str) -> Optional[str]:
    """The identity of the capture the view now sent was drawn from: the plan's own, or the one saved with a start
    that goes out again after a sleep (``start_lease.KeptStart``)."""
    view = plan.projection(mode) if hasattr(plan, "projection") else None
    return getattr(view, "drawn_from", None) or getattr(plan, "core_sha256", None)


def kept_view(plan: Any) -> tuple[str, Any]:
    """The field of ``plan`` that holds a start sent again after a sleep (``start_lease.KeptStart``), and that start."""
    return next(((name, view) for name in ("max_projection", "low_projection", "nano_projection")
                 if getattr(view := getattr(plan, name, None), "drawn_from", None)), ("", None))


def own_view(plan: Any) -> Any:
    """``plan`` as a view is drawn from it: a start sent again after a sleep stands aside for the view this process
    captured, with that view's own facts and the marks boundary of its capture. Any other plan is returned as it is."""
    name, kept = kept_view(plan)
    if kept is None:
        return plan
    own = replace(kept.own, continuation_messages_json=kept.continuation_messages_json, calibration_ratio=kept.calibration_ratio)
    return replace(plan, core=replace(plan.core, memory_view_sequence=kept.own_marks_at), **{name: own})


def redrawn(plan: Any, mode: str, rows: Optional[list], request: int, excess: int, deficit: int,
            density: float) -> tuple[Any, int, int, int]:
    """``own_view`` for a fit, with what the sent request measures and owes told of that view: it is another text, and
    none of the request's ``rows`` completes it, so the size difference (estimator tokens) joins the request, and the
    excess and the deficit at ``density``."""
    own = own_view(plan)
    if own is plan:
        return plan, request, excess, deficit
    from ouroboros.context_budget import START_BOUND_KEY
    from ouroboros.memory_view import json_chars

    def chars(view):
        told = (row["content"] for row in view.rows_of(rows or []) if START_BOUND_KEY in row)
        return visible_json_chars(view.system_content_json) + sum(map(json_chars, (view.room_data, *told)))

    grown = math.ceil((chars(own.projection(mode)) - chars(plan.projection(mode))) / 4)
    return own, request + grown, excess + math.ceil(grown * density), deficit + math.ceil(grown * density)


def section_inventory(plan, mode, facts):
    """The captured host forms and their resident prices, for the ordinary view inventory.

    These are producer-owned forms selected by the shared floor, not dialogue
    units the mind can replace with a note. The reader retains the exact full source.
    """
    from ouroboros.context_fit import _governance_blocks
    from ouroboros.utils import estimate_tokens

    core = plan.core
    governance = _governance_blocks(None, core, mode='low' if mode == 'nano' else mode)
    sections = (*core.semi_stable_sections, *core.dynamic_head_sections, *core.dynamic_sections,
                *(governance[0] if not isinstance(governance[0], str) else ()))
    receipts = {row['section_id']: row for row in facts.get('host_sections_addressed', ())}
    rendered = section_views(sections, receipts.values())
    return [{'view_address': 'host:' + section.section_id, 'section_id': section.section_id,
             'kind': 'host', 'tokens': estimate_tokens(section.full_text),
             'resident_tokens': estimate_tokens(rendered.get(section.section_id, section.full_text)),
             'form': 'operative' if section.section_id in rendered else 'whole',
             'operative_tokens': estimate_tokens(section.operative_view) if section.operative_view is not None else None,
             'selected': section.section_id in rendered, 'eligible': False,
             'protected': section.section_id in PROTECTED,
             **({'source_ref': receipts[section.section_id]['source_ref']} if section.section_id in receipts else {})}
            for section in sections]


def _governance_blocks(env: Any, core: Any, *, mode: str, reference_docs: Callable) -> Tuple[Any, ...]:
    # One resident Body Map in every mode and focus (owner, 25.11.2026); no mode or binding preloads a manual
    # behind it. ``mode`` only says whether the Map may step down to its parts here: never in the owner's Max, in a
    # lowered frame for the physical window alone. The whole handbook rides only as a task's own requirement.
    del env  # the capture holds every source this block renders
    static_parts = [report_text(core.base_prompt, "system"), report_text("## BIBLE.md\n\n" + core.bible_md, "bible")]
    sections, development = reference_docs(
        context_mode=mode,
        body_map=core.body_map,
        body_map_parts=core.body_map_parts,
        required_book=core.development_required,
        development_text=core.development_md,
    )
    static_parts.extend(sections)
    static_parts.extend(core.reference_book_errors)
    return (capture_sections(static_parts, prefix="governance"), development)


def render_governance(governance: Tuple[Any, ...], addressed: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """The governance blocks as sent: captured sections in their selected views, plain parts whole."""
    return tuple(render_sections(part, "", addressed or {}) if not isinstance(part, str) else part
                 for part in governance)


def with_program_history(rows, data):
    """Bind the projected data after the assignment, never as the first (owner) input or a system block."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, PROGRAM_HISTORY_KIND, bound_host_row

    tail = [row for row in rows if row.get(HOST_CONTEXT_KIND_KEY) != PROGRAM_HISTORY_KIND]
    if data:
        after = next((i + 1 for i, row in enumerate(tail) if row.get("role") == "user"), len(tail))
        tail.insert(after, bound_host_row(PROGRAM_HISTORY_KIND, data))
    return tail


def stable_roles(handbook: Iterable[Any]) -> Tuple[str, ...]:
    """The roles of the stable parts ``_system_blocks`` renders, in its order: governance "A", each required handbook
    "D", identity and story "B" (``llm_messages.BLOCK_ROLE_KEY``); the changing block after them is "C"."""
    return ("A", *("D" for _ in handbook), "B")


def _system_blocks(core: Any, governance: Tuple[Any, ...], story: str = "", room: str = "", mode: str = "",
                   addressed: Optional[Mapping[str, str]] = None, story_whole: bool = True,
                   trace: Any = None, pages: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    # All stable items precede C; D exists only for a task's directly required handbook, in any mode, so every
    # other task spends no breakpoint on it. The mode picks the connections map's form in B. Never create an empty
    # cache boundary.
    # B declares what of it other works share (``SHARED_HEAD_KEY``): its head, and its story when that is whole.
    # C declares its head (``STABLE_HEAD_KEY``): overview, knowledge, a project's journal and workpad, DESIGN map; and
    # that head's opening every work repeats (``COMMON_HEAD_KEY``). Installed skills and global marks stay out of it:
    # in a replay of saved starts skills changed too often to stand there, and marks are one section with the room's.
    # Every block keeps its role (``BLOCK_ROLE_KEY``), so a send that joins them can say which lies where.
    # The head's declaration also carries where the room's closed pages of the record end (``pages``: the room rendered
    # them, ``memory_view.render_room``), in the room's characters, which start right after the head and its blank line.
    from ouroboros.llm_messages import BLOCK_ROLE_KEY  # here, as its sibling keys are: no transport at import time

    addressed = addressed or {}
    common, *handbook = render_governance(governance, addressed)
    semi = render_sections(core.semi_stable_sections, core.semi_stable_text, addressed)
    dynamic = render_sections(core.dynamic_sections, core.dynamic_text, addressed)
    connections = core.connections[mode == "nano"]
    shared = "\n\n".join(part for part in (semi, connections) if part)
    identity = any(part.section_id == "identity" for part in core.semi_stable_sections)
    shared_origin = ("my story and identity" if identity and story else "my story and shared context" if story
                     else "identity and shared context" if identity else "shared context")
    stable = ((common, "core and body map"), *((text, "development book") for text in handbook),
              ("\n\n".join(part for part in (shared, story) if part), shared_origin))
    head = render_sections(core.dynamic_head_sections, core.dynamic_head_text, addressed)
    blocks = [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}, BLOCK_ROLE_KEY: role}
              for (text, _origin), role in zip(stable, stable_roles(handbook)) if text.strip()]
    if shared.strip() and story.strip():
        from ouroboros.llm_messages import SHARED_HEAD_KEY  # here, as its sibling key is: no transport at import time

        blocks[-1][SHARED_HEAD_KEY] = {"chars": len(shared) + 2, "story_whole": bool(story_whole)}
    changing = "\n\n".join(part for part in (head, room, dynamic) if part)
    if trace is not None:
        # C holds only the parts this focus received (a declared input may have no room or other conversations).
        trace((common, handbook, (semi, connections), story, head, room, dynamic, stable,
               (changing, "changing system context")))
    tail = {"type": "text", "text": changing, BLOCK_ROLE_KEY: "C"}
    if head.strip() and len(changing) > len(head):
        from ouroboros.llm_messages import STABLE_HEAD_KEY

        tail[STABLE_HEAD_KEY] = {"chars": len(head), **({"pages": paged} if (paged := room_pages(room, pages)) else {})}
    # A work keeps the declaration it began with: one resumed from a view without it (a checkpoint of an earlier build)
    # stays without it, so its requests keep the order their entries were written in.
    at = next((i for i, part in enumerate(core.dynamic_head_sections) if part.section_id in GLOBAL_NAVIGATION), None)
    if at is not None and (core.held_note_resume is None or core.held_note_resume.get("common_head")):
        from ouroboros.llm_messages import COMMON_HEAD_KEY

        opening = render_sections(core.dynamic_head_sections[:at + 1], "", addressed) + "\n\n"
        if len(opening) < len(changing) and changing.startswith(opening):
            tail[COMMON_HEAD_KEY] = {"chars": len(opening)}
    return blocks + [tail]


def room_pages(room: str, pages: Any) -> Optional[Dict[str, Any]]:
    """``pages`` (``memory_view.render_room``'s) where they describe the beginning of ``room`` (a required handbook's
    note may follow it): its length and digest match and it has a closed page; else None."""
    import hashlib

    chars = pages.get("room_chars") if isinstance(pages, Mapping) else None
    if (not isinstance(chars, int) or isinstance(chars, bool) or not 0 < chars <= len(room) or not pages.get("ends")
            or hashlib.sha256(room[:chars].encode("utf-8")).hexdigest() != pages.get("room_sha256")):
        return None
    return {key: pages[key] for key in ("room_chars", "room_sha256", "ends", "lane_end")}


def visible_json_chars(system_json: str) -> int:
    """A view's system JSON in characters without its head declaration's ``pages`` (``room_pages``): host facts no
    send carries, priced as nothing (the declaration is written by ``json.dumps`` with sorted keys)."""
    from ouroboros.llm_messages import STABLE_HEAD_KEY

    try:
        pages = (json.loads(system_json)[-1].get(STABLE_HEAD_KEY) or {}).get("pages")
    except (TypeError, ValueError, IndexError, KeyError, AttributeError):
        pages = None
    return len(system_json) - (len(', "pages": ' + json.dumps(pages, ensure_ascii=False, sort_keys=True)) if pages else 0)


def reheaded(block: Dict[str, Any], head: str, new_head: str) -> Dict[str, Any]:
    """The changing block with its leading ``head`` replaced by ``new_head``; its declared head moves with it.
    An empty new head takes the blank line that joined it and the declaration away; nothing then stays apart. The
    declared common opening stays only where its own bytes did."""
    from ouroboros.llm_messages import COMMON_HEAD_KEY, STABLE_HEAD_KEY

    after = block["text"][len(head):]
    if head and not new_head:
        after = after.removeprefix("\n\n")
    changed = {**block, "text": new_head + after}
    if isinstance(changed.get(STABLE_HEAD_KEY), dict) and new_head.strip() and len(changed["text"]) > len(new_head):
        changed[STABLE_HEAD_KEY] = {**changed[STABLE_HEAD_KEY], "chars": len(new_head)}
    else:
        changed.pop(STABLE_HEAD_KEY, None)
    if (common := changed.get(COMMON_HEAD_KEY)) and changed["text"][:common["chars"]] != block["text"][:common["chars"]]:
        changed.pop(COMMON_HEAD_KEY)
    return changed


@dataclass(frozen=True)
class RequiredBookPlacement:
    """The renderer's book block and its own note's text coordinates; never sent."""

    block: int
    note_span: Optional[Tuple[int, int]]

    def after_rehead(self, delta: int) -> RequiredBookPlacement:
        if self.note_span is None:
            return self
        start, end = self.note_span
        return replace(self, note_span=(start + delta, end + delta))

    def ordinary_system(self, system: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """An estimator copy, keeping the other blocks and the declared stable head."""
        from ouroboros.llm_messages import STABLE_HEAD_KEY

        tail = system[-1]
        if self.note_span is not None:
            start, end = self.note_span
            text = tail['text']
            if start:  # the nonempty part before the note owns a two-newline join
                start -= 2
            elif end < len(text):
                end += 2  # the note was the first part; take its join to the next one
            tail = {**tail, 'text': text[:start] + text[end:]}
            if (head := tail.get(STABLE_HEAD_KEY)) and head['chars'] >= len(tail['text']):
                tail.pop(STABLE_HEAD_KEY)
        return [*system[:self.block], *system[self.block + 1:-1], tail]


def capture_system_projection(core, governance, story, room, mode, addressed, receipts, whole, *, shown, facts,
                              book_note_chars=0):
    """Render normally and keep its pieces for the selected projection, without opening sources again."""
    from ouroboros.context_assembly_trace import observe_system_layout

    live = []
    system = _system_blocks(core, governance, story, room, mode, addressed, whole, trace=live.append,
                            pages=getattr(shown, "room_pages", None))
    report = observe_system_layout(core, governance, addressed, receipts, live, system, story_whole=whole, shown=shown)
    if sizes := getattr(shown, 'conversation_chars', None):
        facts = {**facts, 'conversation_chars': sizes}
    common, handbook, _, _, head, _, _, _, _ = live[0]
    if handbook and handbook[0].strip():
        # The room producer appended its note; the system producer joined (head, room, dynamic).
        end = (len(head) + 2 if head else 0) + len(room)
        note_span = (end - book_note_chars, end) if book_note_chars else None
        facts = {**facts, '_book_placement': RequiredBookPlacement(int(bool(common.strip())), note_span)}
    return system, {**facts, '_assembly_layout': report}


def projection_fields(system, facts):
    """Keep the private observer off the projection; witness each rendered view, small and bound to its blocks.

    A later rebind may select a mode without rendering it again (a cold restore keeping Low): its witness is the
    one taken when that view's bytes were rendered, never a reread of the sources or a held renderer string."""
    memory_facts = dict(facts)
    report = memory_facts.pop('_assembly_layout', None)
    placement = memory_facts.pop('_book_placement', None)
    witnesses = report(system, memory_facts.get('first_contact_preference')) if report is not None else ()
    return {'memory_facts': memory_facts, 'assembly_witnesses': witnesses or (), 'book_placement': placement}
