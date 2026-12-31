"""Takes the shorter forms of the mind's memory in order until it fits the request, and decides whether Max holds.

A replacement is my telling of that source in the same block beside its address, a host fact, or a recorded window/mode
emergency; ``memory_forms.STAGES`` is their order. What has to step down goes in strokes, my tellings first, and what the
room still holds comes back by turns (``memory_forms.by_turns``). The clean-start guard excludes emergencies when
ordinary forms fit the same complete frame with the work room. After the start, automatic fitting narrows selected forms
only for a physical deficit. This room's uncovered owner words, and my replies they answer, may spend the work room.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
from functools import cache, cached_property
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros import context_budget
from ouroboros.context_input_selection import SENT_POINTER_KEY
from ouroboros.context_timing import timed_section
from ouroboros import memory_view as mv
from ouroboros import memory_view_conversations as conversations
from ouroboros import memory_view_legacy as legacy
from ouroboros.memory_forms import (LADDER, list_elements as _list_elements, ordinary_pairs, normalized, swallowed,
                                    form_counts, NormalizedLevels, Selection, supersedes, WorkPrices, ORDINARY_STAGES, STAGES, TELLING_STAGES, ROOM_STEPS, take_shortest_prefix, last_forms,
                                    take_last_forms, work_room_replies, by_turns, BESIDE, beside_held)
from ouroboros.memory_form_facts import addressed_text, forms_text, talk_since
from ouroboros.memory_view_parts import StoryPrices
from ouroboros.recorded_text import recorded_json
from ouroboros.memory_view_work import PROGRAM_HISTORY_HEAD, has_program_history, model_room as model_room
from ouroboros.chat_chain import parse_address
from ouroboros.context_layout import INDEX_STEPS, WHOLE_OR_OUTLINE_STEPS
from ouroboros.section_floor import (BOOK_MAPS as BOOK_MAPS, OPTIONAL_STEPS as OPTIONAL_STEPS, PROTECTED,
    NANO_RESERVES_ROOM as NANO_RESERVES_ROOM, address_section, capture_system_projection, own_view, predicted_section,
    projection_fields, relocated_text, render_governance, reserve_memory_section, section_views,
    tokens_of as tokens_of, view_tokens as view_tokens, yield_for_book)

log = logging.getLogger(__name__)

MODES = ("max", "low", "nano")
_COLLAPSING = ("F1", "F7a", "F5a", "F8a")
_ORDINARY = ("F1",)  # task lines collapsed: the form a view takes before any cut
_LIST_FORMS = {'F7a': ('F2', 'F7p', 'F7'), 'F5a': ('F5',), 'F8a': ('F8',)}
# The forms a floor fact names (``view_facts``): a change to what a step's elements are or how they are listed raises
# it, so a fact of other forms is read anew (``kept_level``). A fact without one names the forms before it, version 1.
FORMS_VERSION = 8
PREPARATION_LIMIT = "preparation limit (this route states no window)"  # what frames a start while no window is known


def program_history_head(snapshot):
    # The room's existing size includes each selected line; reserve just the one new data envelope.
    return PROGRAM_HISTORY_HEAD if snapshot and has_program_history(snapshot) else ""


def max_start_room(snapshot, texts, governance, *, fixed, ratio, schemas, forms, window, reserve, work, allowances,
                    memory_price, stated=True):
    """Price ordinary Max, then its telling if needed. Label a preparation bound separately from a stated window."""
    def need_at(level_of):
        view, price = memory_price(level_of(snapshot) if snapshot else None)
        return view, math.ceil(price * ratio) + reserve + work

    ordinary, need = need_at(ordinary_level)
    fact = max_room_fact(snapshot, texts, governance, story=tokens_of(ordinary.story_chars), addressed=forms,
        fixed=fixed, ratio=ratio, schemas=schemas, window=window, reserve=reserve, work=work, allowance=allowances['margin'])
    if fact:
        fact.update(need=need, story=tokens_of(ordinary.story_chars), room=tokens_of(ordinary.room_chars),
                    **({} if stated else {"bound": PREPARATION_LIMIT}))
        if need > window:
            told, telling_need = need_at(telling_level)
            fact.update(telling_need=telling_need, telling=memory_tokens(told))
    return fact


def memory_tokens(view: Any) -> int:
    """A priced view's two memory texts, story and room, in tokens, as a start's Max room counts them."""
    return tokens_of(view.story_chars) + tokens_of(view.room_chars)


class ViewFit:
    """One frame's memory view: ``level``, its receipt ``note`` and ``facts``, priced from the snapshot's pieces. Its
    whole texts are drawn only when read, so a frame the fit walks away from is only priced, piece by piece."""

    def __init__(self, snapshot: mv.MemoryViewSnapshot, level: mv.FloorLevel, note: str, facts: Dict[str, Any]):
        self.snapshot, self.level, self.note, self.facts = snapshot, level, note, facts

    @cached_property
    def story(self) -> str:
        from ouroboros.context_assembly_trace import RoomWitness

        witness = RoomWitness(self.snapshot)
        text = mv.render_story(self.snapshot, self.level, part=witness.part)
        self.story_selection = witness.selections()
        return text

    @cached_property
    def room(self) -> str:
        from ouroboros.context_assembly_trace import RoomWitness

        witness = RoomWitness(self.snapshot)
        text = mv.render_room(self.snapshot, self.level, floor_note=self.note, observe=witness.observe, part=witness.part)
        self.room_pieces = witness.pieces
        return text

    @cached_property
    def story_chars(self) -> int:
        return mv.story_chars(self.snapshot, self.level)

    @cached_property
    def room_chars(self) -> int:
        return mv.room_chars(self.snapshot, self.level, floor_note=self.note)

    def model_parts(self, opening_address: str) -> Tuple[str, str]:
        """The room a send carries: its system part and program data (``model_room``), drawn once per opening note,
        and where that part's closed pages of the record end (``room_pages``, read by ``capture_system_projection``)."""
        drawn = self.__dict__.setdefault("_model_parts", {})
        if opening_address not in drawn:
            from ouroboros.context_assembly_trace import RoomWitness

            witness, pages = RoomWitness(self.snapshot), {}
            room, data = model_room(self.snapshot, self.level, floor_note=self.note, opening_address=opening_address,
                                    observe=witness.observe, witness=witness.part, pages=pages)
            drawn[opening_address] = (room, data, witness.pieces, pages)
        room, data, self.room_pieces, self.room_pages = drawn[opening_address]
        return room, data


NO_VIEW = SimpleNamespace(story="", room="", facts={}, level=None, story_chars=0, room_chars=0)  # a frame with no memory


def sealed_owner_rows(room: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """A project root's rows of its human that left the open conversation (``owner_words.project_words``), as F7
    holds them before lane 1's: by their chat address, oldest first, uncovered (only physical pressure or the root's
    own authored fold changes their form, into dated addresses); a store gap line is no row."""
    return [item for item in room.get("project_words") or () if item.get("address")]


class _Elements:
    """One snapshot's floor elements, listed once (``_elements``): each step's ids in ladder order, the ``step:id``
    addresses and every element's token prices, so a level is one pass over its own steps. The texts priced here are
    not kept (the snapshot holds what they are drawn from): ``floor_elements`` draws them again."""

    def __init__(self, listed: List[Tuple[str, str, str, str]], stages, last=(), beside=False):
        priced, whole_prices = [], {}
        for step, ident, whole, short in listed:
            if step in ("F5l", "F5", "F6g", "F6a"):
                # The listing keeps shared strings alive across rungs; identity needs no text hashing.
                key = id(whole)
                if key not in whole_prices:
                    whole_prices[key] = view_tokens(whole)
                whole_price = whole_prices[key]
            else:
                whole_price = view_tokens(whole)
            priced.append((step, ident, whole_price, view_tokens(short)))
        self.priced = tuple(priced)
        self.listed, self.ids, self.last = tuple((step, ident) for step, ident, *_ in listed), {}, last
        laid = {(BESIDE, ident): "story_ordinary" for step, ident in self.listed if beside and step in ("F5l", "F5")}  # whole beside the talk
        self.stages = {**{pair: "window_count" for group in last for pair in group}, **laid, **stages}
        for step, ident in dict.fromkeys((*self.listed, *(pair for group in last for pair in group), *laid)):
            self.ids.setdefault(step, []).append(ident)
        self.ids = {s: tuple(ids) for s, ids in self.ids.items()}

    @cached_property
    def eligible(self):
        return {f"{step}:{ident}": (step, ident) for step, ident, *_ in self.listed}

    @cached_property
    def positions(self):
        return {s: {i: n for n, i in enumerate(ids)} for s, ids in self.ids.items()}

    @cached_property
    def replacements(self):
        upper = {(s, i): below for s, ids in self.ids.items() for i in ids if (below := supersedes(s, i))}
        lower = {}
        for p, below in upper.items():
            for b in below:
                lower.setdefault(b, []).append(p)
        return upper, lower

    @cached_property
    def order(self) -> str:
        """A fingerprint of each step's ids in their order: what index runs count against."""
        return hashlib.sha256(recorded_json(self.ids).encode("utf-8")).hexdigest()[:16]

    def runs(self, level: mv.FloorLevel) -> Dict[str, List[List[int]]]:
        """Each step's addressed elements as ``[first, last]`` positions in that step's order."""
        runs: Dict[str, List[List[int]]] = {}
        for step, chosen in level.addressed:
            chosen, spans = set(chosen), runs.setdefault(step, [])
            for n, ident in enumerate(self.ids.get(step, ())):
                if ident in chosen and spans and spans[-1][1] == n - 1:
                    spans[-1][1] = n
                elif ident in chosen:
                    spans.append([n, n])
        return runs

    def level(self, taken, by_budget: int = 0) -> mv.FloorLevel:
        """The level of ``(step, id)`` pairs, each step's ids in ladder order."""
        steps = {step for step, _ in taken}
        chosen = ((step, tuple(i for i in self.ids.get(step, ()) if (step, i) in taken)) for step in LADDER if step in steps)
        return mv.FloorLevel(tuple((step, ids) for step, ids in chosen if ids), by_budget=by_budget)


def _elements(snapshot: mv.MemoryViewSnapshot) -> _Elements:
    """The snapshot's element table: a non-field attribute (``snapshot_json`` and equality never see it) that
    lives as long as the snapshot object (the plan's one instance of its view); a replaced snapshot lists its own, and a
    different ``LADDER`` (the steps a table lists) lists anew rather than reading a table it never built."""
    ladder, table = snapshot.__dict__.get("_floor_elements") or ((), None)
    if ladder != LADDER:
        listed = [element for element in _list_elements(snapshot) if element[0] in LADDER]
        table = _Elements(listed, snapshot.__dict__.get("_form_stages", {}), last_forms(snapshot), snapshot.holds("marks"))  # ``_room_parts`` draws that only then
        object.__setattr__(snapshot, "_floor_elements", (LADDER, table))
    return table


def floor_elements(snapshot: mv.MemoryViewSnapshot) -> Tuple[Tuple[str, str, str, str], ...]:
    """Ordered addressable forms, the longest untouched first: a story record by its newest row then its sequence, across kinds.
    Display order is independent. Core and governing words have no rung. F7 holds a project root's
    sealed rows of its human before the open ones: dated addresses, never a retelling. The elements are the
    snapshot's table's (``_elements``, listed once); their texts, which the table does not keep, are drawn here."""
    held = set(_elements(snapshot).listed)
    return tuple(element for element in _list_elements(snapshot) if element[:2] in held)


def degradable_elements(snapshot: mv.MemoryViewSnapshot) -> Tuple[Tuple[str, str, int, int], ...]:
    """``(step, element id, tokens whole, tokens by address)`` in ladder order: each element's known saving."""
    return _elements(snapshot).priced


def floor_allowances(*, window_tokens: Optional[int], output_reserve_tokens: Optional[int], non_memory_tokens: int,
                     target_tokens: Optional[int] = None, calibration_ratio: float = 1.0,
                     work_room_levels: int = 1, boundary_tokens: Optional[int] = None, target_input_only: bool = False) -> Dict[str, Optional[int]]:
    """One start bound for all unsolicited material; a physical bound for uncovered owner rows."""
    frame = dict(output_reserve_tokens=output_reserve_tokens, non_memory_tokens=non_memory_tokens,
                 calibration_ratio=calibration_ratio, margin_count=work_room_levels, boundary_tokens=boundary_tokens)
    physical = context_budget.request_context_budget(window_tokens=window_tokens, **frame)
    start = context_budget.request_context_budget(window_tokens=window_tokens, target_tokens=target_tokens, target_input_only=target_input_only, **frame)
    # A target names its cuts only where it is tighter than the window's own start bound, never the window's cut
    window = physical["with_margin_tokens"]  # None: an unknown window, the target alone bounds the start
    bounds = context_budget.target_bounds_start(
        target_tokens, window_tokens, output_reserve_tokens,
        margin_count=work_room_levels, boundary_tokens=boundary_tokens, input_only=target_input_only)
    return {"margin": start["with_margin_tokens"], "physical": physical["without_margin_tokens"], "window": window,
            "budget": start["with_margin_tokens"] if bounds else None}


def max_room_fact(snapshot: Optional[mv.MemoryViewSnapshot], core: Any, governance: Iterable[str], *, story: int, fixed: int,
                  schemas: int, window: int, reserve: int, work: int, ratio: float, allowance: Optional[int],
                  addressed: Optional[Mapping[str, str]] = None) -> Optional[Dict[str, Any]]:
    """The Max room of one start, the host's measure in the owner's Max frame with the Body Map whole.

    ``story`` is its tokens. ``allowance`` is the memory room that frame leaves (``None``: an unknown window, no fact).
    ``governance`` is that frame's governance blocks as sent: beyond my core they hold the Body Map.
    ``floor_need`` is the Body Map, core, my knowledge (its index, shared understanding, a project's journal), source
    registry, scratchpad and held note heads, runtime facts (Health, recent activity, drive state too), the skills (their
    lines and always-in-context bodies) and subagents, the connections map Max shows, assignment, reply reserve and work
    room; ``zero_need`` adds the tool schemas, ``need`` my memory in its ordinary forms (task lines collapsed, nothing
    cut): ``story`` (``unfolded``: its pages no part or account holds yet) and ``room``. ``parts`` read the host's
    sections by id as the request carries them (``addressed``: those sent in a shorter form), each part by whose it is
    (``WHOSE``), in measured tokens before ``density``. The DESIGN slice riding the changing block's head is my
    human's book: charged by the form the request carries (whole excerpt or its map), never as my knowledge, and
    uncharged when the head carries no book. Measures only: the start alone chooses the mode, and the mind
    judges what to fold.
    """
    if allowance is None:
        return None
    addressed = addressed or {}

    def sent(sections, *ids):  # these host sections as the request carries them; ``held_note:`` names every held note
        return sum(view_tokens(addressed.get(part.section_id, part.full_text)) for part in sections if part.section_id in ids
                   or ("held_note:" in ids and part.section_id.startswith("held_note:")))
    base = view_tokens(core.base_prompt) + view_tokens(core.bible_md)
    stable = sent(core.semi_stable_sections, "subagents", "always_on_skills")  # the stable block's skills and subagents
    skills = sent(core.dynamic_sections, "installed_skills")
    design = sent(core.dynamic_head_sections, "design_bible")  # my human's DESIGN slice by the form the request carries
    world = sent(core.dynamic_sections, "world")  # my map rides the changing block; still my core's, by its served form
    mine = {"knowledge": view_tokens(core.dynamic_head_text) - design, "design bible": design,
            "source registry": sent(core.dynamic_sections, "registry"),
            "scratchpad": sent(core.dynamic_sections, "scratchpad"), "held note heads": sent(core.dynamic_sections, "held_note:")}
    parts = {"body map": max(0, sum(map(view_tokens, governance)) - base),
             "core": max(0, base + view_tokens(core.semi_stable_text) + world - stable),
             "runtime facts": max(0, view_tokens(core.dynamic_text) - skills - world - sum(  # the changing block's other sections
                 mine[name] for name in ("source registry", "scratchpad", "held note heads"))),
             **{name: tokens for name, tokens in {**mine, "skills and subagents": stable + skills}.items() if tokens},
             **({"connections": view_tokens(core.connections[0])} if core.connections[0] else {})}  # Max's map (``_system_blocks``)
    parts["assignment"] = max(0, fixed - schemas - sum(parts.values()))  # the task's messages and their framing
    ordinary = ordinary_level(snapshot) if snapshot else mv.FULL_VIEW
    memory = {"story": tokens_of(mv.story_chars(snapshot, ordinary)) if snapshot else story, "room": tokens_of(mv.room_chars(snapshot, ordinary)) if snapshot else 0,
              "unfolded": unfolded_pages(snapshot)["tokens"]}
    zero = math.ceil(fixed * ratio) + reserve + work
    return {"window": window, "allowance": allowance, "floor_need": math.ceil((fixed - schemas) * ratio) + reserve + work,
            "schemas": schemas, "zero_need": zero, "need": zero + math.ceil((memory["story"] + memory["room"]) * ratio),
            **memory, "reserve": reserve, "work": work, "density": ratio,
            "levels": snapshot.spec.work_room_levels if snapshot else 1,
            "room_id": snapshot.spec.room_id if snapshot else None,
            "folds": sum(int((snapshot.legacy_blocks or {}).get(key) or 0) for key in ("parts", "accounts")) if snapshot else 0,
            "parts": sorted(([name, tokens] for name, tokens in parts.items()), key=lambda part: -part[1])}


def max_room_lost(fact: Mapping[str, Any]) -> bool:
    """Max does not hold here (BIBLE P1): the Body Map, my memory even in its shortest telling of the whole horizon
    (``telling_level``) and the work's room do not fit the window (``telling_need``; ``need`` before it existed).
    That work runs in Low for this window (``WINDOW_LOW``)."""
    return fact.get("telling_need", fact["need"]) > fact["window"]


def with_max_room(facts: Mapping[str, Any], fact: Optional[Mapping[str, Any]], mode: str,
                  required_book: int = 0) -> Dict[str, Any]:
    """The view facts with the start's settled Max room: ``held`` when Max held (``cuts``: the steps past
    F1 it took); ``route`` when the Body Map, core, assignment, reply reserve and work room alone exceed the window
    (a disclosed fact of the route); else ``crowded`` (memory or tool schemas took the room). ``headroom`` or
    ``short`` compare the whole need with the window. A held Max also counts the ``required_book`` it carries beyond
    the measured view (calibrated tokens); the choices above were made without it."""
    if not fact:
        return dict(facts)
    steps = dict((facts.get("floor") or {}).get("steps") or {})
    cause = "held" if mode == "max" else "route" if fact["floor_need"] > fact["window"] else "crowded"
    if mode == "max" and required_book:
        fact = {**fact, **{key: fact[key] + required_book for key in ("floor_need", "zero_need", "need", "telling_need")
                           if key in fact},
                "parts": [*fact["parts"], ["directly required handbook", required_book]]}
    gap = fact["window"] - fact["need"]
    return {**facts, "max_room": {**fact, "cause": cause, **({"headroom": gap} if gap >= 0 else {"short": -gap}),
                                  "cuts": [step for step in LADDER if cause == "held" and step not in _ORDINARY and steps.get(step)]}}


def crowded_by_memory(fact: Optional[Mapping[str, Any]]) -> bool:
    """A settled Max room (``with_max_room``) that memory lowered to Low: ``crowded`` while everything but memory
    (the Body Map, core, assignment, tool schemas, reply reserve and work room: ``zero_need``) fits the window, so
    folding memory can give a later start its Max back. A route, or tool schemas that tip a start alone, are not memory's."""
    return (isinstance(fact, Mapping) and fact.get("cause") == "crowded" and isinstance(fact.get("zero_need"), int)
            and isinstance(fact.get("window"), int) and fact["zero_need"] <= fact["window"])


REQUIRED_BOOK_WHOLE = " (this task's directly required handbook stays whole)"
# An owner's Max that cannot hold the Body Map, my shortest tellings and the work's room runs in Low for this window,
# and is named Low wherever its mode is shown, while my human's choice stays Max (owner 21.11.2026; the books left that
# gate on 25.11.2026 and nothing else did). It lasts while its cause does, so no text of mine calls it temporary. There the Map is whole while that frame holds my tellings
# beside it and takes its parts and addresses before any of my memory goes below a telling, and only the window cuts
# my memory. Its rendered key is ``low`` and its profile ``task_local_low``; the owner's own Low has
# ``preferred_mode`` low.
WINDOW_LOW = "Low for this window"
# What the owner's Low target may take (``render_view_for_mode``, owner 15.11.2026, 3A): other conversations and my
# story down to my telling; this room and my human's words not at all. The rest only the window's own start bound takes.
TARGET_FLOOR, TARGET_KEEPS = TELLING_STAGES, ROOM_STEPS
LOWERED_CAUSES = ("memory", "request", "route")  # ``lowered_cause``
# Whose each part of a start's measure is (``measure_text``): core, the assignment and any other part stand alone.
WHOSE = (("mine", ("knowledge", "source registry", "scratchpad", "held note heads")),
         ("what the request itself carries", ("connections", "runtime facts", "skills and subagents")),
         ("my human's", ("body map", "books", "design bible")))  # ``books``: a measure recorded before 26.11.2026


def gate_need(fact: Mapping[str, Any]) -> int:
    """What the Max gate weighed (``max_room_lost``): the Body Map, my memory at the gate's level (my shortest telling
    of the whole horizon, ``telling_level``), the work's room and the reply reserve; the ordinary need where no telling
    was priced, the gate then weighing that."""
    return fact.get("telling_need", fact["need"])


def lowered_cause(fact: Mapping[str, Any]) -> str:
    """Why a Max room did not hold, by its own numbers: ``route`` when the Body Map, core, assignment, reply reserve
    and work room exceed the window with no memory and no tool schemas (``floor_need``), ``request`` when what the request
    itself carries tips that over (``zero_need``), else ``memory``. A measure, not blame."""
    return ("route" if fact["floor_need"] > fact["window"] else "request" if fact["zero_need"] > fact["window"]
            else "memory")


def lowered_need(fact: Mapping[str, Any]) -> Tuple[str, int]:
    """``(cause, need)``: the need a lowered start's cause names against the window (``lowered_cause``)."""
    cause = lowered_cause(fact)
    return cause, gate_need(fact) if cause == "memory" else fact["zero_need" if cause == "request" else "floor_need"]


def start_cause(facts: Optional[Mapping[str, Any]]) -> str:
    """Why a start fit's own projection (its ``memory_facts``) is below the owner's mode: ``""`` without a mode
    switch (``floor.mode_switch``); for an owner's Max that did not hold, its Max room's ``memory``,
    ``request`` or ``route`` (``lowered_cause``); any other narrowing by the window (Low to Nano) is ``window``."""
    facts = facts or {}
    if not (facts.get("floor") or {}).get("mode_switch"):
        return ""
    room = facts.get("max_room")
    return lowered_cause(room) if isinstance(room, Mapping) and room.get("cause") in ("crowded", "route") else "window"


def drawn_tokens(entry: Mapping[str, Any]) -> int:
    """One story entry as the full view draws it: a retold record whole (``F3``'s whole form), else its own page
    lines (``memory_view._page_lines``; an account's told lines aside). Told by an account, it is not drawn: 0."""
    if entry.get("told_by"):
        return 0
    return view_tokens(legacy.retold_record(entry) if entry.get("kind") == "legacy" else "\n".join(mv._page_lines(entry)))


def story_measure(story: Iterable[Mapping[str, Any]], status: Optional[Mapping[str, Any]] = None,
                  refusals: Iterable[Mapping[str, Any]] = ()) -> Dict[str, Any]:
    """My story from its captured entries alone (``memory_view.capture_story``): ``tokens`` as the full view draws
    the whole block (``render_story``), ``drawn`` each entry's own tokens by id (``drawn_tokens``) and ``unfolded``
    (``unfolded_pages``). What ``memory_read(story=true)`` reports; a measure, never a mode."""
    story = tuple(story)
    snapshot = mv.MemoryViewSnapshot(spec=mv.ViewSpec("integrator"), store_status={"state": "active"}, frontier={},
                                     story=story, legacy_blocks=dict(status or {}), fallback_refusals=tuple(refusals))
    tokens, unfolded = tokens_of(mv.story_chars(snapshot)), unfolded_pages(snapshot)
    prices = StoryPrices(snapshot, mv.json_chars)
    drawn = {}
    for entry in story:
        if entry.get("told_by"):
            continue
        ident, kind = str(entry["id"]), entry.get("kind")
        if kind == "legacy":
            padded = prices.lines(legacy.retold_key(entry), lambda: [legacy.retold_record(entry)])
            drawn[ident] = tokens_of(padded - 2)  # The run already includes its final LF, unlike the directory entry.
        else:  # An account's own price excludes its told summary.
            drawn[ident] = drawn_tokens(entry) if kind == "account" else _whole_record_tokens(prices, entry)
    return {"tokens": tokens, "unfolded": unfolded, "drawn": drawn}


def _whole_record_tokens(prices: StoryPrices, entry: Mapping[str, Any]) -> int:
    """Price a full ordinary story record with every quote, independently of the last fit's F7 choices."""
    padded = prices.quoted_lines(("story record", id(entry), "whole"),
                                 lambda omit, quote_sink=None: mv._page_lines(entry, omit, quote_sink=quote_sink),
                                 entry, (), short=False)
    return tokens_of(padded - 2)  # Strip each record's final LF and round before adding it to the room.


def unfolded_pages(snapshot: Optional[mv.MemoryViewSnapshot]) -> Dict[str, Any]:
    """My story's pages no part or account holds yet, from the captured snapshot alone: how many, their tokens and
    ``rooms`` as ``[label, tokens, pages]``, the room holding most of them first (where they pile up)."""
    rooms: Dict[str, List[Any]] = {}
    if snapshot is None:
        return {"pages": 0, "tokens": 0, "rooms": []}
    prices = StoryPrices(snapshot, mv.json_chars)
    for entry in snapshot.story:
        if entry.get("kind") == "page" and not entry.get("told_by"):
            room = rooms.setdefault(str(entry.get("room_id")), [str(entry.get("label") or entry.get("room_id")), 0, 0])
            room[1] += _whole_record_tokens(prices, entry)
            room[2] += 1
    ranked = sorted(rooms.values(), key=lambda room: (-room[1], room[0]))
    return {"pages": sum(room[2] for room in ranked), "tokens": sum(room[1] for room in ranked), "rooms": ranked}


def pages_text(pages: Mapping[str, Any], *, rooms: int = 3) -> str:
    """``N pages no part or account holds yet, T tokens, most in <room> t, …``: the rooms holding most of them."""
    most = ", ".join(f"{label} {tokens:,}" for label, tokens, _count in pages["rooms"][:rooms])
    return (f"{pages['pages']} page{'' if pages['pages'] == 1 else 's'} no part or account holds yet, "
            f"{pages['tokens']:,} tokens" + (f", most in {most}" if most else ""))


def measure_text(fact: Mapping[str, Any], *, parts: bool = False, pages: Optional[Mapping[str, Any]] = None,
                 composition: str = "") -> str:
    """The host's measure of one start in the provable parts; the mind judges what they mean: the gate's need
    (``gate_need``: the Body Map, my memory at the gate's level, the work's room, the reply reserve) against the window,
    the ordinary need (my memory with no shortened form) under that name and the need with no memory; with ``parts``
    the measure by whose part it is (``WHOSE``), else the tool schemas and the need without them too; ``composition``
    names my memory at the gate's level by kind and by room (``context_view_facts.start_facts``). ``pages``
    (``unfolded_pages`` of the same snapshot) names how many unfolded pages there are and where they pile up."""
    window, gate = fact["window"], gate_need(fact)
    unfolded = pages_text(pages) if pages is not None else f"pages no part or account holds yet {fact['unfolded']:,}"
    text = (f"{fact.get('bound', 'window')} {window:,}; the gate's need {gate:,}, {'headroom' if gate <= window else 'short by'} "
            f"{abs(window - gate):,}; the ordinary need {fact['need']:,}; with no memory {fact['zero_need']:,}")
    if not parts:  # the parts name the schemas whose; here they and the need without them stand alone
        text += f"; tool schemas {fact['schemas']:,}; without them {fact['floor_need']:,}"
    if parts:
        named, grouped = dict(fact["parts"]), {name for _whose, names in WHOSE for name in names}
        kinds = f" ({composition})" if composition and fact.get("telling") else ""  # what Max could not hold, by kind
        listed = {"mine": [f"my memory at the gate's level {fact.get('telling', fact['story'] + fact['room']):,}{kinds}"],
                  "what the request itself carries": [f"tool schemas {fact['schemas']:,}"], "my human's": []}
        for whose, names in WHOSE:
            listed[whose] += [f"{name} {named[name]:,}" for name in names if name in named]
        listed["my human's"] += [f"reply reserve {fact['reserve']:,}", f"work room {fact['work']:,}"]
        alone = sorted((part for part in fact["parts"] if part[0] not in grouped),  # core, assignment, then the rest
                       key=lambda part: ("core", "assignment").index(part[0]) if part[0] in ("core", "assignment") else 2)
        density = float(fact.get("density") or 1.0)  # the needs apply it; reserve and work room are window tokens
        text += "; " + "; ".join([f"{whose}: {', '.join(items)}" for whose, items in listed.items()]
                                 + [f"{name} {tokens:,}" for name, tokens in alone]
                                 + ([f"parts before density {density:.2f} except reply reserve and work room"]
                                    if abs(density - 1.0) > 0.005 else []))
    return (f"{text}; my story {fact['story']:,} ({unfolded}) + rooms {fact['room']:,} in ordinary forms, beside a "
            f"Max room of {fact['allowance']:,}")


_LOWERED_WORDS = {"memory": "The body map, my memory at the gate's level and the work's room need",
                  "request": "With no memory, the body map, what the request itself carries and the work's room need",
                  "route": ("With no memory and no tool schemas, the body map beside the rest of this start (my core, the "
                            "host's sections and the assignment) and the work's room need")}


FIRST_CONTACT_ROOM = {"cause": "first_contact"}  # a Max room no window lowered: a refused first send did


def lowered_line(mode: str, lowered_from: str, fact: Optional[Mapping[str, Any]] = None) -> str:
    """Why a start left the owner's mode, in measured parts: facts only, never an instruction or a possibility; the
    window only where it is the cause (a Low a refused first send took names that refusal: ``FIRST_CONTACT_ROOM``)."""
    bound = (fact or {}).get("bound", "window")
    if mode != "low":
        return (f"The {bound} cannot hold {lowered_from.capitalize()} with even the shortest view of my memory; "
                f"this task runs in {mode.capitalize()}.")
    head = f"{WINDOW_LOW}; my human's mode is {lowered_from.capitalize()}."
    if fact and fact.get("cause") == FIRST_CONTACT_ROOM["cause"]:
        return (f"{head} An earlier, larger request was refused on this connection and the refusal stated no window: "
                "this first send carries the body map at its parts and addresses and my memory as that mode holds it.")
    if not fact:
        return f"{head} The body map, my memory in its shortest tellings and the work's room did not fit the window that lowered it."
    cause, need = lowered_need(fact)
    short = need - fact["window"]
    route = (", a disclosed fact of this route: folding my memory or dropping tool schemas cannot make room here"
             if cause == "route" else "")
    return (f"{head} {_LOWERED_WORDS[cause]} {need:,}; the {bound} holds {fact['window']:,}"
            + (f"; short by {short:,}" if short > 0 else "") + f"{route}. Only the {bound} cuts my memory here; Low's own "
            f"target does not bind. The host's measure of this start: {measure_text(fact, parts=True)}.")


def required_book_note(*, lowered: bool, book_tokens: int, free: Optional[int], work: int) -> str:
    """Append after ordinary fitting (owner 1.11.2026). Low keeps the whole book. Report a planning shortfall, never
    a veto or a count later map yields can stale. Both counts are calibrated; ``free`` is None if unmeasured."""
    lines = ["This task's directly required handbook stays whole beside the body map."] if lowered else []
    if free is not None and free < work:
        lines.append(f"Start room at planning was smaller than the {work:,} tokens requested: "
                     f"this task's directly required handbook takes {book_tokens:,} tokens.")
    return "\n".join(lines)


def fit_required_book(shown, *, book, fixed, ratio, reserve, output_reserve, window, window_record, mode, work, lowered,
                      note_window, admit, optional_map, opening_address, cold_return=False):
    """Price the required book beside the selected room. A start yields optional maps while their price shrinks.
    A cold return preserves the read view for rebind; only the book alone can exceed its admitted input here.
    The book does not set the reply allowance. Without a memory snapshot there is no floor receipt."""
    room, room_data = shown.model_parts(opening_address) if shown.level is not None else ("", "")
    if not book:
        return room, room_data, 0, None, 0
    # The fitted envelope already priced the program history header and its row shape.
    data_chars = mv.json_chars(room_data) - mv.json_chars(PROGRAM_HISTORY_HEAD) if room_data else 0
    story_tokens = view_tokens(shown.story)
    while True:
        ordinary = fixed + story_tokens + tokens_of(mv.json_chars(room) + data_chars)
        price = math.ceil((ordinary + book) * ratio)
        note = required_book_note(lowered=lowered, book_tokens=math.ceil(book * ratio), work=work,
            free=window - reserve - price if note_window else None) if getattr(shown, "snapshot", None) else ""
        presented = "\n\n".join(filter(None, (room, note)))
        note_tokens = view_tokens("\n\n" + note) if note else 0
        if not admit:
            return presented, room_data, note_tokens, None, len(note)
        reply = context_budget.reply_allowance_tokens(caller_max_tokens=output_reserve, nano=mode == "nano",
            owner_nano=False, input_tokens=math.ceil(ordinary * ratio), raw_input_tokens=ordinary,
            window_tokens=window, window_record=window_record)
        memory = story_tokens + tokens_of(mv.json_chars(presented) + data_chars)
        held = max(reserve, reply)
        room_left, limit, charged = (window_record.input_bound(0 if cold_return else reply, under_way=cold_return)
                                     if window_record else (None, None, 0))
        available = window - held if room_left is None else room_left
        if math.ceil((book if cold_return else fixed + book + memory) * ratio) <= available:
            return presented, room_data, note_tokens, None, len(note)
        smaller = None if cold_return else optional_map()
        if smaller is None or smaller >= fixed:
            return presented, room_data, note_tokens, {"fixed_tokens": fixed + book, "memory_tokens": memory,
                "reserve_tokens": held, "book_bound": (available, limit, charged if limit else held) if cold_return else None}, len(note)
        fixed = smaller


@timed_section("fit.walk")
def fit_memory_view(snapshot: mv.MemoryViewSnapshot, allowances: Mapping[str, Optional[int]], *,
                    kept: mv.FloorLevel = mv.FULL_VIEW, saving: int = 0,
                    measure: Optional[Callable[[mv.FloorLevel], int]] = None,
                    floor: Optional[frozenset] = None, floor_bound: Optional[int] = None,
                    keeps: frozenset = frozenset(), final: Optional[int] = None) -> mv.FloorLevel:
    """One ordered walk, then give back new cuts that fit. Previously chosen forms stay selected. A level is priced
    from the snapshot's pieces (``render_view_for_mode``'s ``measure``, by default its story and room characters).
    ``floor``: the stages this walk may take for its bound (``keeps``: steps it may not take at all); any other form
    is taken only while the view exceeds ``floor_bound`` (the window's own start bound), never with no such bound,
    and a target's count (``by_budget``) never names it. ``final``: every other form was refused, so ``last_forms`` free the window's bound
    and what the refusal itself still asks (its number, 0 where it gave none)."""
    table = _elements(snapshot)
    elements = table.priced
    work_prices = WorkPrices(snapshot.room or {}, elements, view_tokens)
    previous = {(step, ident): short for step, ident, _whole, short in elements if step in ('F5l', 'F6g')}
    old = {(step, ident) for step, ids in kept.addressed for ident in ids}
    measure = measure or (lambda level: tokens_of(mv.story_chars(snapshot, level)) + tokens_of(mv.room_chars(snapshot, level)))
    measure = cache(measure)  # One immutable frame; later frames have their own prices.
    current = measure(kept)
    bound = min((b for b in (allowances.get(name) for name in ("margin", "budget", "physical")) if b is not None), default=None)
    target = min(bound if bound is not None else current, current - saving) if saving else bound
    budget = allowances.get("budget") is not None and allowances.get("budget") == bound
    laid = beside_held(table, old, floor if floor_bound is None or current <= floor_bound else None) if target is not None and current > target else []
    taken = Selection(table, old.difference(laid), old=old, aggregates=_LIST_FORMS)

    forced = set()  # what only the window's bound took past the floor

    def level(selected):
        return selected.level(LADDER, kept.by_budget, budget, forced)

    ordinary = ordinary_pairs(snapshot, table.listed)
    # The same minimum ordinary view prices the clean-start guard and both Max decisions.
    clean = target is None or measure(level(Selection(table, old | ordinary, old=old, aggregates=_LIST_FORMS))
                                      if old or budget or kept.by_budget else ordinary_level(snapshot)) <= target
    uncovered = uncovered_owner_rows(snapshot, elements)
    last = {(step, ident) for step, ident, *_ in uncovered}
    added = []
    counted_groups = {i for s, i in old if s == "F6a" and i != "unread"}
    # My tellings go at one stroke, my story's openings one by one after them, then all the rest. What has gone comes back by
    # turns. ``missing``: what the last stroke began short of.
    limit, entered, missing = target if floor is None else floor_bound, None, None
    current = measure(level(taken)) if laid else current
    spared = {"F7a": [], "F8a": []}  # what its own shorter form would not shorten, a row or a note: only its list takes it in
    ranged = any(step == "F7a" for step, _ident in old)  # a range kept from before takes a row in at once, at no cost
    for step, ident, whole, short in elements if target is not None and current > target else ():
        pair, stage = (step, ident), table.stages[step, ident]
        held = floor is not None and (step in keeps or stage not in floor)
        if stage not in TELLING_STAGES and entered != "rest" and (stage != entered or current <= limit):
            if clean or limit is None or (current := measure(level(taken))) <= limit:
                break
            entered, missing = ("rest", current - limit) if stage != "story_openings" else (stage, math.inf)
        if pair in taken or pair in last or (clean and pair not in ordinary) or swallowed(snapshot, step, ident, taken):
            continue
        if held and not entered and (floor_bound is None or (current := measure(level(taken))) <= floor_bound):
            continue  # the window's bound is judged on the priced view
        if step in (*_LIST_FORMS, "F8") or step == "F6a" and (ident == "unread" or not counted_groups):
            extra = [pair, *(one for one, _saving in spared.get(step, ()))]
            before = measure(level(taken))
            for added_pair in extra:
                taken.add(added_pair)
            actual = measure(level(taken))
            # The first counted group pays the shared header; later groups amortize it.
            if actual >= before and not (step == "F6a" and ident != "unread" and not counted_groups):
                for added_pair in reversed(extra):
                    taken.discard(added_pair)
                spared["F8a"] += [(pair, 0)] if step == "F8" else []
                continue
            delta, current = before - actual, actual
            forced.update(extra if held else ())
            added += spared.get(step, ())
        else:
            if step == "F6g" or step == "F6a":
                key = ident.split(":", 1)[1] if ident.startswith(("all:", "last:", "events:")) else ident
                whole = next((previous["F6g", name] for name in ("last:" + key, "all:" + key, key, "events:" + key)
                              if ("F6g", name) in taken), whole)
            if step == "F5l" and ("F5", ident) in taken:
                continue
            if step == "F5" and ("F5l", ident) in taken:
                whole = previous['F5l', ident]
            address = ident.startswith("bare:") and step in ("F2", "F7p")  # of a row or a finished work of this room
            delta = work_prices.saving(ident, taken) if step == "F2" and ident in work_prices.replies else whole - short
            delta += short if address and ranged else 0
            if delta <= 0:
                spared["F7a"] += [(pair, whole)] if address else []
                continue
            current -= delta
            taken.add(pair)
            forced.update([pair] if held else ())
        added.append((pair, delta))
        if step == "F6a" and ident != "unread":
            counted_groups.add(ident)
    current = measure(level(taken))
    # A Max view floored at my tellings keeps my human's words while the Body Map is whole: when the window cannot
    # hold it, the Map steps down to its parts first (the next frame), and only there may the window take them (4A).
    physical = None if floor is not None and floor_bound is None else allowances.get("physical")
    if entered and limit > target:  # what my human's own target took stays short where only the window cut below it
        added = [entry for entry in added if entry[0] in forced]
    elif forced and limit > target and not saving:  # this room gave way before that target's own cuts: what the window holds comes back
        current = by_turns(snapshot, table, taken, [entry for entry in added if entry[0] in forced], limit, current, level, measure, view_tokens)
    if target is not None:
        current = by_turns(snapshot, table, taken, added, limit if entered else target, current, level, measure, view_tokens,
                           None if saving or budget and floor is None else physical, missing, laid)
    # A kept range may be mine: it cannot cover open owner words newly shortened by the window.
    # Sealed project words render separately; a range newly selected by the window may still grow.
    room = snapshot.room or {}
    form = ("F7a", str(room.get('room_id')))
    kept_range = form in old
    open_rows = ({row['address'] for row in room.get('lane1') or ()}
                 if physical is not None and current > physical else set())
    for step, ident, _whole, _short in uncovered:
        if physical is None or current <= physical:
            break
        if form in taken and not kept_range and ident in open_rows:
            # Under a range this walk chose an open row leaves the view whole, so every further one only shortens it:
            # the oldest rows the window needs are found by halves, never by a measure a row.
            rest = list(dict.fromkeys((s, i) for s, i, *_ in uncovered if (s, i) not in taken))  # a repeated row is one
            forced.update(rest if floor is not None else ())  # the window's cut, never a floored target's
            take_shortest_prefix(rest, taken, current, physical, level, measure)
            break
        if (step, ident) not in taken:
            taken.add((step, ident))
            if kept_range and ident in open_rows:
                taken.discard(form)
            forced.update([(step, ident)] if floor is not None else ())  # the window's cut, never a floored target's
            current = measure(level(taken))
            if current > physical and form not in taken and form[1] in table.ids.get("F7a", ()):
                marked = floor is not None and form not in forced
                taken.add(form)
                forced.update([form] if marked else ())  # priced as the window's cut, its receipt included
                after = measure(level(taken))
                if after < current:
                    current, kept_range = after, False
                else:
                    taken.discard(form)
                    if marked:
                        forced.discard(form)
    if final is not None and physical is not None:
        take_last_forms(table.last, taken, min(physical, measure(kept) - final), level, measure, forced)
    return level(taken)


def ordinary_level(snapshot, stages_of=ORDINARY_STAGES):
    """All ordinary replacements, retaining every source that has no in-view telling; with ``TELLING_STAGES``
    (``telling_level``) every form down to my telling or a conversation's line, nothing below it. A child that starts
    at its parent's level of my story holds those forms beside them (``inherited_pairs``)."""
    table, key = _elements(snapshot), "_ordinary_level" if stages_of is ORDINARY_STAGES else "_telling_level"
    previous, level = snapshot.__dict__.get(key, (None, None))
    if previous is not table:
        level = table.level(normalized(ordinary_pairs(snapshot, table.listed, stages_of) | inherited_pairs(snapshot),
                                       table.replacements[0]))
        object.__setattr__(snapshot, key, (table, level))
    return level


def telling_level(snapshot):
    """My shortest telling of the whole horizon: what a Max start prices beside the Body Map (``max_room_lost``)."""
    return ordinary_level(snapshot, TELLING_STAGES)


def owner_rows(snapshot: mv.MemoryViewSnapshot) -> Dict[str, Mapping[str, Any]]:
    """My human's rows by their F7 id: this room's by address (a project root's sealed rows, ``sealed_owner_rows``,
    among them), my other conversations' by ``room:address``, and carried human quotes by page and index."""
    room = snapshot.room or {}
    return {**conversations.owner_items(snapshot.conversations),
            **mv.story_quote_rows(snapshot),
            **{i["address"]: i for i in [*sealed_owner_rows(room), *room.get("lane1", ())]}}


def uncovered_owner_rows(snapshot: mv.MemoryViewSnapshot, elements=None) -> List[Tuple[str, str, int, int]]:
    """This room's owner rows no page or note carries yet, oldest first; governing and unanswered rows have no
    address. A project root's sealed rows of its human count as uncovered: only physical pressure folds them. My
    human's words of my other conversations are ordinary F7 elements: they keep the work room."""
    room = snapshot.room or {}
    owner = {i["address"]: i for i in [*sealed_owner_rows(room), *room.get("lane1", ())]}
    return [e for e in (degradable_elements(snapshot) if elements is None else elements)
            if e[0] == "F7" and e[1] in owner and not owner[e[1]].get("carried")]


def kept_level(snapshot: mv.MemoryViewSnapshot, facts: Mapping[str, Any]) -> mv.FloorLevel:
    """The level a projection's floor fact names, exactly or not at all: its index runs while the fact names these
    forms (``FORMS_VERSION``) and its runs count against this snapshot's element order, which fingerprints the exact
    source ids (an older fact's ``addressed`` ids likewise). Any other fact is read anew: no element is kept, so the
    next fit walks from the whole view; only its count of what the owner's mode budget took stays, which names that
    budget to the walk and the note (``render_view_for_mode``). A step's count never stands for its first elements."""
    floor, table = (facts or {}).get("floor") or {}, _elements(snapshot)
    forms, budget = floor.get("forms_version", 1) == FORMS_VERSION, int(floor.get("by_budget") or 0)
    if forms and "runs" in floor and floor.get("element_order") == table.order:
        return table.level({(step, table.ids[step][n]) for step, spans in floor["runs"].items()
                            for first, last in spans for n in range(first, last + 1)}, budget)
    if forms and "addressed" in floor:
        return mv.FloorLevel(tuple((step, tuple(ids)) for step, ids in floor["addressed"]), by_budget=budget)
    return mv.FloorLevel(by_budget=budget)


# A default child starts with my story no finer than I hold it when I schedule it (owner, 6 Dec 2026): the story
# forms of my view as ranges of their places (``story_floor_of``), carried as the child's ``story_floor`` intent and
# held on its captured view (``MemoryViewSnapshot.story_floor``), where every start walk reads them
# (``inherited_pairs``). A default, never a ceiling: ``memory_view`` story true sends the story whole, false none.
PLACED_STEPS = ("F5l", "F5", "F7")  # found again by their records' places; a retold room (F3) by id, F5a as a flag
PARENT_LEVEL = "the level my parent sent my story at"  # what a child's floor note names for those forms


def _story_places(snapshot: mv.MemoryViewSnapshot) -> Dict[Tuple[str, str], List[Any]]:
    """Each story form's place in its step's order (``memory_forms.list_elements``), from what its record keeps in every
    capture of the same chronicle: its stage, then its ``floor_order`` (its newest row, then sequence) or, for a carried
    human quote (F7), its own ``place`` (``story_quote_rows``). A form whose record keeps no order has no place."""
    table = _elements(snapshot)
    previous, places = snapshot.__dict__.get("_story_places", (None, None))
    if previous is not table:
        orders = {str(entry["id"]): entry["floor_order"] for entry in snapshot.story
                  if isinstance(entry.get("floor_order"), list)}
        orders |= {ident: row["place"] for ident, row in mv.story_quote_rows(snapshot).items()
                   if mv.quote_holder(ident) in orders}
        places = {(step, ident): [STAGES.index(table.stages[step, ident]), *orders[ident]]
                  for step in PLACED_STEPS for ident in table.ids.get(step, ()) if ident in orders}
        object.__setattr__(snapshot, "_story_places", (table, places))
    return places


def story_floor_of(plan: Any, mode: Optional[str]) -> Dict[str, Any]:
    """My story's forms in my own view (``own_view``) in ``mode``, as each placed step's runs of its order named by their
    first and last places (``_story_places``), each retold room shown as one line by its id and the story list as a
    flag, with ``sequence``, the newest chronicle record my capture read: the level a default child starts from
    (``inherited_pairs``). Places and ids only, no text or revision. ``{}`` where I hold my story whole, hold none,
    or no captured view of mine says how I hold it (that child then starts whole, as before)."""
    core = getattr(plan, "core", None)
    if core is None or core.memory_view is None or str(mode or "") not in MODES:
        return {}
    plan = own_view(plan)
    sequence, snapshot = plan.core.memory_view_sequence, plan.core.memory_view
    if type(sequence) is not int:
        return {}
    table, places, chosen = _elements(snapshot), _story_places(snapshot), {}
    for step, ids in kept_level(snapshot, plan.projection(mode).memory_facts).addressed:
        chosen.setdefault(step, set()).update(ids)
    floor: Dict[str, Any] = {"F3": sorted(chosen.get("F3", ()))}
    for step in PLACED_STEPS:
        runs: List[List[List[Any]]] = []
        last = None  # the position of the run's last form in this step's order; a run never spans two stages
        for n, ident in enumerate(table.ids.get(step, ())):
            if (ident in chosen.get(step, ()) and (step, ident) in places  # whole beside my talk: whole there, its quotes with it
                    and (mv.quote_holder(ident) if step == "F7" else ident) not in chosen.get(BESIDE, ())):
                if last == n - 1 and places[step, ident][0] == runs[-1][1][0]:
                    runs[-1][1] = places[step, ident]
                else:
                    runs.append([places[step, ident], places[step, ident]])
                last = n
        floor[step] = runs
    floor["F5a"] = bool(floor["F5"] and chosen.get("F5a"))
    floor = {step: value for step, value in floor.items() if value}
    return {"forms": FORMS_VERSION, "sequence": sequence, **floor} if floor else {}


def carried_story_floor(value: Any) -> Dict[str, Any]:
    """A carried ``story_floor`` (``story_floor_of``, its only writer) that names these forms (``FORMS_VERSION``), else
    ``{}``, named once in the log: a floor carried across an update that changed the forms is not read, and that child's
    story starts whole, as its own start fits it."""
    if isinstance(value, Mapping) and value.get("forms") == FORMS_VERSION and type(value.get("sequence")) is int:
        return dict(value)
    if value:
        log.warning("A carried story floor of other forms is not read; the story starts whole: %.300r", value)
    return {}


def inherited_pairs(snapshot: Optional[mv.MemoryViewSnapshot]) -> frozenset:
    """The story forms my parent sent when it scheduled me (``MemoryViewSnapshot.story_floor``), found again in this
    capture: each form whose place lies in a carried range and whose record my parent's capture had read (its
    ``sequence``), each retold room it sent as one line (by id: a transfer published there since joins its line), and
    the story list with them. A page or part sealed since and every form no range names stay whole, so nothing is finer
    than my parent sent. Empty for any other view. These forms are the slice my role names (BIBLE P1), never the
    window's cut: every start walk begins from them."""
    floor = getattr(snapshot, "story_floor", None)
    if not floor:
        return frozenset()
    table = _elements(snapshot)
    previous, pairs, _level = snapshot.__dict__.get("_inherited", (None, None, None))
    if previous is not table:
        pairs = {("F3", ident) for ident in floor.get("F3", ()) if ident in table.positions.get("F3", {})}
        pairs |= {pair for pair, place in _story_places(snapshot).items() if place[2] <= floor["sequence"]
                  and any(first <= place <= last for first, last in floor.get(pair[0], ()))}
        if floor.get("F5a") and any(step == "F5" for step, _ident in pairs):
            pairs.add(("F5a", "story"))
        pairs = frozenset(normalized(pairs, table.replacements[0]))
        object.__setattr__(snapshot, "_inherited", (table, pairs, table.level(pairs) if pairs else mv.FULL_VIEW))
    return pairs


def inherited_level(snapshot: Optional[mv.MemoryViewSnapshot]) -> mv.FloorLevel:
    """The level a start walks from: my parent's story forms (``inherited_pairs``) for a child that starts at them,
    the whole view (``mv.FULL_VIEW``) for every other capture."""
    return snapshot.__dict__["_inherited"][2] if inherited_pairs(snapshot) else mv.FULL_VIEW


def floor_forms(snapshot: mv.MemoryViewSnapshot, level: mv.FloorLevel) -> Tuple[mv.FloorLevel, Dict[str, Any]]:
    """The forms of ``level`` my own walk took and its reduced forms as my floor note counts them, which a child's floor
    fact keeps as ``note_forms``: the forms a child's parent sent (``inherited_pairs``) in one bin of their own
    (``sent``), never among the ``form_counts`` of its own cuts; a level holding none of them is my walk's alone."""
    held, parent = {(step, ident) for step, ids in level.addressed for ident in ids}, inherited_pairs(snapshot)
    if not held & parent:
        return level, form_counts(snapshot, level)
    own, sent = _elements(snapshot).level(held - parent), form_counts(snapshot, _elements(snapshot).level(
        {pair for pair in held if pair in parent or pair[0] == BESIDE}))  # what stands whole beside the talk is no cut of theirs
    return own, {"sent": {label: fact for kind in ("retold", "host", "emergency") for label, fact in sent[kind].items()},
                 **form_counts(snapshot, own)}


def story_tokens_held(plan: Any, mode: Optional[str]) -> Optional[int]:
    """My story's tokens as my own view (``own_view``) in ``mode`` draws it (that projection's receipt, ``view_receipt``): 0
    where my view holds no story, None where no captured view of mine gives a level (none says, or its capture read no
    chronicle sequence: ``story_floor_of`` carries none). What a schedule receipt names beside a default child's story
    (owner, 6 Dec 2026), never an estimate of the child's own start."""
    core = getattr(plan, "core", None)
    if core is None or str(mode or "") not in MODES:
        return None
    if core.memory_view is None:
        return 0
    plan = own_view(plan)
    tokens = ((plan.projection(mode).memory_facts or {}).get("blocks") or {}).get("story_tokens")
    return tokens if type(tokens) is int and (not tokens or type(plan.core.memory_view_sequence) is int) else None


def level_with(snapshot: mv.MemoryViewSnapshot, kept: mv.FloorLevel, addresses: Iterable[str], *,
               owner_note: bool = False, refused: Optional[List[str]] = None) -> mv.FloorLevel:
    """Select exact inspected forms; a note's :whole restores its captured source. A replay (``refused``) names there
    only what this capture lacks; a list in it stands at its end beside its parts, unless a later note label unfolded it."""
    table, lists = _elements(snapshot), set()  # one table per snapshot: a receipt prices many levels
    eligible, note_lists = table.eligible, {('F8a', ident) for ident in table.ids.get('F8a', ())}
    taken = {(step, ident) for step, ids in kept.addressed for ident in ids}
    for address in addresses:
        if address.endswith(':whole') and address[:-6] in eligible and eligible[address[:-6]][0] == 'F8':
            taken.discard(eligible[address[:-6]])
            taken.difference_update(() if any(s == 'F8' for s, _ in taken) else note_lists)  # no label left, no list
            continue
        step, ident = eligible.get(address, ('', ''))
        if not step:  # an address this capture lacks: a replay names it, a selection refuses it
            if refused is None:
                raise ValueError(f"Unknown or protected view_address: {address}")
            refused.append(address)
            continue
        if refused is None and step in _LIST_FORMS and not any(s in _LIST_FORMS[step] for s, _ in taken):
            raise ValueError('Aggregate forms require already addressed rows, pages or notes')  # a replay's list waits
        lists.update([(step, ident)] if refused is not None and step in _LIST_FORMS else ())
        if not owner_note and (step == 'F7a' and any(
                ('F7', row['address']) in taken and not row.get('carried') for row in snapshot.room['lane1'])
                or step == 'F7' and not owner_rows(snapshot)[ident.removeprefix('count:')].get('carried')):
            raise ValueError("Uncovered owner commitments require an authored working_note before changing their form")
        taken.add((step, ident))
        if step in ('F5l', 'F5'):
            taken -= {('F5' if step == 'F5l' else 'F5l', ident), (BESIDE, ident)}
        if step == 'F8':
            taken.difference_update(note_lists)  # an explicit label selection unfolds the note list
    taken.difference_update([pair for pair in lists if not any(s in _LIST_FORMS[pair[0]] for s, _ in taken)])
    return table.level(normalized(taken), kept.by_budget)


def select_view(plan, mode: str, addresses: Iterable[str], *, owner_note: bool = False, tool_names=None, refused=None):
    """Render selected forms, preserving other projections and the tail.

    The boundary's fit callback decides publication. Ordinary Main accepts an
    authored restore with an advisory capacity deficit; dispatch fits it later.
    ``tool_names``: the schemas the next request sends, which its floor note reads; else those its start priced.
    ``refused``: a replay of forms I chose earlier, which collects there the addresses this capture lacks (``level_with``)."""
    from ouroboros.context_fit import _governance_blocks, _request_tokens
    from ouroboros.context_measurement import BOOK_NOTE_KEY

    if plan is None or getattr(plan, "core", None) is None or plan.core.memory_view is None:
        raise ValueError("This actor has no captured memory view")
    plan = own_view(plan)
    snapshot = plan.core.memory_view
    shown = plan.projection(mode)
    level = level_with(snapshot, kept_level(snapshot, shown.memory_facts), addresses, owner_note=owner_note, refused=refused)
    old = shown.memory_facts.get("floor") or {}
    switched = old.get("mode_switch") or {}
    names = tool_names if tool_names is not None else plan.start_schema_names(mode)  # None: no claim
    note = floor_note(level, window_tokens=old.get("window_tokens"), mode=mode, tool_names=names,
                      target_tokens=old.get("target_tokens"), budget_mode=plan.preferred_mode,
                      lowered_from=switched.get("from"), max_room=shown.memory_facts.get("max_room"),  # the start's frame
                      snapshot=snapshot, preference=old.get("preference"), limit_tokens=old.get("preparation_limit_tokens"))
    facts = view_facts(snapshot, level, window_tokens=old.get("window_tokens"), mode=mode,
                       allowances={"margin": old.get("allowance_tokens"), "physical": old.get("physical_allowance_tokens"),
                                   "budget": old.get("budget_allowance_tokens")},
                       target_tokens=old.get("target_tokens"), lowered_from=switched.get("from"))
    facts.update({key: value for key in ("max_room", "first_contact_preference", "held_note_request_tokens", SENT_POINTER_KEY)
                  if (value := shown.memory_facts.get(key))})  # the start's facts; a held note's price counts no form
    # Low's missed target was the start's: what its request took with no memory stays its fact (3A)
    facts["floor"].update({key: old[key] for key in ("no_memory_tokens", "preference", "preparation_limit_tokens") if key in old})
    governance = _governance_blocks(None, plan.core, mode="low" if mode == "nano" else mode)
    sections = (*plan.core.semi_stable_sections, *plan.core.dynamic_head_sections, *plan.core.dynamic_sections,
                *(governance[0] if not isinstance(governance[0], str) else ()))
    receipts = shown.memory_facts.get("host_sections_addressed", ())
    if receipts:
        facts["host_sections_addressed"] = receipts
    selected = ViewFit(snapshot, level, note, facts)
    story = selected.story
    room, data = selected.model_parts(plan.core.opening_program_address)
    book_note = ""
    if shown.book_placement is not None and shown.book_placement.note_span is not None:
        # A redraw does not plan the start again. Move its exact notice with the book's measured placement.
        first, end = shown.book_placement.note_span
        book_note = shown.system_message()["content"][-1]["text"][first:end]
        room = "\n\n".join(filter(None, (room, book_note)))
        facts[BOOK_NOTE_KEY] = shown.memory_facts[BOOK_NOTE_KEY]
    system, observation = capture_system_projection(plan.core, governance, story, room, mode,
        section_views(sections, receipts), receipts, mv.story_is_whole(level), shown=selected,
        facts=view_receipt(snapshot, story, room, facts, room_data=data), book_note_chars=len(book_note))
    tokens = _request_tokens(system, shown.user_content_json or plan.user_content_json,
                            current_messages=plan.messages_for(mode), room_data=data,
                            provider=plan.provider, base_url=plan.route_base_url, api_surface=getattr(plan, "route_api_surface", ""))
    projection = dataclasses.replace(shown, system_content_json=json.dumps(system, ensure_ascii=False, sort_keys=True),
        estimated_tokens=tokens, calibrated_tokens=int(tokens * shown.calibration_ratio),
        room_data=data, **projection_fields(system, observation))
    return dataclasses.replace(plan, **{f"{mode}_projection": projection})


def capsule_rows(plan, addresses, mode="max") -> Dict[str, str]:
    """My human's uncovered rows a note of mine keeps with the forms ``addresses`` select on ``plan``'s view in ``mode``
    (``owner_note_capsule``), by id with their lines: the rows I name (``F7``) and, beside a range of rows (``F7a``),
    the open rows the selected range actually groups, the window's cut included. Sealed words stand outside the range."""
    wanted = {address[3:].removeprefix("count:") for address in addresses if address.startswith("F7:")}
    ranged = any(address.startswith("F7a:") for address in addresses)
    snap = getattr(getattr(plan, "core", None), "memory_view", None)
    if snap is None or not (wanted or ranged):
        return {}
    if ranged and f"F7a:{(snap.room or {}).get('room_id')}" in addresses:
        shown = set(dict(kept_level(snap, own_view(plan).projection(mode).memory_facts).addressed).get("F7", ()))
        wanted.update(row["address"] for row in (snap.room or {}).get("lane1", ())
                      if row["address"] in shown and not row.get("immune"))
    return {ident: row["line"] for ident, row in owner_rows(snap).items() if ident in wanted and not row.get("carried")}


def owner_note_capsule(plan, addresses, note, request, *, drive_root, task_id, mode="max", written_at=None):
    """Keep the mind's account of selected owner commitments with their exact captured source, dated like the call's
    other notes by ``written_at`` (when the mind wrote it; else now, as for a request queued before it carried one)."""
    from ouroboros import context_compaction as cc
    from ouroboros.context_budget import _Selection

    rows = [{"role": "user", "content": line} for line in capsule_rows(plan, addresses, mode).values()]
    if not rows:
        return None
    if not note.strip():
        raise ValueError("Uncovered owner commitments require an authored working_note")
    request = dataclasses.replace(request, transcript_sha256=cc.context_reclaim_transcript_sha256(rows))
    unit = cc._unit_from_slice(rows, 0, len(rows) - 1, trace_refs_by_tool_call_id={}, measurement_density=1.0)
    selection = _Selection((unit,), request.transcript_sha256, unit.predicted_reclaim_tokens)
    source = cc._persist_reclaim_checkpoint(rows, request, selection, drive_root=drive_root, task_id=task_id)
    if not source:
        raise ValueError("The exact owner-word source could not be retained")
    return cc._capsule_message(unit, note, [cc._part(unit.unit_id, unit.source_text)], source, request,
                               written_at=written_at)[0]


def view_inventory(plan, mode: str, *, memory_facts=None) -> List[Dict[str, Any]]:
    if plan is None or getattr(plan, "core", None) is None:
        return []
    from ouroboros.section_floor import section_inventory
    facts = plan.projection(mode).memory_facts if memory_facts is None else memory_facts
    host_rows = section_inventory(plan, mode, facts)
    snapshot = plan.core.memory_view
    if snapshot is None:
        return host_rows
    level = kept_level(snapshot, plan.projection(mode).memory_facts if memory_facts is None else memory_facts)
    chosen = {(step, ident) for step, ids in level.addressed for ident in ids}
    return [{"view_address": f"{step}:{ident}", "kind": "memory", "tokens": whole,
             "saving_tokens": max(0, whole - short), "eligible": True, "selected": (step, ident) in chosen,
             **({"restore_view_address": f"F8:{ident}:whole", "form":
                 'whole' if (step, ident) not in chosen else 'aggregate' if dict(level.addressed).get('F8a') else 'line'}
                if step == 'F8' else {})}
            for step, ident, whole, short in degradable_elements(snapshot)] + host_rows


def memory_read_path(tool_names: Optional[Iterable[str]]) -> str:
    """How ``memory_read`` is reached, from the schema names sent when this view is rendered: nothing when they hold
    it or are unknown (``None``: no claim); with ``enable_tools``, that it loads the reader where this task's policy
    permits (``disabled_tools`` can refuse it); else its absence then, which a later schema-only change does not
    redraw, and ``list_available_tools`` when sent. A fact of that rendering's tools, never of a role or a grant."""
    if tool_names is None:
        return ""
    names = set(tool_names)
    if "memory_read" in names:
        return ""
    if "enable_tools" in names:
        return "(enable_tools loads memory_read if permitted)"
    listing = "; list_available_tools shows what this task can call" if "list_available_tools" in names else ""
    return f"(memory_read was not among my tools when this view was rendered{listing})"


def floor_note(level: mv.FloorLevel, *, window_tokens: Optional[int], mode: str, target_tokens: Optional[int] = None,
               lowered_from: Optional[str] = None, tool_names: Optional[Iterable[str]] = None,
               budget_mode: Optional[str] = None, max_room: Optional[Mapping[str, Any]] = None,
               snapshot: Optional[mv.MemoryViewSnapshot] = None,
               preference: Optional[Mapping[str, int]] = None, limit_tokens: Optional[int] = None) -> str:
    """Price the receipt with each candidate; a held view retains its frame. Count my tellings, host facts and
    emergencies separately from global unread words. Like ``untold_forms``, the bins, window and room count only
    this walk's cuts: a child names inherited forms separately (``PARENT_LEVEL``). Nano without memory_read names
    its reader even without cuts. ``preference`` holds the window and budget steps before ``start_saving`` took
    more, else None. Name each bound only for its own cuts; ``limit_tokens`` is the preparation bound when the
    route states no window."""
    names = None if tool_names is None else tuple(tool_names)
    counts = dict(level.steps)
    own, forms = floor_forms(snapshot, level) if snapshot else (level, {})  # my walk's cuts, never my parent's level
    # Collapsed lines alone are no cut to name, except where a task's line was all that told its work.
    quiet = set() if "sole task gists" in forms.get("emergency", {}) else set(_COLLAPSING)
    asked = set(counts) - quiet
    path = memory_read_path(names) if mode == "nano" else ""
    if not asked and not lowered_from:
        return f"### Memory check\nAddresses this view shows read with memory_read.\n{path}" if path else ""
    lines, name = ["### Physical floor"], mode.capitalize()  # a Low the window took from Max is Low (21.11)
    if asked:
        took = dict(own.steps) if preference is None else {  # a preference counts my parent's forms too: not the window's
            step: count - sum(kind == step for kind, _ident in inherited_pairs(snapshot)) for step, count in preference.items()}
        frame = f"the window ({window_tokens} tokens)" if limit_tokens is None else f"the {PREPARATION_LIMIT} of {limit_tokens} tokens"
        bounds = ([PARENT_LEVEL] if "sent" in forms else []) + ([frame] if (window_tokens, limit_tokens) != (None, None)
                  and {s for s, n in took.items() if n > 0} - quiet else []) + (
            [f"the {(budget_mode or mode).capitalize()} mode budget ({target_tokens} tokens)"] if level.by_budget else []) + (
            ["this first send's smaller view, preferred after a comparable request was refused"]
            if preference is not None else [])
        subject = " and ".join(bounds)
        shown = forms_text(forms) if forms else addressed_text(counts)
        lines.append(f"{name} cuts{' for ' + subject if subject else ''}. Reduced forms — {shown}. Read sources with memory_read."
                     + (" What holds the room: compact_context(inspect=true)." if forms.get("emergency") else ""))
        if forms.get("window"):
            lines.append(f"{forms_text(forms, ('window',))}; not a failure of my telling.")
    if lowered_from:
        lines.append(lowered_line(mode, lowered_from, max_room))
    return "\n".join(lines + [path] if path else lines)


def view_facts(snapshot: mv.MemoryViewSnapshot, level: mv.FloorLevel, *, window_tokens: Optional[int], mode: str,
               allowances: Mapping[str, Optional[int]], target_tokens: Optional[int] = None,
               lowered_from: Optional[str] = None) -> Dict[str, Any]:
    """The floor fact of one projection, kept in the task trace: steps, boundaries, what is shown by address.

    ``runs`` are each step's addressed elements as index runs in its element order, which ``element_order``
    fingerprints, of the forms ``forms_version`` names (``kept_level``); ``newest_addressed_row`` is the newest row of
    this room that F1, F2 or F7 shows only by address; ``talk_since`` says since when its talk stands whole; ``pointer_records`` the records F4 and F5 show by a pointer.
    ``forms`` counts the visible lines and sources; a child's ``note_forms`` is ``floor_forms``. No list of rows.
    """
    gone = {step: set(ids) for step, ids in level.addressed}
    room = snapshot.room or {}
    # The fallback writer stops by physical address, while exposure still credits ordinals.
    rows = [(item["stored_rank"][-1] if "stored_rank" in item else item["last_pos"],
             (item.get("stored_bounds") or (item["last"],))[-1])
            for item in room.get("lane2") or () if item["first"] in gone.get("F1", ())]
    addressed = gone.get("F2", set()) | gone.get("F7", set()) | gone.get("F7p", set())  # once, not per lane-1 row
    addressed |= {i[5:] for i in addressed if i.startswith("bare:")}
    from ouroboros.memory_view_work import folded_work_rows, word_reader_rank
    addressed |= folded_work_rows(room, gone)
    rows += [(word_reader_rank(item), item["address"]) for item in room.get("lane1") or () if item["address"] in addressed]
    status, noted = snapshot.legacy_blocks or {}, floor_forms(snapshot, level)[1]
    return {"role": snapshot.spec.role, "room_id": snapshot.spec.room_id,
            "floor": {"steps": dict(level.steps), "runs": _elements(snapshot).runs(level), "forms_version": FORMS_VERSION,
                      "element_order": _elements(snapshot).order, "window_tokens": window_tokens, "mode": mode,
                      "allowance_tokens": allowances.get("margin"), "physical_allowance_tokens": allowances.get("physical"),
                      "target_tokens": target_tokens, "budget_allowance_tokens": allowances.get("budget"),
                      "by_budget": level.by_budget, "mode_switch": {"from": lowered_from, "to": mode} if lowered_from else None,
                      "forms": form_counts(snapshot, level),
                      **({"note_forms": noted} if "sent" in noted else {}),  # a child's, as its floor note counts
                      "newest_addressed_row": parse_address(max(rows)[1]) if rows else None, "talk_since": talk_since(room, gone),
                      "folded_rooms": conversations.folded_rooms(snapshot.conversations, gone),
                      "pointer_records": [i for step, ids in level.addressed if step in ("F4", "F5l", "F5") for i in ids if i not in gone.get(BESIDE, ())]},
            "story_status": {"folded": status.get("folded", 0), "total": status.get("total", 0)}}


def render_view_for_mode(snapshot: mv.MemoryViewSnapshot, *, mode: str, owner_mode: str, window_tokens: Optional[int],
                         known_window: bool, output_reserve: Optional[int], ratio: float, non_memory_tokens: int,
                         lowered_from: Optional[str] = None, tool_names: Optional[Iterable[str]] = None,
                         kept: Optional[mv.FloorLevel] = None, saving: int = 0, boundary_tokens: Optional[int] = None,
                         working_reserve_tokens: Optional[int] = None,
                         measure_text: Optional[Callable[[str, str], int]] = None,
                         start_work: bool = False,
                         max_room: Optional[Mapping[str, Any]] = None, stated_window_tokens: Optional[int] = None,
                         shortest: bool = False, level: Optional[mv.FloorLevel] = None,
                         report_nano_miss: bool = False, start_saving: int = 0, telling_only: bool = False,
                         telling_floor: bool = False, request_limit: Optional[int] = None, final: Optional[int] = None,
                         prices: Optional[Dict[Any, Any]] = None, choose_level: Optional[Callable] = None) -> ViewFit:
    """One mode's projection, the floor decided once.

    The window counts only when known and fresh (``known_window``). An owner target binds
    only the mode the owner selected: task-local Low and a mode the window lowered have
    none. The reply reserve is the mode's (Nano keeps its own headroom). ``tool_names`` are
    the schemas this mode's request sends, which the floor note reads (``memory_read_path``).
    ``kept`` narrows a view already shown: from its level, against the window minus the reply
    reserve alone -- no working margin, no target -- so nothing it addressed comes back. A start
    walks from the whole view, a child's from its parent's level of my story (``inherited_level``).
    What ``kept.by_budget`` counts the owner's mode target took (only it carries one), so the note
    and the fact name that budget in whatever mode the view is narrowed, hop after hop.
    ``shortest``: where this walk ends when only uncovered owner rows are left to address, with its
    completed receipt -- what a start's host walk judges beside the window (``_host_steps``).
    ``level`` prices an existing level without walking. ``telling_only`` prices ordinary forms from that level
    if supplied, without taking another emergency form or uncovering owner words.
    A level is priced from the snapshot's pieces, never by drawing it; ``measure_text(story_chars, room_chars)`` prices
    the two memory texts of a whole request (by default their own tokens).
    ``request_limit`` is a measured running input goal after crediting host forms. The optional
    ``start_saving`` is separate advice: it folds to tellings only, after the ordinary view was chosen.
    ``prices``: one fit's memo (``context_fit._view_projections`` owns it, never a later fit): a level's floor note and
    the sizes its start-room line weighs are priced once there, keyed by what they read; None prices each anew.
    """
    target, reserve = context_budget.context_mode_limits(mode, owner_mode, output_reserve, working_reserve_tokens=working_reserve_tokens)
    if kept is not None:
        target = context_budget.context_mode_limits(owner_mode, owner_mode, output_reserve)[0] if kept.by_budget else None
    window = int(window_tokens) if known_window and window_tokens else None
    limit, named = (window, None) if stated_window_tokens == 0 else (  # as the note and the fact name it; 0: none is stated
        None, int(stated_window_tokens) if window is not None and stated_window_tokens else window)
    allowances = floor_allowances(window_tokens=window, output_reserve_tokens=reserve, non_memory_tokens=non_memory_tokens,
                                  target_tokens=None if kept is not None else target, calibration_ratio=ratio,
                                  work_room_levels=snapshot.spec.work_room_levels, boundary_tokens=boundary_tokens, target_input_only=owner_mode == "low" and mode == "low")
    if kept is not None and not start_work:
        allowances = {**allowances, "margin": allowances["physical"]}
    # Owner 15.11.2026 (3A, 4A): Low's target never takes memory below my shortest telling of the whole horizon and
    # never takes this room, and Max on the telling rung never goes below it either; only the window's own
    # start bound may. A miss of the target is its own fact. Nano's number still governs all memory (owner 11.10, 13.10).
    binds = kept is None and target is not None and owner_mode == "low" and (window is None or allowances["budget"] is not None)
    reports_miss = binds or (report_nano_miss and kept is None and mode == owner_mode == "nano"
                             and target is not None and (window is None or target < window))
    floor, keeps = ((TARGET_FLOOR, TARGET_KEEPS) if binds else (TELLING_STAGES, frozenset())  # the one order (4A)
                    if telling_floor or mode == "max" and (kept is None or start_work) else (None, frozenset()))
    size = lambda shown: tokens_of(mv.story_chars(snapshot, shown)) + tokens_of(mv.room_chars(snapshot, shown))
    room_bound = allowances["window"] if binds else allowances["margin"]  # a target's miss is its own fact, below
    owned = {("F7", e[1]) for e in uncovered_owner_rows(snapshot)} | work_room_replies(snapshot, _elements(snapshot))  # what may spend the work room
    def total(level, note):  # the whole request with this view and its receipt, as the target counts it
        return math.ceil((non_memory_tokens + measure_text(mv.story_chars(snapshot, level),
                                                           mv.room_chars(snapshot, level, floor_note=note))) * ratio) + (0 if binds else reserve)
    asked_at = None  # the level a first send's soft ask (``start_saving``) walks on from, so its own cuts are named
    def softly(level):
        return dict(asked_at.steps) if asked_at is not None and level.steps != asked_at.steps else None
    called = (id(snapshot), named, limit, mode, target, lowered_from, owner_mode, repr(max_room))
    # A pure price of this snapshot and level, from this fit's memo when it keeps one. The memo also holds the owner
    # probe's NormalizedLevels, which keeps state: right only because its answer never depends on the levels it saw
    # before, and the memo belongs to one fit, on one thread, over one element table.
    def once(key, price):
        if prices is None:
            return price()
        if key not in prices:
            prices[key] = price()
        return prices[key]
    def receipt(level):
        names = None if tool_names is None else tuple(tool_names)  # read where each note read them: a one-shot once
        preference = softly(level)
        note = once(("note", called, names, level, repr(preference)), lambda: floor_note(
            level, window_tokens=named, mode=mode, target_tokens=target, lowered_from=lowered_from, tool_names=names,
            budget_mode=owner_mode, max_room=max_room, snapshot=snapshot, preference=preference, limit_tokens=limit))
        if reports_miss and (need := total(level, note)) > target:
            telling = " with my memory in its shortest tellings" if binds else ""
            note += (f"\n{mode.capitalize()}'s target ({target:,} {'input ' if binds else ''}tokens) is not met at this start: this request needs "
                     f"about {need:,}{telling}, "
                     f"{math.ceil(non_memory_tokens * ratio) + (0 if binds else reserve):,} with no memory at all.")
        if room_bound is not None and once(("size", id(snapshot), level), lambda: size(level)) > room_bound:
            shown = {(step, ident) for step, ids in level.addressed for ident in ids}
            held = [f"{step}:{ident}" for step, ident in sorted(owned - shown)]
            owners = held and once(("owners", id(snapshot), level), lambda: size(
                level_with(snapshot, level, held, owner_note=True) if prices is None else once(  # from the last level's
                    ("owner levels", id(snapshot)), lambda: NormalizedLevels(_elements(snapshot), owned))(level))) <= room_bound
            note += "\nStart room is smaller than requested: " + (
                "uncovered owner words remain in view, and my replies they answer; only physical pressure can shorten them."
                if owners else "what my memory shows even in its shortest forms exceeds it.")
        return note
    # The request owner measures JSON separators and rounding in the actual envelope, beside these two texts' characters.
    measure_text = measure_text or (lambda story_chars, room_chars: tokens_of(story_chars) + tokens_of(room_chars))
    def measure(level):  # the two texts this level adds to a request, its receipt included
        return measure_text(mv.story_chars(snapshot, level), mv.room_chars(snapshot, level, floor_note=receipt(level)))
    select = (lambda level: choose_level(snapshot, level)) if choose_level is not None else (lambda level: level)
    priced = (lambda level: measure(select(level))) if choose_level is not None else measure  # every cut with my forms
    walk = dict(kept=select(kept or inherited_level(snapshot)), measure=priced,
                floor=floor, keeps=keeps, floor_bound=allowances["window"] if binds else None, final=final)
    if telling_only:  # TELLING_STAGES also prices openings and conversation forms that omit untold words.
        level = fit_memory_view(snapshot, {}, kept=level or walk['kept'], measure=priced, floor=ORDINARY_STAGES, saving=math.inf)
    elif shortest and level is None:  # A saving no form can pay takes every form in walk order; no physical bound
        # stops it before owner rows. The physical judgment of host forms never stops at a Max start's telling floor:
        # what the window cannot hold beside the Body Map is the Map's own step (``context_fit``), not an outline's.
        level = fit_memory_view(snapshot, {**allowances, "physical": None}, saving=math.inf,
                                **{**walk, **({} if binds else {"floor": None, "keeps": frozenset()})})
    elif level is None:
        if request_limit is not None:
            saving = max(0, non_memory_tokens + measure(walk['kept']) - request_limit)
        level = fit_memory_view(snapshot, allowances, saving=saving, **walk)
    if start_saving:
        # Another chat's refusal is not physical pressure: only memory with an in-view telling can pay this ask.
        asked_at = level
        level = fit_memory_view(snapshot, {}, kept=level, saving=start_saving, measure=priced, floor=TELLING_STAGES,
                                keeps=ROOM_STEPS if owner_mode == "low" else frozenset())
    level = select(level)
    facts = view_facts(snapshot, level, window_tokens=named, mode=mode, allowances=allowances,
                       target_tokens=target, lowered_from=lowered_from)
    facts["floor"].update({name: fact for name, fact in (("preference", softly(level)), ("preparation_limit_tokens", limit)) if fact is not None})
    bound, note = allowances["margin"], receipt(level)
    facts["floor"]["ordinary_unfit"] = bound is not None and priced(ordinary_level(snapshot)) > bound
    facts["floor"]["target_missed"] = reports_miss and total(level, note) > target
    if facts["floor"]["target_missed"]:  # where the mode is chosen it says what the rest of the request took (3A)
        facts["floor"]["no_memory_tokens"] = math.ceil(non_memory_tokens * ratio) + (0 if binds else reserve)
    return ViewFit(snapshot, level, note, facts)


TRACE_FIELDS = ("role", "room_id", "floor", "story_status", "max_room", "host_sections_addressed")  # what a task trace keeps of a view receipt


def trace_facts(receipt: Mapping[str, Any]) -> Dict[str, Any]:
    """The part of a view receipt the task context and the task trace keep (``VIEW_TRACE_KEY``)."""
    return {key: receipt[key] for key in TRACE_FIELDS if key in receipt}


def view_receipt(snapshot: mv.MemoryViewSnapshot, story: str, room: str, facts: Mapping[str, Any], *, room_data="") -> Dict[str, Any]:
    """A projection's view fact: the floor fact plus the spec, the chronicle's state and block sizes.

    ``role``, ``room_id``, ``floor``, ``story_status`` and the start's ``max_room`` are what a task trace
    keeps (``memory_inventory.VIEW_TRACE_KEY``); the rest is the receipt's (estimator tokens).
    """
    return {**facts, "spec": dataclasses.asdict(snapshot.spec), "store_status": dict(snapshot.store_status),
            "legacy_frontier_status": snapshot.frontier.get("status"),
            "blocks": {"story_tokens": view_tokens(story), "room_tokens": view_tokens(room) + view_tokens(room_data),
                       "conversations": len(snapshot.conversations), "marks": len(snapshot.marks)}}


# Host producers before the whole-or-outline sections, then the memory walk, all under the same
# start budget. Running views narrow only under physical pressure or a refusal.
HOST_STEPS = ("runtime", "review_pool", "review_continuity", "installed_skills", "drive_state",
              "world", "subagents", "body_map", "return_facts_words")


def reserve_room(reserves, memory, work, ratio):
    """What a request may hold beyond its memory and work under Nano's held-forward rooms (estimator tokens).

    ``reserves`` is ``(window, reply_reserve, memory_reserve, work_reserve)`` in window tokens; the memory (``memory``)
    and the work (``work``) already in the request are estimator tokens and count toward their rooms once: a view past
    its room pays its own tokens, one short of it the room held forward."""
    window, reply, memory_reserve, work_reserve = reserves
    held = max(math.ceil(memory * ratio), memory_reserve) + max(math.ceil(work * ratio), work_reserve)
    return math.floor((window - reply - held) / max(ratio, 0.01))


def optional_excerpt_fits(bound, refused, before, measure, tellings, reserves=None, ratio=1.0):
    """Price lawful tellings beside an optional excerpt in the same request before giving it up.

    A start passes its own physical bound and a refusal may pass a saving; a measured running recovery passes
    its full input goal, including its return room. Neither an owner's mode target alone nor a healthy view asks it.
    ``reserves`` is ``(window, reply_reserve, memory_reserve, work_reserve, work, memory_sections)``, an owned local Nano start on
    a known window: the whole excerpt then also stays only where the window holds its memory and work rooms beside it
    (``reserve_room``; ``ratio`` calibrates the priced request to the window). The request priced here carries
    that memory, that work and the whole excerpt; ``False`` where the window or a refusal refused it, ``NANO_RESERVES_ROOM``
    where only the held-forward rooms did (``NANO_RESERVES_ROOM``, the receipt's ``start_room``).
    """
    if bound is None and refused <= 0 and reserves is None:
        return True
    shown = tellings()
    price = measure(shown.story_chars, shown.room_chars)
    if not ((bound is None or price <= bound) and (refused <= 0 or measure(*before) - price >= refused)):
        return False
    if reserves is None:
        return True
    memory = tokens_of(shown.story_chars) + tokens_of(shown.room_chars) + reserves[5]
    room = reserve_room(reserves[:4], memory, reserves[4], ratio)
    return True if price - memory - reserves[4] <= room else NANO_RESERVES_ROOM


def untold_forms(snapshot, level, told=ORDINARY_STAGES):
    """The forms of a walk's ``level`` outside the ordinary stages, each of which keeps my telling in view: they cut what
    I have not told (the end of a reply of mine F2, a page to its opening F5). Only Nano's number, which governs all my
    memory, takes them without the window. With ``TELLING_STAGES``: the forms below my shortest telling of the whole
    horizon, the level the Max gate prices (an opening, an address, a range or a count). A child's forms from its
    parent's level of my story (``inherited_pairs``) are not among them: they are the slice its role names (BIBLE P1),
    so only what a walk takes itself is judged here (the Body Map's test, ``map_test``)."""
    stages, parent = _elements(snapshot).stages, inherited_pairs(snapshot)
    return frozenset((step, ident) for step, ids in level.addressed for ident in ids
                     if stages[step, ident] not in told and (step, ident) not in parent)


def map_test(told, mode, budget, *, start, walk):
    """One frame's ``maps_told`` (``_host_steps``), the Body Map's one test (BIBLE P1). A view already sent keeps the
    Map while the window holds my tellings beside it (a measured recount tries them against its goal first,
    ``context_fit._view_projections``). A start keeps it while my tellings fit its bound with the work's room (and,
    in the owner's own Nano, that target: ``budget``), or while the window holds them and its own ``walk`` beside the
    whole Map takes no form below a telling (nothing in memory needs the room); else the answer names what would
    take one first: False the window, ``mode`` that budget."""
    budget = budget if mode == "nano" else None

    def stays(forms):
        if not start:
            return told(forms, False)
        if told(forms, True, budget):
            return True
        if told(forms, False):  # the window holds my tellings: does this start's own walk keep every item at one?
            shown = walk(forms)
            if shown.level is None or not untold_forms(shown.snapshot, shown.level, TELLING_STAGES):
                return True
        return bool(budget) and told(forms, True) and mode
    return stays


# Host forms only the window's own start bound takes: my WORLD map stays whole while that bound holds the request with
# memory at its shortest forms, whatever soft frame the start has (memory audit 15.11.2026, F7); when the bound cannot
# hold it, it still steps before memory.
WINDOW_ONLY = ("world",)
# The facts beside my human's word (``return_facts``) and the people's newest words beside them (``return_facts_words``,
# owner 18.11.2026, 1A): they stand while the window's start bound holds the request with memory at my shortest telling
# and the Body Map as the frame holds it, whatever a target or a selected Low asks; past it the Map takes its parts
# (``_host_steps.map_first``), then the words step to their readers, then the facts to their totals, before a telling
# would (owner 15.11.2026, 4A: steps 3 and 4; the Map before them as the chapter maps were, 28.11.2026).
TELLING_SPARED = ("return_facts", "return_facts_words")

def _host_steps(sections, previous, *, measure, window, reserve, ratio, saving, root, task_id, allowance=None,
                shortest=None, budget_mode=None, slack=0, bare=None, retain=None, window_bound=None, told=None,
                held_least=None, held_bound=None, optional_fits=None, optional_walk=None, maps_told=None, listed=(),
                map_held=False, optional_reserves=None, prefer_map=False, index_check=None):
    """First steps of mode_views, using the same physical allowance as memory.

    Producers own meaning; this walk selects only explicit smaller views. Retained
    source handles precede pointers. A failed capture leaves the full bytes inline.
    Previously shown addresses stay addressed; their savings never pay a new deficit.
    A start's allowance below the physical one is a soft frame: there the knowledge
    indexes and the registry (``WHOLE_OR_OUTLINE_STEPS``) step only when the request
    exceeds the physical window, never for a requested saving; a receipt records
    ``start_room`` when its step paid that soft frame while the window held the request:
    ``True``, or ``budget_mode`` when the owner's budget for that mode framed it.
    Elsewhere they step while the request exceeds the window or ``saving`` still holds
    a measured or refused excess; ``slack``, the part of ``saving`` a caller asks
    beyond it, only ordinary host forms and memory pay.
    A start's frame judges what it would send: ``shortest(addressed, physical)`` measures
    the request beside these host forms once that frame's own memory walk has taken every
    form before uncovered owner rows, its floor receipt included
    (``render_view_for_mode(shortest=True)``). After each new address that receipt can
    grow, so the frame re-prices the walk's level beside the new forms and walks again
    only when the level no longer fits (``context_fit._view_projections``).
    ``retain`` captures a section before its pointer (``retain_section``; a write-free fit passes
    ``section_floor.predicted_section``). ``bare(addressed)`` measures a request without memory: when even every candidate at
    its shorter form exceeds the window that way, no price here can fit, so each candidate
    steps for the window unpriced and the saving stays unpaid.
    Every frame begins from what was shown (``previous``) and pays what that frame
    still owes (``context_fit._view_projections``): steps an abandoned Max trial took
    never reach Low, and a Map that paid a deficit leaves no host step to pay it again.
    A ``WINDOW_ONLY`` section steps only while the request with memory at its shortest forms (``shortest``) exceeds
    ``window_bound``, the window's own start bound: neither an owner's target nor the start's own room shortens it.
    A ``TELLING_SPARED`` section steps only while the window cannot hold the request with memory at my shortest telling
    and the Body Map as the frame holds it (``told``: ``max_room_lost``'s own test), so before the Map or a telling.
    ``BOOK_MAPS`` answer to ``maps_told(addressed)``, the frame's one test of the Map in every focus (``map_test``):
    True whole, False the window's step, a mode's name that mode's own budget's (the receipt's ``start_room``). The
    Map yields first for returned facts and words (``map_first``), and normally for an optional excerpt. An owned
    local Nano start tests both the Map and the returned material beside the excerpt's pointer instead;
    ``listed``, the parts list a cold return's accepted view showed (``replay_book_maps``), stands as shown.
    ``map_held`` (a numberless refusal's first pass, #4321): the Map stays as shown and yields for nothing there, neither
    its own test nor a returned word or optional excerpt; the next refusal's books rung takes its parts.
    Held heads yield last (``held_notes.head_steps``). A map frame that holds them passes ``held_least(addressed,
    physical)``, the request beside these host forms with memory at its shortest forms (``shortest``'s measure, for a
    view already sent too), and ``held_bound``, the window's own bound for a head: a start's keeps its work room, a
    view already sent has the window less its reply reserve. The indexes and the registry answer to the physical
    window alone in every frame, with or without heads (owner 2.11.2026, ``context_layout.WHOLE_OR_OUTLINE_STEPS``).
    A head steps only when both hold: this walk left no outline untaken that the physical window still holds whole,
    and the request still exceeds ``held_bound``; then one at a time. So where a start misses its own bound while the
    physical window holds the whole index, neither yields: that start has less work room, as a start without heads
    has there. A target, a soft frame or a requested saving shortens no head. Optional reference sections check
    ``optional_fits`` beside lawful tellings and the physical bound or measured running goal. A refusal can have
    no numeric limit; an unknown window without a refusal offers no reason to shorten them. Where Nano's budget frames the start,
    price the whole excerpt also beside the map's own memory level and lawful tellings. Its existing cuts are not
    new losses for the excerpt. If this fits the window but the whole-excerpt walk needs extra untold forms for the
    target, the excerpt's map is the budget's (``start_room``), not the window's.
    """
    from ouroboros.held_notes import HeldNoteSection, head_steps

    receipts = [*previous, *listed]
    physical = floor_allowances(window_tokens=window or None, output_reserve_tokens=reserve,
                                non_memory_tokens=0, calibration_ratio=ratio)["physical"]

    def finish(remaining, outline_left=False):
        if held_least is not None and physical is not None and not outline_left:
            def fits(forms):  # as the request stands first: memory is priced at its shortest forms only past the bound
                return (measure is not None and measure(forms) <= held_bound) or held_least(forms, physical) <= held_bound
            remaining = max(0, remaining - head_steps(sections, receipts, fits))
        return receipts, remaining

    def reserve_bound(addressed):  # Nano's held-forward rooms with the memory this request already carries; None off such a start
        if optional_reserves is None:
            return None
        return (*optional_reserves, sum(view_tokens(addressed.get(part.section_id, part.full_text)) for part in sections
                                       if reserve_memory_section(part)))

    def fit(addressed, level=None):
        return optional_fits(addressed, level, reserves=reserve_bound(addressed))

    def keeps(part, addressed):  # True whole, False the window's map, else the budget's or the rooms' (``start_room``)
        whole = fit(addressed)
        if whole == NANO_RESERVES_ROOM or budget_mode != "nano" or optional_walk is None or part.operative_view is None:
            return whole
        shown = optional_walk(addressed)
        cuts = untold_forms(shown.snapshot, shown.level)
        if whole and not cuts:
            return True
        reader = predicted_section(part)["reader"] if root and task_id else ""
        mapped = optional_walk({**addressed, part.section_id: relocated_text(part, reader, start_room=budget_mode)})
        if not whole and not fit(addressed, mapped.level):
            return False
        return budget_mode if cuts - untold_forms(mapped.snapshot, mapped.level) else True

    rooted = bool(root and task_id)  # this actor reads a retained text back; else only the Map's own source reader
    def without_excerpt(addressed):
        if not prefer_map:
            return addressed
        return {**addressed, **{part.section_id: relocated_text(
            part, predicted_section(part)["reader"] if rooted else "", start_room=False)
            for part in sections if part.section_id in OPTIONAL_STEPS and part.section_id not in addressed
            and part.operative_view is not None and len(part.operative_view) < len(part.full_text)}}

    def pending(addressed):  # an optional excerpt Nano's held-forward rooms have not priced: this frame's own allowance decides nothing for it
        return optional_reserves is not None and any(part.section_id in OPTIONAL_STEPS and part.section_id not in addressed
            and part.operative_view is not None and len(part.operative_view) < len(part.full_text) for part in sections)

    def map_first(addressed, start_room):
        """The Map yields before my human's and people's returned words, the facts beside them and an optional excerpt:
        where one of them would step beside the whole Map, the Map takes its parts and that section is priced again
        beside them. Tokens the Map's step saved, 0 where it had none to take (no such test, no reader, already taken)."""
        return sum(address_section(part, receipts, addressed, root=root, task_id=task_id, retain=retain, start_room=start_room)
                   for part in sections if maps_told and not map_held and part.section_id in BOOK_MAPS
                   and part.section_id not in addressed and (rooted or part.reader))

    if measure is None or not window or not rooted:
        if optional_fits is not None:  # the only reference forms reachable without a measured window or a reader
            addressed = section_views(sections, receipts)
            # With no window fact the Map answers its own test first: only the owner's target presses there.
            for part in sorted(sections, key=lambda p: p.section_id not in BOOK_MAPS):
                mapped = part.section_id in BOOK_MAPS and maps_told and not (window or map_held) and (rooted or part.reader)
                if part.section_id in addressed or not (part.section_id in OPTIONAL_STEPS or mapped):
                    continue
                whole = maps_told(without_excerpt(addressed)) if mapped else keeps(part, addressed)
                if not prefer_map and whole is not True and not mapped and measure and map_first(addressed, whole or False):
                    whole = keeps(part, addressed)
                if whole is not True:
                    saving = max(0, saving - address_section(part, receipts, addressed, root=root, task_id=task_id,
                                                               retain=retain, start_room=whole or False))
        if measure is None or not window:
            return finish(saving)
    addressed = section_views(sections, receipts)
    candidates = [part for part in sections if part.section_id not in addressed
                  and part.section_id not in PROTECTED and not isinstance(part, HeldNoteSection)
                  and part.operative_view is not None and len(part.operative_view) < len(part.full_text)
                  and (rooted or part.section_id in BOOK_MAPS and part.reader) and not (map_held and part.section_id in BOOK_MAPS)]
    if not candidates:
        return finish(saving)
    # No step reaches a shorter form (a pointer follows the operative view) and memory only adds to a request.
    least = bare({**addressed, **{part.section_id: min((part.full_text, part.operative_view), key=view_tokens)
                                  for part in candidates}}) if bare and not index_check else None
    if least is not None and least > physical:  # every price this walk could take exceeds the window
        measure = shortest = lambda _addressed, *_physical: least
        maps_told = maps_told and (lambda _addressed: False)  # the Map steps for it unpriced too
    initial = current = measure(addressed)
    bound = allowance if allowance is not None else physical
    if (bound is None or current <= bound) and saving == 0 and not pending(addressed) and not index_check:
        return receipts, 0  # this frame's allowance holds the request as it stands: nothing yields, a head least
    soft = bound is not None and bound < physical
    excess = max(0, saving - slack)  # what a window or a refusal measured; slack never outlines
    fits = None  # what this start can send, uncovered owner words whole: priced when a step needs it
    outline_left = False  # an index or the registry the physical window still holds whole: a head waits for it
    order = {name: i for i, name in enumerate((*HOST_STEPS, *WHOLE_OR_OUTLINE_STEPS))}
    for part in sorted(candidates, key=lambda p: (p.section_id in WHOLE_OR_OUTLINE_STEPS,
                                               order.get(p.section_id, len(HOST_STEPS)))):
        if part.section_id in addressed:
            continue
        if (bound is None or current <= bound) and initial - current >= saving:
            if not pending(addressed) and not index_check:
                break
            if not (part.section_id in OPTIONAL_STEPS and optional_fits is not None
                    or index_check and part.section_id in INDEX_STEPS):
                continue  # only the local reserve and physical index prices still speak
        if part.section_id in OPTIONAL_STEPS and optional_fits is not None:
            shown = len(receipts)
            stood = (bound is None or current <= bound) and initial - current >= saving
            whole = fit(addressed) if stood and optional_reserves is not None else keeps(part, addressed)
            if not prefer_map and whole is not True and map_first(addressed, whole or False):
                whole = keeps(part, addressed)
            if whole is not True:
                address_section(part, receipts, addressed, root=root, task_id=task_id, retain=retain, start_room=whole or False)
            if len(receipts) > shown:
                current, fits = measure(addressed), None
            continue
        if fits is None:
            sent_least = shortest(addressed, physical) if shortest else current  # memory at its shortest forms
            fits = sent_least <= physical
        own_fit = index_check(addressed, physical) if index_check and part.section_id in INDEX_STEPS else None
        fits_physically = fits if own_fit is None else own_fit
        if part.section_id in WHOLE_OR_OUTLINE_STEPS and fits_physically and (soft or initial - current >= excess):
            outline_left = True
            continue  # an outline is a physical step, never a start-room or slack choice
        mapped = maps_told is not None and part.section_id in BOOK_MAPS
        telling = part.section_id in TELLING_SPARED or mapped
        spared = part.section_id in WINDOW_ONLY or telling
        if part.section_id in WINDOW_ONLY and window_bound is not None and sent_least <= window_bound:
            continue  # the window's start bound holds it beside memory's shortest forms: no soft frame shortens it
        test = maps_told if mapped else told
        whole = telling and (test(without_excerpt(addressed)) if test else window_bound is None or current <= window_bound)
        if part.section_id in TELLING_SPARED and not whole and map_first(addressed, False):  # the Map yields first
            current, fits = measure(addressed), None
            whole = test(without_excerpt(addressed)) if test else window_bound is None or current <= window_bound
        if whole is True:
            continue  # the frame holds it beside my shortest telling (the Map: beside every item at one): it stays
        start_room = ((not spared and budget_mode or True) if soft and fits_physically else False) \
            if not telling else whole  # spared: the window's own room; told: the window's fact, or the Map's budget
        if address_section(part, receipts, addressed, root=root, task_id=task_id, retain=retain, start_room=start_room):
            current, fits = measure(addressed), None
    return finish(max(0, saving - (initial - current)), outline_left)


def step_book_map(plan: Any, mode: str, *, maps: Optional[bool] = None) -> Optional[Any]:
    """``plan`` with its required handbook's next yield (``yield_for_book``) in ``mode``'s shown view, for an unread
    start whose first request cannot go out (Low takes optional maps then ``BOOK_MAPS`` when ``maps`` holds; Nano
    takes only optional maps such as DESIGN, never the Body Map); None where nothing is left, the frame holds no captured
    core, or its shown view is not this capture's rendering. Only the yielded section's text changes: memory, its
    notes, mode, schemas and reserves stay as the start chose them."""
    from ouroboros.context_fit import _governance_blocks, _request_tokens
    from ouroboros.section_floor import reheaded, render_sections

    core = getattr(plan, "core", None)
    if (core is None or mode not in ("low", "nano") or getattr(plan, f"{mode}_projection", None) is None
            or not core.required_book_tokens()):
        return None
    shown = plan.projection(mode)
    governance = _governance_blocks(None, core, mode="low")
    common = governance[0] if not isinstance(governance[0], str) else ()
    rows = list(shown.memory_facts.get("host_sections_addressed", ()))
    allow_maps = (mode == "low") if maps is None else bool(maps and mode == "low")
    stepped = yield_for_book((*core.dynamic_head_sections, *common), rows, core, maps=allow_maps)
    system = json.loads(shown.system_content_json)

    def rendered(receipts):  # the common block and the head of the changing block, as this capture renders them
        return (render_governance(governance, section_views(common, receipts))[0], render_sections(
            core.dynamic_head_sections, core.dynamic_head_text, section_views(core.dynamic_head_sections, receipts)))

    (common_text, head), (after, new_head) = rendered(rows), rendered(stepped or rows)
    if (stepped is None or len(system) < 2 or system[0]["text"] != common_text
            or not system[-1]["text"].startswith(head)):
        return None
    new = [{**system[0], "text": after}, *system[1:-1], reheaded(system[-1], head, new_head)]
    tail = json.loads(shown.continuation_messages_json) if shown.continuation_messages_json is not None else None
    old, size = (_request_tokens(blocks, shown.user_content_json or plan.user_content_json, current_messages=tail,
                                 supplementary_messages_json=core.supplementary_messages_json,
                                 room_data=shown.room_data, provider=plan.provider, base_url=plan.route_base_url,
                                 api_surface=getattr(plan, "route_api_surface", ""))
                 for blocks in (system, new))
    if size >= old:
        return None
    return dataclasses.replace(plan, **{f"{mode}_projection": dataclasses.replace(
        shown, system_content_json=json.dumps(new, ensure_ascii=False, sort_keys=True), estimated_tokens=size,
        calibrated_tokens=int(size * shown.calibration_ratio),
        book_placement=(shown.book_placement.after_rehead(len(new[-1]['text']) - len(system[-1]['text']))
                        if shown.book_placement is not None else None),
        memory_facts={**shown.memory_facts, "host_sections_addressed": stepped})})
