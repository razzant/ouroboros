"""Names and sizes of the selected context, read from its captured sources.

A window's source and date, reserve, disagreement and retired history are shared by facts rows, Settings and size
failures (``window_projection``); a size failure names its round's own refused request (``remember_size_refusal``).
An integrating start's facts row also names the gate's shortest telling by kind (``start_facts``), its draw kept on
the captured core. The view's largest parts by producer kind and its largest single part are the facts row's, the size
terminal's and the native room fact's one set of named sizes (``largest_parts``), said by ``largest_parts_text``."""
from __future__ import annotations

import pathlib
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros import memory_floor as floor, memory_view as mv
from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, REQUIRED_BOOK_CHOICES, REQUIRED_BOOK_UNFIT_KEY, bound_host_row, host_row_intact
from ouroboros.memory_waiting import text as waiting_text
from ouroboros.utils import update_json_locked, utc_now_iso

CONTEXT_FACTS_NAME = "ouroboros_context_facts"
LOW_START_EPISODE = "low_start_episode.json"  # under state/: the open Main-line periods of Low starts, by cause
SIZE_REFUSAL_KEY = "_context_size_refusal"  # in a task's usage: its round's latest size refusal, whole
FALLBACK_PRESEND_SIZE_KEY = "_fallback_presend_size"  # deciding failure beside the walk's proven unsent alternatives
#: In a task's usage: the refused sends no request has told yet, each its own two counts (``size_refusal.counts``),
#: queued as their calls end (``llm_observability.SendRefusals``) and told once by the next facts row.
REFUSED_SENDS_KEY = "_refused_sends"
_REFUSED_SEND_KIND = "ouroboros_refused_send"
FRESH_FACTS_KEY = "_context_facts_fresh"  # in a task's usage: its newest facts row's digest until a call may carry it out
_REFUSAL_BASES = {"provider_stated": "provider stated",
                  "exact_local_count": "derived from an exact local count before sending",
                  "anchored_estimate": "derived from a refusal that stated no number"}
_SIZE_BASES = {"provider_stated": "provider stated", "sent_estimate": "from the bytes it sent",
               "round_estimate": "this round's estimate",
               "exact_local_count": "exact local count before sending, no provider response",
               "known_window_prediction": "host prediction before sending, no provider response"}


def focus_line(messages, fingerprint, written, view):
    """The self-authored focus: whole when it changed or no intact facts row in view carries it,
    else one line with its fingerprint and age, so an unchanged focus is not repeated every round."""
    import json

    from ouroboros.context_budget import host_row_intact

    body = json.dumps(view, ensure_ascii=False, sort_keys=True)
    if any(row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME and body in str(row.get("content") or "")
           and host_row_intact(row) for row in messages):
        return f"self-authored focus unchanged, {written} (fingerprint {str(fingerprint)[:12]}; whole in an earlier facts row in view)"
    return ("self-authored focus, the line my human reads under this work's name, "
            f"{written} (dated data, not owner instructions): " + body)


def memory_snapshot(plan):
    core = getattr(plan, "core", None)
    return mv.snapshot_from_json(core.memory_view_json) if core and core.memory_view_json else None


def system_block_origins(message, plan, mode=""):
    """The leading system row's producer kinds, witnessed at assembly and bound to its logical blocks."""
    from ouroboros.context_assembly_trace import digest

    project = getattr(plan, "projection", None)
    if not callable(project) or message.get("role") != "system":
        return []
    witnesses = getattr(project(mode or getattr(plan, "initial_mode", "max")), "assembly_witnesses", ())
    if not witnesses:
        return []
    content = message.get("content")
    blocks = content if isinstance(content, list) else [content]
    origins = [None] * len(blocks)
    for row in witnesses:
        kind, index = row.get("producer_kind"), row.get("block")
        if row.get("source_kind") != "system_block" or not kind or type(index) is not int or not 0 <= index < len(blocks):
            continue
        block = blocks[index]
        text = block.get("text") if isinstance(block, dict) else block
        if isinstance(text, str) and len(text) == row.get("carrier_chars") and digest(text) == row.get("carrier_sha256"):
            origins[index] = kind
    return origins


def block_label(origins, index):
    return (origins[index] if index < len(origins) else None) or "system block (origin unrecorded)"


def _producer_kind(messages, index, first_user):
    """Who produced a transcript row, the kind the size facts count: typed metadata its producer's binding still vouches
    for, never the text. A typed host row is its producer's while bound to its exact text (``host_row_intact``) and a
    recorded review dispute while its source binding verifies (``_review_source_ref``); the owner's and principals'
    words and my outward replies keep their delivery type, bound or not. An old merge into a typed row or another row
    no binding vouches for is an ordinary delivered row."""
    from ouroboros.context_budget import OWNER_ROW_KINDS, OWNER_WORDS_KIND, host_row_intact
    from ouroboros.context_compaction import _capsule_metadata, _review_source_ref
    from ouroboros.review_history_view import REVIEW_HISTORY_MESSAGE_KEY
    from ouroboros.review_resident_rows import _review_index_identity

    row = messages[index]
    if _review_index_identity(row) is not None:
        return "review decisions"
    if _review_source_ref(row) is not None:
        return "recorded review disputes"
    meta = _capsule_metadata(row)[1]
    if meta:
        return "my notes" if meta.get("authorship") == "actor" else "recovery address records"
    kind = row.get(HOST_CONTEXT_KIND_KEY)
    if kind in OWNER_ROW_KINDS:
        return "owner and principal words" if kind == OWNER_WORDS_KIND else "my outward replies"
    if kind or row.get(REVIEW_HISTORY_MESSAGE_KEY):
        return str(kind) if kind and host_row_intact(row) else "other delivered rows"
    if row.get("role") == "tool" or row.get("tool_calls"):
        return "tool calls and results"
    if row.get("role") == "assistant":
        return "my replies"
    return "assignment" if index == first_user else "other delivered rows"


def producer_parts(messages, tool_schemas, *, plan=None, active_effort="", density=1.0, provider=None,
                   mode="", system_origins=None, raw_units=None, api_surface=None, schema_reference=None):
    """Named contributions to one context estimate, as ``(kind, name, rows, tokens)``.

    Group by the existing dialogue units and typed producers. An inspector supplies its already
    inventoried units; their standalone fold prices do not enter this accounting. A system row
    split into witnessed blocks counts as one row of each kind those blocks name.
    """
    from ouroboros.context_compaction import context_units
    from ouroboros.context_measurement import _compact_json, producer_prompt_chars, reconcile_prompt_parts
    from ouroboros.reasoning_artifacts import split_reasoning_parts

    first_user = next((i for i, row in enumerate(messages) if row.get("role") == "user"), -1)
    units = context_units(messages, scope="dialogue") if raw_units is None else raw_units
    if system_origins is None:
        system_origins = system_block_origins(messages[0], plan, mode) if messages else []
    surface = getattr(plan, "route_api_surface", "") if api_surface is None else api_surface
    provider = getattr(plan, "provider", "") if provider is None else provider
    weights, body, schemas, total = producer_prompt_chars(
        messages, tool_schemas, provider=provider, reasoning_effort=active_effort, api_surface=surface,
        base_url=getattr(plan, "route_base_url", ""), schema_reference=schema_reference)
    parts = split_reasoning_parts(
        messages, units, weights, provider=provider, api_surface=surface, first_user=first_user,
        system_origins=system_origins, producer_kind=_producer_kind, block_label=block_label, compact_json=_compact_json)
    return reconcile_prompt_parts(parts, body, schemas, total, density)


def part_kinds(parts):
    """Each producer kind's tokens, unique transcript rows and parts, largest tokens first —
    one accounting wherever a view names what fills the request, no part aggregated twice."""
    kinds: Dict[str, list] = {}
    for kind, _name, rows, tokens in parts:
        total = kinds.setdefault(kind, [0, set(), 0])
        total[0], total[2] = total[0] + tokens, total[2] + 1
        total[1].update(rows)
    return sorted(kinds.items(), key=lambda item: (-item[1][0], item[0]))


LARGEST_SINGLE = "largest single "  # the label of the largest single part when its kind does not already name it


def largest_parts(view, *, measured, raw_units=None):
    """The view's three largest parts by producer kind and its largest single part, as ``[label, tokens]`` pairs: the
    named sizes the facts row, the size terminal and the native room fact each frame and calibrate as their own
    (``measured``: the view's measured density, else raw estimates) in the request shape of the view's plan and
    ``active_effort``, over the one walk every named-size view shares (``producer_parts``, ``raw_units`` its dialogue
    units when the caller already walked them; ``part_kinds``).
    ``kind ×N`` counts the transcript rows of a kind that spans several. The single part is a unit's id (else its
    block or kind), said once: beside its kind when it is that kind's only part, else as a last pair labelled
    ``LARGEST_SINGLE`` (pairs, the size terminal's stored form that a same-task checkpoint carries across versions).
    Many small rows of one kind read as the one part they are, so a resident kind that only grows is visible
    (BIBLE P1): facts, no advice (owner 09.10 5A). The review decisions say
    their records and current/earlier split from the parts' typed meta (``review_resident_rows.decisions_split``)."""
    density = float(view.accumulated_usage.get("_context_measurement_density") or 1.0) if measured else 1.0
    parts = producer_parts(view.messages, view.tool_schemas, plan=view.context_fit_plan,
                           active_effort=getattr(view, "active_effort", ""), density=density,
                           mode=getattr(view, "active_context_mode", ""), raw_units=raw_units)
    kinds = dict(part_kinds(parts))
    top = list(kinds.items())[:3]
    own_kind, name, _rows, tokens = max(parts, key=lambda part: part[3])
    alone = kinds[own_kind][2] == 1 and own_kind in dict(top)  # the largest part is a named kind's only part
    from ouroboros.review_resident_rows import decisions_split  # the review parts' typed counts, never their text

    split = decisions_split(view.messages) if "review decisions" in dict(top) else ""
    named = [[kind + (f" ×{len(rows)}" if len(rows) > 1 else "") + (f" ({split})" if split and kind == "review decisions"
              else "") + (f" ({name})" if alone and kind == own_kind != name else ""),
              total] for kind, (total, rows, _parts) in top]
    return named if alone else [*named, [LARGEST_SINGLE + name, tokens]]


def largest_parts_text(pairs):
    """``largest_parts`` (or an older writer's ``[label, tokens]`` pairs) as one clause: the kinds, then the largest
    single part after a semicolon."""
    said = [(str(label).startswith(LARGEST_SINGLE), f"{label} ~{int(tokens):,}") for label, tokens in pairs]
    return "; ".join(filter(None, (", ".join(text for single, text in said if not single),
                                   *(text for single, text in said if single))))


def memory_facts(plan, mode, messages=()):
    """Captured memory facts, absent from visible facts rows. A delegated child or nanny is told only what its read of
    my other conversations lacks (``registry_fact``); an integrating focus, its measures, marks and waiting classes:
    on the owner's Max with a known window, the build's Max room (``memory_floor.measure_text``: the gate's need, the
    ordinary need, the measure by whose part it is) and how that build settled, a lowered one with its cause, in the
    build's own mode (its start's Low or Nano: a later route may take it lower; else the current mode).
    A cold restore builds a new capture; the task's historical ``plan.start`` is separate and may be unknown.
    my memory: the story with its pages no part or account holds yet (how many, their tokens, the rooms holding
    most of them) and the rooms' lines; what this view shows only by address and, beside it, the held note heads
    that stand whole where the window took that from memory (``held_heads_fact``); my other conversations read
    without the Project registry (``registry_fact``); marks and waiting classes
    with their count, oldest date, list reader and closure act. Where the gate priced a shortest telling, what it is
    made of by kind (``start_facts``) rides the measure.
    Counted from the captured snapshot and its receipt; measures only, no advice and no
    threshold. Without a Max room fact (the owner's Low or Nano, an unknown window) it names the memory alone."""
    snapshot = memory_snapshot(plan)
    if snapshot is None:
        return ""
    if (told := getattr(plan.projection(mode), "memory_line", None)) is not None:
        return _unseen(told, messages)  # a start sent again after a sleep: the measures of the capture it was drawn from
    if snapshot.spec.role in DELEGATED_FOCUS_ROLES:
        return _unseen(registry_fact(snapshot).removeprefix("; "), messages)
    receipt = plan.projection(mode).memory_facts or {}
    room, blocks, pages = receipt.get("max_room"), receipt.get("blocks") or {}, floor.unfolded_pages(snapshot)
    composition = start_facts(plan, snapshot, receipt)
    if not room:
        line = (f"memory: story {blocks.get('story_tokens', 0):,} ({floor.pages_text(pages)}) + rooms "
                f"{blocks.get('room_tokens', 0):,}")
    else:
        line = "Max room in this captured build: " + floor.measure_text(room, parts=True, pages=pages, composition=composition)
        if room.get("cause") == "held":
            line += "; Max held" + (f" by cuts {', '.join(room['cuts'])}" if room.get("cuts") else "")
        elif room.get("cause") in ("crowded", "route"):  # any other value is a measure without a settled cause
            cause = floor.lowered_cause(room)  # Nano where protected words left the Low frame no room
            start = str((getattr(plan, "start", None) or ("",))[0])
            built = start if start in ("low", "nano") else mode  # the captured build's mode, not a later route's
            ran = "Nano, temporarily, for the window" if built == "nano" else floor.TEMPORARY_LOW
            line += f"; {ran}, cause {cause}" + (
                ", a disclosed fact of this route: folding memory or dropping tool schemas cannot make room here"
                if cause == "route" else "")
    if preference := receipt.get("first_contact_preference"):
        form = "the body map at its parts and addresses" if preference == "maps" else "a smaller memory view"
        line += f"; first send chose {form} after a refusal on its planned connection; that refusal stated no window"
    shown = floor.addressed_text((receipt.get("floor") or {}).get("steps") or {})
    line += (resident_fact(plan, snapshot, receipt) + (f"; shown only by address: {shown}" if shown else "")
             + held_heads_fact(plan, receipt) + registry_fact(snapshot) + f"; marks in view {len(snapshot.marks)}"
             + waiting_text(snapshot.waiting))
    return _unseen(line, messages)


def _unseen(line, messages):
    """``line``, or "" when a facts row in view already carries it."""
    return "" if any(message.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME
                     and f" | {line} | " in f" | {message.get('content') or ''} | " for message in messages) else line


def registry_fact(snapshot):
    """What my other conversations may lack when this capture read them without the Project registry
    (``store_status["project_registry"]``): a running work bound only to its Project is not placed by it
    (``memory_room_activity.running_by_room``) and a closed Project's closure notice is not linked to its closure
    (``memory_sealing.linked_rows``). A fact of the capture, never a waiting class; "" when the registry was read or
    this view reads no other conversations."""
    error = snapshot.store_status.get("project_registry")
    return (f"; my other conversations were read without the Project registry ({error}): a running work bound only "
            "to a Project may be missing or misplaced there, and a closed Project's closure notice may show as an open "
            "row") if error else ""


def held_heads_fact(plan, receipt):
    """``; held note heads: N tokens stand whole``, beside what memory yielded to the window: held heads yield to the
    window last (``memory_floor._host_steps``), so at such a start their room came out of memory's farthest forms. ""
    when no held head stands whole in this view or the window took nothing from memory: what only an owner's mode
    target took (``by_budget``) is not the window's."""
    from ouroboros.held_notes import HeldNoteSection

    fact = receipt.get("floor") or {}
    steps = fact.get("steps") if "preference" not in fact else fact["preference"]  # exclude advisory cuts
    if sum((steps or {}).values()) <= int(fact.get("by_budget") or 0):
        return ""
    stepped = {row["section_id"] for row in receipt.get("host_sections_addressed", ()) if row.get("held_note_form")}
    tokens = sum(floor.view_tokens(part.full_text) for part in plan.core.dynamic_sections
                 if isinstance(part, HeldNoteSection) and part.section_id not in stepped)
    return f"; held note heads: {tokens:,} tokens stand whole" if tokens else ""


RESIDENT_BASIS = "estimator tokens, JSON characters / 4, of this view's own text; provider tokens not counted"


def resident_fact(plan, snapshot, receipt):
    """``; resident here, …``: what my own authored parts that stay in every request cost in this view as its fit drew
    it (``memory_floor.kept_level``): the marks block, the selected accounts and this room's block, with the date this
    captured view was first measured and the basis; a part the view does not draw is named, never printed as 0.
    Facts only (owner 1A, 26.11.2026: marks stay whole and I tidy them myself): no advice and nothing acts on them.
    Kept on the captured core per level, like ``start_facts``, so a facts row reprints nothing while they stand."""
    held = vars(plan.core).setdefault("_resident_facts", {}) if hasattr(plan.core, "__dict__") else {}
    level = floor.kept_level(snapshot, receipt)
    if level.addressed not in held:
        held[level.addressed] = _resident_text(snapshot, level)
    return held[level.addressed]


def _resident_text(snapshot, level):
    if not snapshot.active:
        return f"; resident parts not measured: my memory is not active ({snapshot.store_status.get('state')})"
    gone, spec, sizes = dict(level.addressed), snapshot.spec, []
    ordinary = [mark for mark in snapshot.marks if not mark.get("late_review")]
    if ordinary:  # the same piece the view's room price keeps (``memory_view._room_parts``)
        chars = snapshot.piece(("marks",), lambda: mv._marks_text(ordinary))
        sizes.append(f"my marks block {floor.tokens_of(chars):,} ({len(ordinary)} marks)")
    elif spec.marks != "none":
        sizes.append("my marks none")
    if spec.story:
        told: Dict[str, List[Dict[str, Any]]] = {}
        for entry in snapshot.story:
            if entry.get("told_by"):
                told.setdefault(entry["told_by"], []).append(entry)
        accounts = [entry for entry in snapshot.story if entry.get("kind") == "account" and not entry.get("told_by")]
        chars = sum(mv.json_chars("\n".join(mv._page_lines(entry) + mv._told_lines(entry["id"], told))) for entry in accounts)
        sizes.append(f"my selected accounts {floor.tokens_of(chars):,} ({len(accounts)})" if accounts else "my selected accounts none")
    room = snapshot.room if spec.room_page or spec.room_lanes or spec.origin_words else None
    if room:
        steps = tuple((step, gone.get(step, ())) for step in mv._ROOM_STEPS)
        chars = snapshot.piece(("room", steps), lambda: mv._room_text(room, gone), lambda: mv.room_block_chars(snapshot, gone))
        sizes.append(f"this room's block {floor.tokens_of(chars):,}")  # the price ``room_chars`` keeps, never a draw
    if not sizes:
        return ""
    return (f"; resident here, measured {utc_now_iso().replace('T', ' ')[:16]} UTC ({RESIDENT_BASIS}): "
            + ", ".join(sizes))


def resident_marks(root, plan) -> Dict[str, Any]:
    """The ``memory_mark`` receipt's total: the marks block this focus's view draws (its captured spec, over the acting
    marks as they stand after the change), the same text and price ``resident_fact`` reads at the next capture. A
    focus without a captured view that keeps marks gets the fact that it was not measured, never a number; so does a
    failed read of the store or of the captured view: the change is saved, only this total is unread."""
    import sqlite3
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.store import StoreError

    try:
        snapshot = memory_snapshot(plan) if plan is not None else None
        if snapshot is None or snapshot.spec.marks == "none":
            return {"measured": False, "why": "this focus holds no captured view that keeps marks"}
        marks = [mark for mark in mv._capture_marks(ChronicleStore(root), snapshot.spec, mv.room_labeler(root))
                 if not mark.get("late_review")]
    except (OSError, TimeoutError, ValueError, KeyError, TypeError, sqlite3.Error, StoreError) as exc:
        return {"measured": False, "why": f"the marks could not be read: {type(exc).__name__}"}
    chars = mv.json_chars(mv._marks_text(marks)) if marks else 0
    return {"marks": len(marks), "tokens": floor.tokens_of(chars), "basis": RESIDENT_BASIS + ", read after this change"}


_SHORT_BASIS = {"request": " with no memory", "route": " with no memory and no tool schemas"}  # ``lowered_need``


def mode_words(plan, mode):
    """The facts row's mode: a Low the window took from my human's Max named so beside that choice, with its recorded
    cause (``context_measurement.mode_cause``) and, where this capture's Max room did not hold for that same cause
    (a cold restore's capture may have lowered for another), its shortfall on that cause's basis
    (``memory_floor.lowered_need``); Max says Max is not measured where the row's own window text knows no window
    (``row_window``), whatever its start, a rebind or restore onto an unknown window too, and a window learned later
    (a rebind, a refusal) is a measured Max. A first send that a refusal recorded on its connection lowered (the Body
    Map at its parts, every telling kept) is the same Low, temporarily, for the window; its cause is that refusal, which
    stated no window."""
    preferred = str(getattr(plan, "preferred_mode", "") or "")
    if mode == "low" and preferred == "max":
        from ouroboros.context_fit import FIRST_CONTACT_START
        from ouroboros.context_measurement import mode_cause

        facts = (plan.projection(mode).memory_facts or {}) if hasattr(plan, "projection") else {}
        room = facts.get("max_room")
        room = room if isinstance(room, dict) else {}
        saved_maps = getattr(plan, "start", None) == ("low", FIRST_CONTACT_START["maps"])
        if facts.get("first_contact_preference") == "maps" or (saved_maps and room.get("cause") not in ("crowded", "route")):
            return f"{floor.TEMPORARY_LOW.lower()} (my human's mode: max); cause {FIRST_SEND_REFUSED}"
        cause = mode_cause(plan, mode)
        same = cause in floor.LOWERED_CAUSES and room.get("cause") in ("crowded", "route") and floor.lowered_cause(room) == cause
        short = floor.lowered_need(room)[1] - room["window"] if same else 0
        return (f"{floor.TEMPORARY_LOW.lower()} (my human's mode: max)" + (f"; cause {cause}" if cause else "")
                + (f"; short {short:,}{_SHORT_BASIS.get(cause, '')}" if short > 0 else ""))
    if mode == "max" and plan is not None and row_window(plan).usable is None:
        return "max (window not known: Max not measured)"
    return mode


#: Why a first send was lowered by what its connection refused before (``context_fit._prefer_first_contact``).
FIRST_SEND_REFUSED = "a larger request was refused on this connection before, and the refusal stated no window"
_LOW_START_WHY = {
    "memory": "my memory did not fit the window beside the work's room even in its shortest tellings",
    "request": "even with no memory, what the request itself carries tips this start over the window on {model}",
    "route": ("on {model} the window cannot hold my core, the body map and the rest of this start beside the work's "
              "room even with no memory; folding my memory cannot change that"),
}


def low_start_line(plan, mode, task_id):
    """The owner's Main line for a fresh start of an integrating focus that the window took from my human's Max
    (to Low, temporarily, or to Nano where protected words leave the Low frame no room), named in the mode
    it got, by its Max room's cause (``memory_floor.lowered_cause``: memory, what the request itself carries, or the
    route). Its Max room exists only on the owner's Max with a known window. No numbers: the task's own facts keep
    them. "" for every other start: a held start, a delegated child or nanny, the owner's Low or Nano, an unknown
    window."""
    receipt = (plan.projection(mode).memory_facts or {}) if plan is not None else {}
    room = receipt.get("max_room")
    if receipt.get("role") in DELEGATED_FOCUS_ROLES:
        return ""
    if mode == "low" and receipt.get("first_contact_preference") == "maps":  # lowered by a recorded refusal: no Max room
        return (f"Task {task_id} runs in Low for now, not in your Max: {FIRST_SEND_REFUSED}; my memory keeps every "
                "telling and the body map stands at its parts and addresses. Your setting stays Max.")
    if not isinstance(room, dict) or room.get("cause") not in ("crowded", "route"):
        return ""
    ran = "Nano" if mode == "nano" else "Low"  # protected words the Low frame could not hold beside its reply reserve
    why = _LOW_START_WHY[floor.lowered_cause(room)].format(model=str(getattr(plan, "model", "") or "") or "this route")
    return (f"Task {task_id} runs in {ran} for now{floor.REQUIRED_BOOK_WHOLE if room.get('book_required') else ''}, not "
            f"in your Max: {why}{'; Low did not fit either' if ran == 'Nano' else ''}. Your setting stays Max.")


def _work_room_levels(plan):
    """A start's work room in eighths of its window, read from its captured view where its receipt has no Max room."""
    try:
        return int(mv.snapshot_from_json(plan.core.memory_view_json).spec.work_room_levels)
    except Exception:
        return 1


def low_start_episode(root, plan, mode, task_id, send):
    """One Main line per open period of each cause (owner A, 07.11.2026, replacing 1B of 29.10; a period per cause by
    the coordinator's option C, 22.11.2026). ``state/low_start_episode.json`` maps each open period's key to ``{since,
    task, levels, room}``: ``memory`` for the installation, ``request:<model>``, ``route:<model>`` and
    ``refusal:<model>`` (a recorded refusal of the first send) for the plan's model. A fresh start that the window took
    from my human's Max (``low_start_line``) sends its line and opens its key's period only when that key has none open;
    while it is open nothing more is sent for that key, and keys are independent, so a route start never silences the
    memory line. A start that holds Max (it runs in Max, its room held, no delegated role) silently closes every open
    period opened in its room (``room_id``) beside its work room (a root keeps two eighths, a chat turn or wake one);
    the others stay open, so lines never alternate as the owner moves between rooms. A start with no Max room (a refused
    first send on a route with no known window) records the same two from its receipt's room and its captured view, so a
    later Max held there closes its period too. Every other start (a delegated child or nanny, the owner's Low or Nano,
    an unknown window no refusal lowered, a held room in a lower mode, as a voice envelope fitted below Max) leaves the
    file as it is. The single episode written before periods (a top-level ``since``) holds no period: the first lowered
    start replaces it. Residual, by design: a period stays open until a start of its opener's room and kind holds Max (a
    room that never starts again, or keeps starting crowded, keeps it open), so later starts of its cause send no line;
    the work's own facts and task card always say Low and the cause. The file is rewritten under its lock in the
    terminal outbox's failure domain; ``send`` runs inside that lock and a period opens only when it queued the line."""
    receipt = (plan.projection(mode).memory_facts or {}) if plan is not None else {}
    room = receipt.get("max_room") or {}
    held = room.get("cause") == "held" and mode == "max" and receipt.get("role") not in DELEGATED_FOCUS_ROLES
    levels = int(room.get("levels") or 0)  # the start's work room in eighths of its window; 0: no Max room
    place = room["room_id"] if "room_id" in room else receipt.get("room_id")
    line = low_start_line(plan, mode, task_id)
    refused = receipt.get("first_contact_preference") == "maps"  # a period of its own, by model, like the route's
    cause = "refusal" if line and refused else floor.lowered_cause(room) if line else ""
    key = cause if cause == "memory" else f"{cause}:{str(getattr(plan, 'model', '') or '')}"

    def periods(bits):  # None leaves the file as it is
        opened = {} if "since" in bits else bits  # the single episode written before periods: none open
        if held:
            kept = {name: bit for name, bit in opened.items()
                    if not (bit.get("room") == place and int(bit.get("levels") or 1) == (levels or 1))}
            return kept if len(kept) < len(opened) else None
        if key in opened or not send(line):
            return None
        return {**opened, key: {"since": utc_now_iso(), "task": task_id, "levels": levels or _work_room_levels(plan),
                                "room": place}}
    if line or held:
        update_json_locked(pathlib.Path(root) / "state" / LOW_START_EPISODE, periods)


def size_refusal_cause(usage):
    """The terminal cause of a size refusal no recovery answered: a known window that holds the view without this task's
    directly required handbook (``context_renewal``) names that incompatibility, else a host forecast or the provider's."""
    if usage.get(REQUIRED_BOOK_UNFIT_KEY):
        return "context_capacity"
    return "context_overflow" if usage.get("reason_code") == "context_overflow" else "llm_api_error"


def remember_size_refusal(ctx, refused, *, measured):
    """Keep the round's latest size refusal whole (``SIZE_REFUSAL_KEY``), where a refusal ends a send: the refused
    request's model, refused-size key (``context_anchor``), route, size with its basis (the provider's statement, an exact
    local count or prediction before sending, else an estimate of the bytes it sent or of the round) and the window it
    was sized against. ``refused``: the round's comparison candidate, a capture or a pre-send refusal's facts;
    ``measured``: the round measured that request, so its ``_context_`` facts describe it. Nothing is taken from another
    attempt: what this refusal does not tell stays unknown. It lives through the round's failed fallback walk, which
    restores none of it (``context_anchor._route_fit_key``), and through its unsent candidates, which refuse nothing;
    an answer clears it and the next round reads none of it. This round's own attempt keeps the required book inside
    that very request (``book``, as its own measurement counted it); only the host's known-window prediction before
    sending also keeps the window its admission judged (``capacity``), the one decomposition ``required_book_fact``
    subtracts from: a request the host sent was admitted with its book, and an exact local count is not in the units
    of the book's estimate. A provider's own refusal keeps the input it takes beside the reply (``input_limit``) and its
    count per token of the host's estimate (``density``), where it states them: this round's retry is sized by them."""
    import math

    from ouroboros.context_anchor import _anchor_model_key
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS
    from ouroboros.size_refusal import for_usage, refusal_measure

    usage, plan = ctx.accumulated_usage, getattr(ctx, "context_fit_plan", None)
    physical = getattr(refused, "physical_context", None)
    own = physical is not None and physical.round_id == f"{usage.get('execution_id') or ''}:round:{ctx.round_idx}"
    measured = bool(measured) and (not own or usage.get("_context_route_fp", "") == physical.route_fp)
    route = physical.route_fp if own else str(usage.get("_context_route_fp") or "") if measured else ""
    refusal = for_usage(usage)
    stated_input, stated_total = (refusal.requested, refusal.requested_total) if refusal.units == "tokens" else (0, 0)
    sent = int(getattr(refused, "prompt_tokens_bounded_estimate", 0) or 0) if own else 0
    if getattr(refused, "predicted_free_tokens", None) is not None:  # a size it does not state stays unknown
        kind, tokens, basis = "input", int(getattr(refused, "estimated_input_tokens", 0) or 0), "known_window_prediction"
    elif getattr(refused, "context_window_tokens", None) and getattr(refused, "input_tokens", None):
        kind, tokens, basis = "input", int(refused.input_tokens), "exact_local_count"
    elif stated_input or stated_total:
        kind, tokens, basis = "input" if stated_input else "total", stated_input or stated_total, "provider_stated"
    elif sent:
        kind, tokens, basis = "input", math.ceil(sent * (physical.measurement_density or 1.0)), "sent_estimate"
    else:
        estimate = int(usage.get("_context_prompt_estimate") or 0) if measured else 0
        kind, tokens, basis = "input", estimate, "round_estimate" if estimate else ""
    reserve = getattr(refused, "response_reserve_tokens", None)
    if reserve is None and basis != "exact_local_count":
        reserve = physical.response_reserve_tokens if own else 0
    slot = {"round": ctx.round_idx, "model": str(getattr(ctx, "active_model", "") or ""),
            "key": _anchor_model_key(plan) if plan is not None else "", "route_fp": route,
            "kind": kind, "tokens": tokens, "basis": basis, "reserve": int(reserve or 0)}
    if basis == "exact_local_count":
        slot["local_window"] = int(refused.context_window_tokens)  # the serving instance's own, which refused it
        slot["reply_limit"] = int(getattr(refused, "max_completion_tokens", 0) or 0)
    elif measured and usage.get("_context_window"):
        slot["window"] = dict(usage["_context_window"])  # the projection this request was sized against
    if basis not in {"known_window_prediction", "exact_local_count"}:  # the provider's own words, not the host's count
        limit, reply, size = refusal_measure(usage, slot["reserve"])  # an input stated, or a total less its reply
        slot.update({**({"input_limit": max(0, limit - min(reply, MAIN_REPLY_RESERVE_TOKENS))} if limit else {}),
                     **({"density": size / sent} if size and sent else {})})
    if own and physical.required_book_tokens:  # that request's own book, never a later measure of its route
        slot["book"] = int(physical.required_book_tokens)
        if basis == "known_window_prediction" and tokens and getattr(refused, "capacity_total_tokens", None):
            slot["capacity"] = int(refused.capacity_total_tokens)  # its admission's own decomposition, in one frame
    usage[SIZE_REFUSAL_KEY] = slot


def size_refusal(usage, round_idx):
    """The latest size refusal of round ``round_idx`` (``remember_size_refusal``); None after its round."""
    slot = usage.get(SIZE_REFUSAL_KEY)
    return slot if isinstance(slot, dict) and round_idx is not None and slot.get("round") == round_idx else None


def _pending_refused_sends(usage):
    return [row for row in usage.get(REFUSED_SENDS_KEY) or ()
            if isinstance(row, dict) and row.get("physical_attempt_id") and row.get("text")]


def _refusal_notices(usage):
    return {f"[CONTEXT_FACTS] {row['text']}": row["physical_attempt_id"] for row in _pending_refused_sends(usage)}


def _carried_notices(notices, messages) -> set:
    # A quotation, even another host row's quotation, is no delivery of this fact.
    return {row["content"] for row in messages if row.get(HOST_CONTEXT_KIND_KEY) == _REFUSED_SEND_KIND
            and isinstance(row.get("content"), str) and row["content"] in notices and host_row_intact(row)} if notices else set()


def refused_sends_in_messages(usage, messages) -> set:
    """Pending physical identities this prepared send carries in their own intact host rows."""
    notices = _refusal_notices(usage)
    return {notices[text] for text in _carried_notices(notices, messages)}


def consume_refused_sends(usage, sent: set) -> list:
    """Take only this dispatch's pairs; their physical sender can return them on a proven-unsent release."""
    rows = _pending_refused_sends(usage)
    if kept := [row for row in rows if row["physical_attempt_id"] not in sent]:
        usage[REFUSED_SENDS_KEY] = kept
    else:
        usage.pop(REFUSED_SENDS_KEY, None)
    return [row for row in rows if row["physical_attempt_id"] in sent]


def append_refused_sends(usage, messages) -> bool:
    """Prepare an intact host row for each untold pair. Never rewrite history; an unsent row consumes nothing."""
    notices = _refusal_notices(usage)
    carried = _carried_notices(notices, messages)
    missing = [bound_host_row(_REFUSED_SEND_KIND, text) for text in notices if text not in carried]
    messages.extend(missing)
    return bool(missing)


def _refused_request_text(slot):
    """One size refusal in its own facts: model, size and basis, and the window that request was sized against."""
    model = f" on {slot['model']}" if slot.get("model") else ""
    estimated = "estimated " if slot.get("basis") in {"known_window_prediction", "sent_estimate", "round_estimate"} else ""
    request = (f"request {slot['kind']} {estimated}{int(slot['tokens']):,} tokens ({_SIZE_BASES.get(slot['basis'], slot['basis'])})"
               f"{model}" if slot.get("tokens") else f"request size unknown{model}")
    reserve = f"; reply reserve {int(slot['reserve']):,}" if slot.get("reserve") else ""
    if slot.get("local_window"):
        reserve += f"; remaining reply room {int(slot['local_window']) - int(slot['tokens']):,}"
        if slot.get("reply_limit"):
            reserve += f"; requested reply limit {int(slot['reply_limit']):,}"
    window = (f"the serving instance's window {int(slot['local_window']):,} total{reserve}" if slot.get("local_window")
              else f"assumed {slot['window']['text']}" if slot.get("window") else f"its window is not known here{reserve}")
    return f"{request}; {window}."


def refusal_frame_facts(usage, round_idx):
    """The size terminal's bracket: the smallest request the round's refusing model refused in this task (its own key,
    never another model's) and the current view's largest parts by kind and its largest single part, raw estimates
    (``largest_parts``, captured by ``context_renewal._cannot_help``)."""
    from ouroboros.context_anchor import REFUSED_INPUTS_KEY

    slot = (usage.get(FALLBACK_PRESEND_SIZE_KEY) or {}).get("size") or size_refusal(usage, round_idx)
    refused = int((usage.get(REFUSED_INPUTS_KEY) or {}).get(slot.get("key") or "") or 0) if slot else 0
    parts = largest_parts_text(usage.get("_context_refusal_frame") or ())
    return "; ".join(fact for fact in (f"smallest refused request ~{refused:,} tokens" if refused else "",
                                       f"largest parts: {parts} by raw estimate of the current view" if parts else "") if fact)


def deciding_size(usage, round_idx):
    """The size refusal of the attempt that decided round ``round_idx``'s terminal, or ``None``: where a configured walk
    restored the round's own failure, that failure's size (``None`` when it was no size refusal: a skipped
    alternative's own refusal stays that alternative's); else the round's latest size refusal (``size_refusal``), never
    an earlier round's. ``request_window_fact`` names this request, and ``required_book_row`` says it was not sent."""
    unsent = usage.get(FALLBACK_PRESEND_SIZE_KEY)
    return (unsent or {}).get("size") if unsent else size_refusal(usage, round_idx)


def request_window_fact(usage, *, overflow=False, round_idx=None, earlier_only=False):
    """The size facts after a terminal's words: the round's latest size refusal (``size_refusal``) as its failure, or
    after a later failure of another kind as an earlier one; else a size or request failure's own stated request and the
    window its round assumed. A configured route's failed walk restored another attempt's ``_context_`` facts, so only
    the failure's own statement stays then. The size terminal adds a directly required handbook, sized by that
    refusal's own facts alone (``required_book_fact``). ``earlier_only``: a resolved outage/deadline terminal
    reads only its round's earlier refusal, even if the mutable last error still names a size failure."""
    kind, slot, walked = usage.get("_last_llm_error_kind"), size_refusal(usage, round_idx), usage.get("_acting_route_failure")
    unsent = usage.get(FALLBACK_PRESEND_SIZE_KEY)
    deciding = deciding_size(usage, round_idx)
    own = deciding is not None and not earlier_only and (overflow or kind == "context_overflow")
    lines = []
    if own:
        lines.append(_refused_request_text(deciding))
    elif not earlier_only and (overflow or kind in {"bad_request", "request_too_large", "context_overflow"}):
        lines.append(_failure_request_text(usage, walked))
    if skips := (unsent or {}).get("skipped"):
        for index, skip in enumerate(skips):
            if size := skip.get("size"):
                last = index == len(skips) - 1 and unsent.get("trailing_skip", True)
                label = "The last alternative" if last else "An earlier alternative"
                route = f" Route: {skip['route']}." if skip["route"] != size.get("model") else ""
                lines.append(f"{label} was not sent: {_refused_request_text(size)}{route}")
            else:
                lines.append(f"Alternative {skip['route']} was not sent: {skip['words']}")
    elif slot is not None and unsent:  # an older checkpoint carried only the last sizing observation
        lines.append("The last alternative was not sent: " + _refused_request_text(slot))
    elif slot is not None and not own:
        lines.append("Earlier in this round, a size refusal: " + _refused_request_text(slot))
    return "".join(f"\n{line}" for line in lines if line) + (required_book_fact(usage, deciding) if overflow and not earlier_only else "")


def _failure_request_text(usage, walked):
    """The last failure's own stated request and the window its round assumed. After a configured route's failed walk
    the restored window and estimate are another attempt's: only the failure's own statement stays, if it made one."""
    from ouroboros.size_refusal import for_usage
    from ouroboros.context_window import WindowRecord

    refusal = for_usage(usage)
    input_tokens, total = (refusal.requested, refusal.requested_total) if refusal.units == "tokens" else (0, 0)
    stated = f"request {'input' if input_tokens else 'total'} {input_tokens or total:,} tokens (provider stated)"
    if walked:
        model = (usage.get("_last_llm_failure") or {}).get("model")
        return f"{stated}{f' on {model}' if model else ''}; its window is not known here." if input_tokens or total else ""
    estimate = int(usage.get("_context_prompt_estimate") or 0)
    request = stated if input_tokens or total else f"request input estimated {estimate:,} tokens" if estimate else "request size unknown"
    window = usage.get("_context_window") or window_projection(WindowRecord("", reserve=int(
        usage.get("_context_response_reserve_tokens") or 0)))
    return f"{request}; assumed {window['text']}."


def required_book_fact(usage, slot=None):
    """At a size refusal: memory stayed as it was because the book is this task's own requirement, named when the
    refused request (``slot``) or the current view carries it (a failed walk restores another route's view, whose
    own size of the book may differ). Its size is the refused request's own; what fits without it comes only from
    that refusal's own decomposition (``capacity``: the host's admission refused the candidate before sending, judging
    its book, size, window and reserve), never from another view or a later measure of the same route; otherwise no
    figure. The Continue it names is the one that terminal's cause gets (``owner_continue``)."""
    from ouroboros.owner_continue import TECHNICAL_REASON_CODES

    book = int((slot or {}).get("book") or 0)
    if not (book or int(usage.get("_context_required_book_tokens") or 0)):
        return ""
    choices = REQUIRED_BOOK_CHOICES.format("; a Continue keeps it" if size_refusal_cause(usage) in TECHNICAL_REASON_CODES else "")
    if not book:
        return f"\nThis task directly requires the whole development handbook, which stayed. {choices}"
    named = f"\nThis task directly requires the whole development handbook (~{book:,} tokens), which stayed"
    if not slot.get("capacity"):
        return f"{named}. {choices}"
    usable = int(slot["capacity"]) - int(slot["reserve"])
    return f"{named}; without it the input is ~{max(0, int(slot['tokens']) - book):,} against {usable:,} usable. {choices}"


def required_book_cause(usage, round_idx):
    """Only the deciding round's own admission can say the request was never sent.
    A skipped alternative, an older round or a size refusal received from the provider cannot."""
    deciding = deciding_size(usage, round_idx) or {}
    unsent = (deciding.get("round") == round_idx and deciding.get("basis") == "known_window_prediction"
              and bool(deciding.get("capacity")))
    return "required_book_unsent" if unsent else "required_book"


def required_book_row(record, cause):
    """Project the saved cause using only host words, including after recovery."""
    from ouroboros.host_notice import fields

    said = ("The next request, with the development handbook this task requires, does not fit this model's window"
            + ("; it was not sent" if cause == "required_book_unsent" else "")
            + ". The transcript and any files written so far are saved. "
            + "If Continue is available, it starts a new episode of the saved work with this same requirement, and may still not fit.")
    return {"text": said, "record": record,
            **fields("context_capacity", step="required_book", details=record.removeprefix("⚠️ "))}


def refusal_route(unfit, route, record):
    """Stamp on a start's refusal (``context_fit.MinimumViewUnfit``, raised by the fit or the early bound) what its
    notices name of the route: the serving program (``agent_dispatch``'s guidance) and the window in effect with its
    source, basis and date (``window_projection``; ``realtime_setup.capacity_notice`` credits it). Returns ``unfit``."""
    unfit.route_model = str(route.get("model") or "")
    unfit.server_program = ((route.get("_resolved_target") or {}).get("ollama_record") or {}).get("protocol")
    unfit.window = window_projection(record, book_bound=unfit.book_bound)
    return unfit


# A window limit's source in a person's words (``window_projection``, the refusal's Details in ``realtime_setup``).
WINDOW_SOURCES = {"user_setting": "set in Settings", "owner_ack": "owner confirmation",
                  "provider_metadata": "server metadata", "local_health": "local serving window",
                  "server_metadata": "the server's own window", "accepted": "an accepted request of that size"}


def window_observation_minute(value: str) -> str:
    """Keep a catalogue date as a date; keep the UTC marker on a known instant."""
    return value if len(value) <= 10 else mv._minute(value)[:17]


def window_projection(record, *, under_way: bool = False, book_bound=None):
    """Pure sourced projection shared by Main, Settings and terminal failures. ``under_way``: the reader is a Main
    work, whose requests after its start are read at ``admitted``; a single-shot caller sizes by ``usable`` alone.
    A refusal's number names its basis (``WindowLimit.basis``): a stated number, a local instance's exact count before
    sending, or a numberless refusal's inference (an anchored estimate or confirmation of an existing total); a row
    stored before bases were kept says so."""
    from dataclasses import asdict

    limit = record.limiting if book_bound is None else book_bound[1]
    observed = limit.observed_at if limit else ""
    source = limit.source if limit else "unknown"
    labels = WINDOW_SOURCES
    label = labels.get(source, source)
    dated = f"{label} {window_observation_minute(observed)}".strip()
    if source == "refusal":
        dated += f" ({_REFUSAL_BASES.get(limit.basis, 'basis not recorded')})"
    if book_bound is not None:
        admitted, _, charged = book_bound
        credit = f"window {limit.tokens:,} {limit.kind}: {dated}" if limit else "window unknown"
        return dict(tokens=limit.tokens if limit else None, kind=limit.kind if limit else "unknown",
                    source=source, observed_at=observed, basis=limit.basis if limit else "", admitted=admitted,
                    reserve=charged, text=f"{credit}; available input {admitted:,}; reserve charged {charged:,}")
    if limit:
        text = f"window {limit.tokens:,} {limit.kind}: {dated}; usable input {record.usable:,}"
        if under_way and (record.admitted or 0) > record.usable:  # read more favourably than a start is sized
            text += (f" at a start, {record.admitted:,} for a request under way (the reply is counted outside this "
                     "total until a size refusal says it is inside)")
    else:
        text = "window unknown"
        if record.accepted:
            text += f"; accepted input ≥ {record.accepted:,} ({window_observation_minute(record.accepted_at)})"
    text += f"; reply reserve {record.reserve:,}"
    contradiction = asdict(record.contradicted_by) if record.contradicted_by else None
    if contradiction and record.limiting == record.contradicted_by:
        for stated in record.declared:
            if stated.source in {"user_setting", "owner_ack"} and stated.tokens > record.limiting.tokens:
                text += f"; {labels[stated.source]} {stated.tokens:,} capped by the serving window"
    elif contradiction:
        label = labels.get(contradiction["source"], contradiction["source"])
        text += (f"; {label} says {contradiction['tokens']:,} {contradiction['kind']}"
                 f" ({window_observation_minute(contradiction['observed_at'])})")
    if record.retired_ack:
        stamp = window_observation_minute(str(record.retired_ack.get("ts") or "date unknown"))
        text += f"; old confirmation {record.retired_ack['window_tokens']:,}, {stamp} — not used"
    return dict(tokens=limit.tokens if limit else None, kind=limit.kind if limit else "unknown",
                reserve=record.reserve, source=source, observed_at=observed, contradiction=contradiction,
                retired_ack=record.retired_ack, usable=record.usable, admitted=record.admitted, text=text,
                basis=limit.basis if limit else "")


def row_window(plan, reserve=0):
    """The plan's window as its facts row reads it, one reading for the window text and the mode's words: a rebind
    onto an unknown window drops the plan's record, and a refusal another work recorded is read from the store."""
    from ouroboros.context_window import resolve_window

    return resolve_window(plan, int(reserve or 0), bound=getattr(plan, "window_witness_bound", True))


def window_fact(plan, reserve):
    if plan is None:
        return ""
    return window_projection(row_window(plan, reserve), under_way=True)["text"]


# --- the gate's shortest telling by kind ---------------------------------------------------------

_STORY = {"account": "accounts", "teller": "accounts", "told_records": "accounts", "story_status": "story headings",
          "account_status": "story headings", "framing": "story headings", "unavailable": "story headings"}
_ROOM = {"work": "finished works standing as lines", "task_gist": "task gist lines", "task_facts": "task fact lines",
         "project_words": "my human's words in this room", "origin": "my human's words that started this work",
         "note": "my notes", "notes": "my notes", "room_record": "this room's records", "told_records": "this room's records",
         "room_rows": "this room's rows by count", "conversation_gist": "far works' gists"}
_PIECES = {"owner_words": "my human's words for this work", "late_reviews": "late reviews", "marks": "marks"}


def telling_parts(snapshot: mv.MemoryViewSnapshot, telling: int,
                  chars: Optional[Tuple[Dict[str, int], Dict[str, int]]] = None) -> List[List[Any]]:
    """The gate's shortest telling (``memory_floor.telling_level``) by kind, its ``telling`` tokens split per block by
    cumulative characters (``kind_chars``, or ``chars`` already read from it): the story block's ``tokens_of`` over its
    kinds, the room block's over its kinds, and what the gate's figure adds beyond them (its floor note) named as such.
    The kinds sum to ``telling``. [] where the parts do not cover the drawn text or the memory is not active."""
    if chars is None and snapshot.active and telling:
        chars = kind_chars(snapshot)
    if chars is None or not snapshot.active or not telling:
        return []
    story, room = chars
    story_tokens, room_tokens = floor.tokens_of(sum(story.values())), floor.tokens_of(sum(room.values()))
    total: Dict[str, int] = {}
    for kinds, tokens in ((story, story_tokens), (room, room_tokens),
                          ({"the floor note": 1}, telling - story_tokens - room_tokens)):
        for kind, share in _split(kinds, tokens):
            total[kind] = total.get(kind, 0) + share
    return [[kind, tokens] for kind, tokens in sorted(total.items(), key=lambda item: (-item[1], item[0])) if tokens]


def kind_chars(snapshot: mv.MemoryViewSnapshot, key: Any = None) -> Optional[Tuple[Dict[str, int], Dict[str, int]]]:
    """``(story, room)``: each block's JSON characters at the telling level by kind, read from the renderer's own exact
    parts (one draw of that level); each part is named once, a joining blank line goes with the part it follows, and
    each block's kinds sum to that block's characters. None where the parts do not cover the drawn text."""
    from ouroboros.context_timing import counted
    from ouroboros.memory_form_facts import memory_composition

    level = floor.telling_level(snapshot)
    counted("view_compositions", key=(key, level.addressed))  # the start's one draw, beside view_renders
    try:
        blocks = memory_composition(snapshot, level)["blocks"]
    except ValueError:  # the parts do not cover the renderer's text: no itemized measure, never a guessed one
        return None
    story: Dict[str, int] = {}
    for row in blocks["story"]["parts"]:
        kind = _story_kind(row)
        story[kind] = story.get(kind, 0) + row["json_chars"]
    room: Dict[str, int] = {}
    pieces, last = blocks["room"]["pieces"], "this room's headings and facts"
    for row in blocks["room"]["parts"]:
        if row["kind"] != "separator":
            last = _room_kind(row, pieces[row["piece"]])
        room[last] = room.get(last, 0) + row["json_chars"]
    return story, room


def _story_kind(row: Mapping[str, Any]) -> str:
    if row["kind"] in _STORY:
        return _STORY[row["kind"]]
    if row["kind"] in ("story_record", "story_records", "story_quotes"):
        kinds = {source.get("kind") for source in row["sources"]}
        if kinds & {"part", "telling"}:  # a run that holds a part is named as before; one with a telling, by it
            return "parts" if "part" in kinds else "tellings"
        return {"lead": "pages standing as leads", "whole": "pages whole"}.get(row["form"], "pages by opening, address or count")
    return "old story"  # the helper's retelling and transfers, whole or as a room's line


def _room_kind(row: Mapping[str, Any], key: Any) -> str:
    head = key[0] if isinstance(key, list) and key else key
    if head in _PIECES:
        return _PIECES[head]
    sources = [source for source in row["sources"] if isinstance(source, dict)]
    if head == "room":
        if row["kind"] == "room_row":  # a reaction is the renderer's place fact: no words of its own
            return ("my replies" if any(s.get("kind") == "ouroboros" for s in sources) else
                    "my human's words in this room" if any(s.get("owner_side") for s in sources) else
                    "reactions in this room" if sources and all(s.get("kind") == "place_fact" for s in sources)
                    else "words here not recorded as mine or my human's")
        if row["kind"] == "task_fact":  # a work's line whole: its telling stands here, no reply of it in this room
            return "works with a gist but no reply here" if row["form"] == "whole" and any(
                s.get("gist_source") for s in sources) else "task fact lines"
        return _ROOM.get(row["kind"], "this room's headings and facts")
    if row["kind"] in _ROOM:
        return _ROOM[row["kind"]]
    return "my human's words elsewhere" if any(s.get("owner_side") for s in sources) else "far conversations as lines"


def _split(chars: Mapping[str, int], tokens: int) -> List[Tuple[str, int]]:
    """``tokens`` over ``chars``'s kinds by cumulative share: the parts sum to ``tokens`` exactly."""
    total, through, used, out = sum(chars.values()), 0, 0, []
    for kind, size in chars.items():
        through += size
        share = tokens * through // total if total else 0
        out.append((kind, share - used))
        used = share
    return out


# --- once per start ------------------------------------------------------------------------------

def start_facts(plan: Any, snapshot: mv.MemoryViewSnapshot, receipt: Mapping[str, Any]) -> str:
    """The composition of the gate's shortest telling by kind where this projection's Max room fact priced a telling,
    else "". The telling level's characters by kind (one draw) depend on the captured view alone and are kept on the
    plan's captured core, so a plan rebound over that core reuses them and another core never sees them; the telling's
    tokens are read from this projection's fact every time. A failure drops the composition, never the facts row."""
    core = plan.core
    held = vars(core).setdefault("_start_facts", {}) if hasattr(core, "__dict__") else {}  # beside the core's fields
    fact = receipt.get("max_room") if isinstance(receipt.get("max_room"), Mapping) else {}
    try:
        if not fact.get("telling") or not snapshot.active:
            return ""
        if "chars" not in held:
            held["chars"] = None  # a draw that fails is remembered for this core, not retried at every facts row
            held["chars"] = kind_chars(snapshot, hash(core.memory_view_json))
        return ", ".join(f"{kind} {int(tokens):,}" for kind, tokens in
                         telling_parts(snapshot, int(fact["telling"]), held["chars"])) if held["chars"] else ""
    except Exception:  # the composition is a segment of the facts row: its failure drops it alone
        return ""


# The names a refused request's parts carry (``context_start_bound`` and ``context_fit``'s refusals).
_SECTION_NAMES = {"shared_understanding": "overview"}
_GOVERNANCE_NAMES = {"system": "system prompt", "bible": "constitution"}
_ANONYMOUS_PREFIXES = {"stable", "dynamic", "head", "governance"}  # ``section_floor.capture_sections``' positional ids


def _largest_first(parts: Iterable[Tuple[str, int]]) -> Tuple[Tuple[str, int], ...]:
    return tuple(sorted(((name, size) for name, size in parts if size), key=lambda part: (-part[1], part[0])))


def refusal_parts(core: Any, sections: Iterable[Any], receipts: Iterable[Mapping[str, Any]], schemas: Iterable[Any],
                  shown: Any, user_content_json: str, *, mode: str, provider: str,
                  reasoning_effort: str, api_surface: str = "") -> Tuple[Tuple[str, int], ...]:
    """Named sizes, in estimator tokens and largest first, of what a request the fitter refused holds.

    Host sections by their producer's name (governance as ``system prompt`` and ``constitution``, a report by its
    family, positional sections summed as ``other host sections``) in the forms the walk chose; the connections text,
    the assignment and the tool schemas; the story and the room only when memory was rendered (``shown``).
    """
    from ouroboros.context_measurement import tool_schema_tokens
    from ouroboros.section_floor import section_views

    sections = tuple(sections)
    views = section_views(sections, receipts)
    sizes: Dict[str, int] = {}
    for part in sections:
        family, (prefix, _sep, index) = getattr(part, "report_family", ""), part.section_id.rpartition("_")
        name = (_GOVERNANCE_NAMES.get(family, family) if family else "other host sections"
                if prefix in _ANONYMOUS_PREFIXES and index.isdigit() else _SECTION_NAMES.get(part.section_id, part.section_id))
        sizes[name] = sizes.get(name, 0) + mv.json_chars(views.get(part.section_id, part.full_text)) // 4
    for parts, text in ((core.semi_stable_sections, core.semi_stable_text), (core.dynamic_sections, core.dynamic_text),
                        (core.dynamic_head_sections, core.dynamic_head_text)):
        if not parts and text:  # a core captured as plain text: its sections are drawn from it whole
            sizes["other host sections"] = sizes.get("other host sections", 0) + mv.json_chars(text) // 4
    sizes["connections"] = mv.json_chars(core.connections[mode == "nano"]) // 4
    sizes["assignment"] = len(user_content_json) // 4
    sizes["tool schemas"] = tool_schema_tokens(list(schemas), provider=provider, reasoning_effort=reasoning_effort, api_surface=api_surface)
    if shown is not floor.NO_VIEW:
        sizes["story"], sizes["room"] = floor.tokens_of(shown.story_chars), floor.tokens_of(shown.room_chars)
    return _largest_first(sizes.items())


def context_fit_event_fields(usage: Dict[str, Any], reply_usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Observability fields for ``llm_round`` and empty-response events, including estimate-vs-actual delta."""
    from ouroboros.event_usage import event_token_counts

    est = int(usage.get("_context_prompt_estimate") or 0)
    actual = event_token_counts(reply_usage).get("prompt_tokens") if isinstance(reply_usage, dict) else None
    known_actual = isinstance(actual, int) and not isinstance(actual, bool)
    delta = ({"actual_prompt_tokens": actual, **({"prompt_tokens_estimate_delta": actual - est} if est > 0 else {})}
             if known_actual else {})
    return {
        "context_route_fp": str(usage.get("_context_route_fp") or ""),
        "estimated_prompt_tokens": est, **delta,
        "context_fit_mode": str(usage.get("_context_fit_mode") or ""),
        "context_profile": str(usage.get("_context_profile") or ""),
        "context_measurement_basis": str(usage.get("_context_measurement_basis") or ""),
        "context_measurement_density": float(usage.get("_context_measurement_density") or 0.0),
        "context_raw_input_tokens": int(usage.get("_context_raw_input_tokens") or 0),
        "context_reply_allowance_tokens": int(usage.get("_context_reply_allowance_tokens") or 0),
        "context_target_total_tokens": usage.get("_context_target_total_tokens"),
        "context_target_input_tokens": usage.get("_context_target_input_tokens"),
        "context_capacity_total_tokens": usage.get("_context_capacity_total_tokens"),
        "context_target_deficit_tokens": usage.get("_context_target_deficit_tokens"),
        "context_capacity_deficit_tokens": usage.get("_context_capacity_deficit_tokens"),
        "context_reclaim_goal_tokens": int(usage.get("_context_reclaim_goal_tokens") or 0),
        "context_target_miss": bool(usage.get("_context_target_miss")),
        "context_automatic_pass_used": bool(usage.get("_context_automatic_pass_used")),
        "context_predicted_capacity_miss": bool(usage.get("_context_predicted_capacity_miss")),
    }


def emit_overflow_retry_skipped(emit_checkpoint, ctx: Any, reason: str, *, rung: Optional[str] = None) -> None:
    emit_checkpoint(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
        "type": "context_overflow_retry_skipped",
        "round": ctx.round_idx,
        "route_fp": str(getattr(ctx.context_fit_plan, "route_fp", "") or ""),
        "reason": reason,
        **({"rung": rung} if rung else {}),
    })
