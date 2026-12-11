"""The floor of the refusal path: the same task continues in a fresh view of its own record.

Owner decision Q1=A (17.10.2026). When the model-free refusal passes and the configured
fallback could not bring a refused request under the window, the task does not end: its
conversation is rebuilt as a seed of what continuity needs, and everything else stays one
address away in an exact checkpoint of the whole transcript. The task id, attempt,
children, budget, route, pending questions and custody are those of the running loop, so
only the view changes. No model is called and nothing is summarized; the mind's own notes
are never dropped for age.

The seed keeps, in their original order: the system view and the assignment; every delivered
message (the owner's and principals' words typed at delivery, review feedback, notices, and
any row written before host state was bound to its text, which may hold merged owner words);
Ouroboros's outward dialogue; the mind's authored notes (actor capsules) and a predecessor's
notes; the current review decisions; the address records the refusal passes wrote since the
newest note; and the mind's own prose since its newest note, including the visible text it wrote
beside a tool call. Chosen reads (their whole exchange) and explicitly restored sources stay whole; the image (or its
exact floor placeholder) a leaving batch's viewing call attached before its results leaves with it. The record lists each removed tool exchange since the
newest note with its typed facts, shown or never shown. Unasked tool units, replies
the notes already cover, host state the host sends afresh (facts, clock, roster and skill snapshots,
bound and unchanged), superseded review copies and earlier address records leave the view;
one host record names the checkpoint that holds them exactly. Owner 29.10 Q1=A:
if that seed still exceeds the physical window, the oldest whole rows may leave to an
exact copy by address and the work continues. Among them host records and tool results
leave first and the owner's words last (CHECKLISTS item 18; BIBLE P1: operative human
guidance stays whole; ``_cut_tier``); core, assignment, notes, current review decisions,
chosen reads, host state its producer would send again unchanged, the newest owner turn,
the newest exchange and what arrived after the last act stay, and a call leaves only with
all its results, never while its native replay is unconsumed (``_cut_units``). Owner 1A
(28.11): before the mind's prose and the owner's words, the review part of a record whose
change the data shows ended (the task accounts' ``concluded``) is shown in place as its
decision list, every reviewer's words one read away; it never leaves. An irreducible view,
or a candidate that does not shrink, still refuses, and so does an excess a directly
required handbook alone causes (owner 1.11.2026).
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import Counter
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence, Tuple

from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_ROW_KINDS, REQUIRED_BOOK_UNFIT_KEY, bound_host_row

RENEWAL_RECORD_NAME = "ouroboros_view_renewal"
log = logging.getLogger(__name__)


def _is_note(row: Dict[str, Any], *, folded: bool = False) -> bool:
    """An actor capsule: a note the mind authored and kept; ``folded``: one it wrote at its own fold (a ``view:`` id),
    never the memory floor's account of owner commitments (a ``unit:`` id, ``memory_floor.owner_note_capsule``)."""
    from ouroboros.context_compaction import _capsule_metadata

    capsule, meta = _capsule_metadata(row)
    return bool(capsule and meta and meta.get("authorship") == "actor"
                and (not folded or str(meta.get("unit_id") or "").startswith("view:")))


def _newest_note(messages: Sequence[Dict[str, Any]]) -> int:
    return max((i for i, row in enumerate(messages) if _is_note(row)), default=-1)


def _restored_address(row: Dict[str, Any]) -> Dict[str, Any]:
    """The exact address of a source the mind restored (``restore_unit_refs``), else ``{}``.

    A restored source is a host source view built at the actor's request (``route_fp == "actor"``);
    the refusal passes' address records carry the refused route instead (review r2, 18.10)."""
    from ouroboros.context_compaction import _capsule_metadata

    capsule, meta = _capsule_metadata(row)
    if not (capsule and meta and meta.get("retention") == "source_view" and meta.get("route_fp") == "actor"):
        return {}
    return {"checkpoint_ref": meta["checkpoint_ref"], "unit_id": meta["unit_id"], "raw_sha256": meta["source_unit_sha256"]}


def restored_sources(messages: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Addresses of the sources the mind restored in this view, in order (a restore made in the same call as
    a note sits before that note)."""
    return [address for row in messages if (address := _restored_address(row))]


def units_since_note(messages: Sequence[Dict[str, Any]], observation: Any, *, usable_input: Any = None,
                     density: float = 1.0) -> str:
    """Typed facts of every tool exchange that leaves the view after the newest note, each named shown or never shown
    to me.

    Plan item 16 (review r1, 17.10): the record indexes what left the view since the newest note, so a
    renewal never hides which calls ran (a child started, a commit attempted) or which results the mind
    never saw. Every physical exchange the seed lets go is named (``_protocol_spans``, with the seed's chosen-read
    rule), also one the mind may not fold (an image its viewing call attached before the results), by the same
    positional, hash-bound address as a unit. The facts are ``context_source_view._unit_facts`` without error texts
    (the physical floor stays lean; each reader keeps them one read away); exposure is the usable-send evidence
    (``_exposed_units``); unknown exposure reads as never shown.
    """
    from ouroboros.context_source_view import _exposed_units, _unit_facts, chosen_read_rows

    newest = _newest_note(messages)
    spans = {start: end for start, end in _protocol_spans(messages).items() if start > newest}
    kept = chosen_read_rows(messages, spans, usable_input=usable_input, density=density)
    units = [_exchange_unit(messages, start, end) for start, end in spans.items() if start not in kept]
    shown = _exposed_units(list(messages), units, observation if isinstance(observation, dict) else {})
    return "\n".join(f"{_unit_facts(messages, unit, error_text=False)}\n  {'shown to me' if unit.unit_id in shown else 'never shown to me'}"
                     for unit in units)


def _exchange_unit(messages, start, end):
    """The exchange from call row ``start`` to ``end`` as a unit (``context_units`` builds the same one when the mind
    may fold it); an image without a textual descriptor or embedded image data keeps the address without a source
    projection."""
    from ouroboros import context_compaction as compaction
    from ouroboros.context_budget import _AtomicUnit

    unit = compaction._unit_from_slice(messages, start, end, trace_refs_by_tool_call_id={})
    if unit is None:
        rows = list(messages[start:end + 1])
        raw = compaction._canonical_bytes(rows)
        sha = compaction._sha256(raw)
        unit = _AtomicUnit(unit_id=f"unit:{start}:{end}:{sha[:16]}", start=start, end=end, raw_sha256=sha,
                           raw_size_bytes=len(raw), source_text="", source_sha256="", predicted_reclaim_tokens=0,
                           context_size_tokens=compaction._context_tokens_for_messages(rows, 1.0), generation=0,
                           lineage_hashes=(sha,), source_refs=())
    return unit


def _image_attachment(row):
    """An image the viewing tool attached while its batch ran (``tools/vision.attach_local_image_to_context``): an
    untyped user row of image blocks (or their exact ``context_images.image_placeholder`` forms, in either reader
    rendering), each beside the caption block it records itself (``_caption``). Any other key, block or text makes it a
    row of its own that stays: a notice the host writes before closing an interrupted call
    (a Resume's ``budget_pause._resume_disclosure``), a reply merged into the row, a row of another producer, an altered
    placeholder."""
    from ouroboros.context_images import image_placeholder

    def _floor_placeholder(block):
        if not isinstance(block, dict) or not block.get("_evicted_image"):
            return False
        return any(block == image_placeholder(block, reader_available=available) for available in (True, False))

    content = row.get("content")
    if row.get("role") != "user" or set(row) != {"role", "content"} or not isinstance(content, list):
        return False
    images = [block for block in content if isinstance(block, dict) and block.get("type") in ("image_url", "image")]
    placeholders = [block for block in content if _floor_placeholder(block)]
    media = images + placeholders
    captions = {block.get("_caption") for block in media} - {None, ""}
    return bool(media) and all(any(block is item for item in media) or (
        isinstance(block, dict) and set(block) == {"type", "text"} and block["type"] == "text"
        and isinstance(block["text"], str) and block["text"] in captions) for block in content)


def renewal_seed(messages: Sequence[Dict[str, Any]], *, usable_input: Any = None,
                 density: float = 1.0) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """``(kept rows in order, counts of the rows that leave the view)``; pure, no I/O. A chosen read stays when it fits
    known usable input alone (every chosen read when that is unknown), as at the address rungs. From inside a leaving
    exchange only the image its viewing call attached leaves with it (``_image_attachment``); any other row stays."""
    from ouroboros.anthropic_native_custody import custody_private_key
    from ouroboros.context_budget import host_row_intact
    from ouroboros.context_compaction import _capsule_metadata
    from ouroboros.llm_messages import DISPLAY_KEY, shown_content
    from ouroboros.loop_messages import _visible_round_text
    from ouroboros.main_context_authority import PREDECESSOR_NOTES_NAME
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, obsolete_review_index_positions
    from ouroboros.context_source_view import chosen_read_rows
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
    from ouroboros.send_clock import CLOCK_ROW_NAME

    spans = _protocol_spans(messages)
    keep_read = chosen_read_rows(messages, spans, usable_input=usable_input, density=density)
    attached = {i for start, end in spans.items() if start not in keep_read for i in range(start + 1, end)
                if _image_attachment(messages[i])}
    resent = _restated_host_kinds() | {CONTEXT_FACTS_NAME, CLOCK_ROW_NAME, RENEWAL_RECORD_NAME}

    note = _is_note
    first_user = next((i for i, row in enumerate(messages) if row.get("role") == "user"), -1)
    newest_note = _newest_note(messages)
    superseded = set(obsolete_review_index_positions(messages))
    kept: List[Dict[str, Any]] = []
    left = {"tool_rows": 0, "covered_replies": 0, "host_rows": 0, "restored_sources": 0, "projected_replies": 0}
    for i, row in enumerate(messages):
        role, kind = row.get("role"), row.get(HOST_CONTEXT_KIND_KEY)
        tool_row = role == "tool" or bool(row.get("tool_calls"))
        projected_reply = (role == "assistant" and i > newest_note and isinstance(row.get(DISPLAY_KEY), dict)
                           and row[DISPLAY_KEY].get("text") != row.get("content")
                           and not any(custody_private_key(key) for key in row))
        if (i in keep_read or _restored_address(row) or (i == 0 and role == "system") or i == first_user or kind in OWNER_ROW_KINDS or note(row)
                or kind == PREDECESSOR_NOTES_NAME or (row.get(REVIEW_CONTEXT_INDEX_KEY) and i not in superseded)):
            kept.append(row)
        elif tool_row or projected_reply:
            left["tool_rows" if tool_row else "projected_replies"] += 1
            shown = shown_content(row) if role == "assistant" and i > newest_note else None  # a lane's view, maybe ""
            prose = shown if isinstance(shown, str) else _visible_round_text(shown)  # blocks: their visible text alone
            if prose and prose.strip():
                kept.append({"role": "assistant", "content": prose})  # words beside a call or its omitted fragments
        elif (_capsule_metadata(row)[0] or kind == RENEWAL_RECORD_NAME) and i > newest_note:
            kept.append(row)  # address records and earlier renewal indexes since my newest note: what left, with facts
        elif (_capsule_metadata(row)[0] or row.get(REVIEW_CONTEXT_INDEX_KEY)
              or (kind in resent and host_row_intact(row))):
            left["host_rows"] += 1  # older addresses, superseded review copies, state the host sends afresh
        elif role == "assistant" and i <= newest_note:
            left["covered_replies"] += 1
        elif i in attached:
            left["tool_rows"] += 1  # the image a leaving batch's viewing call attached before its results
        else:
            kept.append(row)  # every delivered message and my replies since my newest note
    return kept, left


def publish_reclaimed_transcript(ctx: Any, rebuilt: list, *, by: str = "compaction") -> None:
    """Publish a reclaim candidate as the live transcript (the same seams every pass uses: a refusal pass,
    ``loop_round_limits``, and a renewal). ``by`` names the rewrite for the next send's prefix record: a refusal pass or
    a renewal is no fold."""
    from ouroboros import loop
    from ouroboros.loop_tool_execution import prune_reclaim_trace_refs
    from ouroboros.transcript_prefix import sanction_rewrite
    from ouroboros.usage_accounting import invalidate_task_cache_splits

    invalidate_task_cache_splits(ctx.task_id)
    ctx.messages[:] = rebuilt
    sanction_rewrite(ctx.tools._ctx, by)
    ctx.tools._ctx.messages = ctx.messages
    loop.seal_task_transcript(ctx.messages)
    prune_reclaim_trace_refs(ctx.tools._ctx, ctx.messages)


def notes_as_input(ctx: Any) -> int:
    """Return each verified note of mine that still stands as an ``assistant`` row as the host's input, as every note
    now returns (``context_compaction._capsule_message``); how many rows changed. A work saved before notes returned
    so can resume at any time, and a note shown as a turn of mine teaches a model to say it aloud or answer with it.
    Called at a fresh request's head (a round's, after its queued fold settled on the view it was chosen on; a forced
    final's, which a resumed work may send first) before it is fitted, sealed and observed: only the working copy's
    role changes (text, metadata, ``view:`` id and visible hash stay; the positional ``unit:`` id moves as it must),
    published as any rewrite is, so the next send's prefix record names it; no stored checkpoint, artifact or chat row
    is rewritten."""
    rows = [{**row, "role": "user"} if row.get("role") == "assistant" and _is_note(row) else row for row in ctx.messages]
    if moved := sum(new is not old for new, old in zip(rows, ctx.messages)):
        publish_reclaimed_transcript(ctx, rows, by="notes_as_input")
    return moved


def renew_after_refusal(limit_ctx: Any, tools: Any) -> bool:
    """Publish the renewal seed for a round that ended in a size refusal; False when renewal cannot help."""
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.loop_llm_call import RESTORED_UNKNOWN_ROUND_KEY
    from ouroboros.loop_model_call import CONTEXT_REFUSAL_ROUND_KEY

    usage = limit_ctx.accumulated_usage
    # This round's own size refusal decides, not the kind a configured fallback failed with afterwards
    # (its resource refusal stays recorded beside the renewal; the next primary call clears it).
    if (usage.get(CONTEXT_REFUSAL_ROUND_KEY) != limit_ctx.round_idx
            or isinstance(usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict) or usage.get("_pending_transport_outcome")):
        return False
    messages = limit_ctx.messages
    before = len(messages)
    root = limit_ctx.drive_root or limit_ctx.drive_logs.parent
    schemas = getattr(limit_ctx, "tool_schemas", None)
    density = usage.get("_context_measurement_density") or 1.0
    plan = getattr(tools._ctx, "context_fit_plan", None)
    from ouroboros.context_anchor import main_input_anchor
    from ouroboros.context_measurement import _ordinary_rows, measured_book_placement

    capacity = usage.get("_context_capacity_total_tokens")
    reserve = usage.get("_context_response_reserve_tokens") or 0
    book = int(usage.get("_context_required_book_tokens") or 0)
    mode = usage.get("_context_fit_mode") or getattr(limit_ctx, "active_context_mode", None)
    placement = measured_book_placement(plan, mode, messages) if book and mode else None
    shape = dict(provider=getattr(plan, "provider", ""), reasoning_effort=getattr(limit_ctx, "active_effort", ""),
                 base_url=getattr(plan, "route_base_url", ""), api_surface=getattr(plan, "route_api_surface", ""))
    anchor = None
    # Keep the round's pricing basis; handbook placement only decides how to remove the handbook.
    if (usage.get("_context_measurement_basis") == "fresh_route_usage"
            and usage.get("_context_anchor_input_tokens") is not None):
        anchor, _ = main_input_anchor(usage, plan)
    price = anchor.measure if anchor is not None else lambda raw: math.ceil(raw * density)
    # renewal_seed and physical_window_cut retain this leading row in every trial.
    ordinary_lead = _ordinary_rows(messages[:1], placement)[0] if placement is not None else None

    def measure(rows):
        return price(estimate_context_prompt_tokens(rows, schemas, **shape))

    def ordinary_measure(rows):
        if ordinary_lead is not None:
            return measure([ordinary_lead, *rows[1:]])
        return measure(rows) - book

    def ordinary_fine(rows):  # the physical cut's ``fine``: those rows' characters, unrounded, of the same request shape
        rows = [ordinary_lead, *rows[1:]] if ordinary_lead is not None else rows
        return estimate_context_prompt_tokens(rows, schemas, chars=True, **shape)
    # A required handbook is kept, never paid for: only what a view without it could not hold renews or cuts,
    # and an excess nothing measures is not guessed onto my memory. A known window that holds that view is the
    # task's typed incompatibility (``context_capacity``); an unknown one proves none.
    if book and (capacity is None or ordinary_measure(messages) + reserve <= capacity):
        usage[REQUIRED_BOOK_UNFIT_KEY] = capacity is not None
        return _cannot_help(limit_ctx, plan)
    usable = capacity - reserve if capacity is not None else None
    from ouroboros.review_history_view import materialize_change_parts
    # Whole-checkout review rows hand over to their parts here, so the seed keeps the parts and they leave; when
    # nothing renews, the cut works on what stands (never parts beside the rows they replace).
    seed, record = renewal_view(messages, observation=getattr(tools._ctx, "_last_context_observation", None),
                                drive_root=root, task_id=limit_ctx.task_id, measure=measure, usable_input=usable,
                                density=density, hand_over=lambda rows: materialize_change_parts(tools._ctx, rows))
    if capacity is not None and ordinary_measure(seed) + reserve > capacity:
        from ouroboros.context_input_selection import helper_owner_rows_in_system

        view, cut = physical_window_cut(current_accounts(tools._ctx, seed), drive_root=root, task_id=limit_ctx.task_id,
                                        measure=ordinary_measure, usable=usable, density=density,
                                        readers=actor_readers(tools._ctx), fine=ordinary_fine,
                                        standing=helper_owner_rows_in_system(tools._ctx, seed))
        if cut:
            seed, record = view, {**(record or {}), "physical_cut": cut}
    if measure(seed) >= measure(messages):
        return _cannot_help(limit_ctx, plan)
    if not record:
        return _cannot_help(limit_ctx, plan)
    publish_reclaimed_transcript(SimpleNamespace(messages=messages, task_id=limit_ctx.task_id, tools=tools), seed,
                                 by="renewal")
    from ouroboros.loop import _emit_checkpoint_event

    _emit_checkpoint_event(limit_ctx.event_queue, limit_ctx.task_id, limit_ctx.drive_logs, {
        "checkpoint_kind": "context_view_renewed", "round": limit_ctx.round_idx, "owner_visible": True,
        "rows_before": before, "rows_after": len(seed), **record})
    return True


def renewal_view(messages, *, observation, drive_root, task_id, measure, usable_input=None, density=1.0,
                 hand_over=None):
    """Pure selection plus exact custody; both drivers price their own final envelope.

    No round flags, dispatch, publication or trace pruning belongs here. ``hand_over`` writes the parts that
    supersede whole-checkout review rows before the seed is chosen (``materialize_change_parts``), so those rows
    leave as host rows; the exact input, never that union, is what the record names and retains. A hand-over that
    wrote parts is progress by itself; other host rows alone are not (a renewal would only retire its own record).
    """
    from ouroboros.artifacts import actor_source_reference, store_actor_source_bytes
    candidate = hand_over(list(messages)) if hand_over else messages
    seed, left = renewal_seed(candidate, usable_input=usable_input, density=density)
    if not (any(left[key] for key in ("tool_rows", "covered_replies", "restored_sources", "projected_replies"))
            or len(candidate) > len(messages)):
        return messages, None
    raw = json.dumps(messages, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    args = dict(category="context_checkpoints", source_id=hashlib.sha256(raw).hexdigest(), data=raw, extension="json")
    source = actor_source_reference(**args)
    index = units_since_note(messages, observation, usable_input=usable_input, density=density)
    projected = left["projected_replies"]
    seed.append(bound_host_row(RENEWAL_RECORD_NAME, (
        "[Host record: working view renewed during context-size recovery. Same task; "
        "nothing summarized; no model called.] Kept, in order: the assignment, every delivered message and "
        "outward dialogue, my notes, my replies since my newest note and the current review decisions. "
        f"Left the view: {left['tool_rows']} tool rows, {left['covered_replies']} replies before my newest note, "
        f"{left['host_rows']} host rows, {left['restored_sources']} sources I restored. "
        + (f"Kept only visible prose from {projected} replies with omitted call fragments. " if projected else "")
        + f"The exact transcript of {len(messages)} rows: {json.dumps(source, ensure_ascii=False, sort_keys=True)}."
        + (f"\nTool units since my newest note (they left the view; each stays exact there):\n{index}" if index else ""))))
    if measure(seed) >= measure(messages):
        return messages, None
    try:
        store_actor_source_bytes(drive_root, task_id, **args)
    except OSError:
        return messages, None
    return seed, {"source": source, **left}


def _current_feedback_positions(messages):
    # The current index keeps decisions whole. Delivery notices from superseded
    # rounds are ordinary rows; retain the newest notice for each review family.
    latest, unknown = {}, set()
    for i, row in enumerate(messages):
        feedback = row.get('review_feedback')
        if not feedback:
            continue
        if not isinstance(feedback, list) or not all(isinstance(item, dict) for item in feedback):
            unknown.add(i)
            continue
        for item in feedback:
            latest[(item.get('surface', ''), item.get('task_id', ''))] = i
    return unknown | set(latest.values())


def _cut_tier(messages, group, superseded, listed=()):
    """The order a physical cut spends a whole unit in, by who produced it as far as typed metadata its producer can
    still vouch for shows (never text): superseded host copies, then host rows still bound to their text and address
    records with valid metadata, then tool exchanges and recorded review disputes bound to their source, then a
    concluded record's review part (``listed``: it stays, shown as its decision list; owner 1A, 28.11), then the mind's
    prose, and outward dialogue with the owner's and principals' words last, together with any delivered row whose
    provenance cannot rule out human words: an untyped row, a typed row whose text no longer matches its binding (an
    older merge appended words to it), an address record or dispute body whose binding fails (CHECKLISTS item 18: the
    owner's words last; BIBLE P1: operative human guidance stays whole)."""
    from ouroboros.context_budget import (OWNER_ROW_KINDS, QUOTE_HANDLES_KIND, REPLY_CITATION_KIND, RETURN_FACTS_KIND,
                                          host_row_intact)
    from ouroboros.context_compaction import _capsule_metadata, _review_source_ref
    from ouroboros.review_history_view import REVIEW_HISTORY_MESSAGE_KEY

    rows = [messages[i] for i in group]
    kinds = {row.get(HOST_CONTEXT_KIND_KEY) for row in rows}
    # The held quote handles are how running work gets my human's words quoted (``tell_task``): shown once per change.
    if kinds & (OWNER_ROW_KINDS | {REPLY_CITATION_KIND, RETURN_FACTS_KIND, QUOTE_HANDLES_KIND}):
        return 5
    if all(i in superseded for i in group):
        return 0
    if group[0] in listed:
        return 3
    head = rows[0]
    capsule, meta = _capsule_metadata(head)
    if capsule:  # a host address record (the mind's notes and restored reads are protected)
        return 1 if meta is not None else 5
    if any(row.get('role') == 'tool' or row.get('tool_calls') for row in rows):
        return 2
    if head.get(REVIEW_HISTORY_MESSAGE_KEY):
        return 2 if _review_source_ref(head) is not None else 5
    if head.get('role') == 'assistant':
        return 4
    return 1 if head.get(HOST_CONTEXT_KIND_KEY) and host_row_intact(head) else 5


def _restated_host_kinds():
    """Host state its producer appends again unchanged whenever no visible copy states it: the roster chain and skill
    snapshots. The facts row and the clock are sampled afresh for every request instead."""
    from ouroboros.peer_roster import ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME
    from ouroboros.skill_context_snapshot import SNAPSHOT_KIND

    return frozenset({ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME, SNAPSHOT_KIND})


def _protocol_spans(messages):
    """``{call row: last result row}``: an assistant row with tool calls through the last tool row before the next
    assistant row, complete or not, with what the host delivered between them (an image a viewing call attached while
    the batch ran; the wire moves such rows after the results, ``llm_messages._order_complete_tool_episodes``), whether
    or not the mind may fold it (``context_units`` lists only foldable, contiguous ones)."""
    spans, i = {}, 0
    while i < len(messages):
        calls = messages[i].get('tool_calls')
        end = i
        if messages[i].get('role') == 'assistant' and isinstance(calls, list) and calls:
            cursor = i + 1
            while cursor < len(messages) and messages[cursor].get('role') != 'assistant':
                end = cursor if messages[cursor].get('role') == 'tool' else end
                cursor += 1
            spans[i] = end
        i = end + 1
    return spans


def _visible_search_parts(blocks, *, responses=False):
    """Ordered non-replayable projections of documented web search results/citations."""
    from ouroboros.llm_messages import route_only_block

    # Report original positions without exposing the provider's tool-use/replay IDs.
    server_positions = {block.get("id"): i for i, block in enumerate(blocks)
                        if block.get("type") == "server_tool_use" and isinstance(block.get("id"), str)}
    records, omitted = [], Counter()

    def emit(kind, positions, entries, item_type, text_fields, *, opaque_fields=(), **binding):
        if not isinstance(entries, list):
            omitted[kind] += 1
            return
        projected, missing = [], []
        for i, entry in enumerate(entries):
            if not isinstance(entry, Mapping) or entry.get("type") != item_type:
                missing.append(i)
                continue
            fields = {key: entry[key] for key in text_fields if isinstance(entry.get(key), str)}
            if item_type == "url_citation":
                fields.update({key: entry[key] for key in ("start_index", "end_index") if type(entry.get(key)) is int})
            if "url" not in fields or set(entry) - set(fields) - {"type", *opaque_fields}:
                missing.append(i)
            if fields:
                projected.append({"index": i, **fields})
        records.append({"kind": kind, "position": positions, **binding, "entries": projected,
                        "coverage": "partial" if missing else "complete_supported_projection", "partial_entries": missing})

    for i, block in enumerate(blocks):
        kind = block.get("type")
        if route_only_block(block):
            continue
        if not responses and kind == "web_search_tool_result":
            key = block.get("tool_use_id")
            server = server_positions.get(key) if isinstance(key, str) else None
            emit("web_search_result", [i], block.get("content"), "web_search_result", ("title", "url", "page_age"),
                 opaque_fields=("encrypted_content",), server_tool_use_position=server)
        elif not responses and kind == "text" and "citations" in block:
            emit("web_search_citation", [i], block["citations"], "web_search_result_location",
                 ("title", "url", "cited_text"), opaque_fields=("encrypted_index",))
        elif responses and kind == "web_search_call":
            action = block.get("action")
            if isinstance(action, Mapping) and "sources" in action:
                emit("web_search_sources", [i], action["sources"], "url", ("url",))
            else:
                omitted["web_search_sources"] += 1
        elif responses and kind == "message":
            parts = block.get("content")
            for j, part in enumerate(parts if isinstance(parts, list) else ()):
                if isinstance(part, Mapping) and part.get("type") == "output_text" and "annotations" in part:
                    emit("web_search_citation", [i, j], part["annotations"], "url_citation", ("title", "url"))
        elif kind not in {"text", "tool_use", "function_call", "server_tool_use"}:
            omitted["unsupported_visible_part"] += 1
    return records, dict(omitted)


def _lost_native_source(row, *, position, source_target):
    """Write only the supported visible projection. Failure leaves an explicit local gap, never a model failure."""
    from ouroboros.anthropic_native_custody import ANTHROPIC_NATIVE_RECEIPT_KEY, native_content_for_exposure
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.openai_responses_custody import items_for_exposure
    from ouroboros.redaction import redact_projection

    is_responses = ANTHROPIC_NATIVE_RECEIPT_KEY not in row
    bound = items_for_exposure(row) if is_responses else native_content_for_exposure(row)
    if bound is None:
        return {"status": "source_unavailable"}
    parts, omitted = _visible_search_parts(bound[1] if is_responses else bound, responses=is_responses)
    if not parts and not omitted:
        return None  # nothing besides ordinary text/calls or entirely route-private content
    if not any(part["entries"] or part["coverage"] == "complete_supported_projection" for part in parts):
        return {"status": "unsupported_visible_shape"}
    reply_complete = not is_responses or bool(bound[0])
    value = {"kind": "native_visible_result_projection", "source_row": position,
             "format": "responses" if is_responses else "anthropic_messages", "reply_complete": reply_complete,
             "parts": parts, "unavailable": omitted}
    projection = redact_projection(value)
    partial = not reply_complete or bool(omitted or projection.records or any(part["partial_entries"] for part in parts))
    # Escaped line separators make the entire source one read_file line, even with multilingual citations.
    data = json.dumps({**projection.value, "redaction_count": len(projection.records)}, ensure_ascii=True,
                      separators=(",", ":"), sort_keys=True).encode("ascii")
    if not source_target or not all(source_target):
        return {"status": "store_unavailable"}
    try:
        ref = store_actor_source_bytes(*source_target, category="native_visible_results", source_id="native-visible-results",
                                       data=data, extension="json", fsync=True)
    except (OSError, ValueError):
        log.warning("Native visible result projection could not be retained", exc_info=True)
        return {"status": "store_unavailable"}
    return {"status": "retained_partial" if partial else "retained_projection", "source": ref, "complete_chars": len(data)}


def _receipt_identity(row):
    from ouroboros.anthropic_native_custody import ANTHROPIC_NATIVE_RECEIPT_KEY
    from ouroboros.openai_responses_custody import RESPONSES_RECEIPT_KEY

    for key, field in ((ANTHROPIC_NATIVE_RECEIPT_KEY, "content_sha256"), (RESPONSES_RECEIPT_KEY, "items_sha256")):
        stored = row.get(key)
        if isinstance(stored, Mapping) and isinstance(digest := stored.get(field), str):
            return digest
    return None


def retain_adopted_native_sources(messages, prepared, *, source_target):
    """Resolve the original rows of accepted fallback candidates; fit can have moved or removed trial rows."""
    from ouroboros.context_budget import NATIVE_VISIBLE_SOURCE_KEY as key

    for i, row in enumerate(prepared):
        marker = row.get(key)
        if not isinstance(marker, dict) or marker.get("status") != "trial":
            continue
        position = marker["position"]
        if 0 <= position < len(messages) and marker["identity"] == _receipt_identity(messages[position]):
            source = _lost_native_source(messages[position], position=position, source_target=source_target)
        else:
            source = {"status": "source_unavailable"}
        published = {k: value for k, value in row.items() if k != key}
        if source is not None:
            published[key] = source
        prepared[i] = published


def native_visible_source_rows(ctx, messages):
    """Inspection-only items in the existing pagination, not selectors or evidence of a model's reading."""
    from ouroboros.context_budget import NATIVE_VISIBLE_SOURCE_KEY
    from ouroboros.delegate_readonly_inputs import selected_one_line_reader
    from ouroboros.tool_capabilities import tool_result_limit

    for position, row in enumerate(messages):
        mark = row.get(NATIVE_VISIBLE_SOURCE_KEY)
        if not isinstance(mark, dict):
            continue
        status = mark.get("status", "source_unavailable")
        body = {"kind": "native_visible_source", "row_position": position, "eligible": False}
        if "source" in mark:
            ref, chars = mark["source"], mark.get("complete_chars")
            if type(chars) is not int or chars < 1:
                yield {**body, "status": "source_unavailable"}
                continue
            reader, binding = selected_one_line_reader(
                ctx, ref, page_chars=min(chars, tool_result_limit("read_file") // 2), complete_chars=chars)
            if reader is None:
                yield {**body, "status": "reader_unavailable"}
                continue
            if binding is None or not binding.target_path.is_file():
                yield {**body, "status": "source_unavailable"}
                continue
            body.update(read={"tool": "read_file", "arguments": {"start_char": 0, **reader}}, complete_chars=chars,
                        read_mode="fixed_cursor" if "start_char" in reader else "paged")
        yield {**body, "status": "source_unavailable" if status == "trial" else status}


def preserve_native_fold_holds(messages, prepared, *, source_target=None, trial=False):
    """A position-preserving scrub keeps local exposure limits and the address of a visible projection, never replay."""
    from ouroboros.anthropic_native_custody import ANTHROPIC_NATIVE_RECEIPT_KEY, native_tool_unit_active
    from ouroboros.context_budget import NATIVE_TOOL_FOLD_HOLD_KEY, NATIVE_VISIBLE_SOURCE_KEY
    from ouroboros.context_source_view import native_exposure
    from ouroboros.openai_responses_custody import RESPONSES_RECEIPT_KEY

    keys = ANTHROPIC_NATIVE_RECEIPT_KEY, RESPONSES_RECEIPT_KEY
    if prepared is messages or not any(any(key in row for key in keys) for row in messages):
        return prepared
    spans = _protocol_spans(messages)
    for i, row in enumerate(messages):
        if not any(key in row and key not in prepared[i] for key in keys):
            continue
        active = i in spans and native_tool_unit_active(messages, i, spans[i])
        whole = native_exposure(row)[0]
        if active or not whole:
            prepared[i] = {**prepared[i], NATIVE_TOOL_FOLD_HOLD_KEY: active or "partial"}
        if not whole and (source_target or trial):
            source = ({"status": "trial", "position": i, "identity": _receipt_identity(row)} if trial else
                      _lost_native_source(row, position=i, source_target=source_target))
            if source is not None:
                prepared[i] = {**prepared[i], NATIVE_VISIBLE_SOURCE_KEY: source}
    return prepared


def _cut_units(messages, *, usable_input=None, density=1.0, standing=()):
    """Eligible whole units in the order a physical cut spends them (``_cut_tier``), oldest first within a tier.

    Protected: the core and assignment, the mind's and a predecessor's notes, chosen reads with their whole exchange
    (when they fit known usable input alone) and restored reads, current review decisions and feedback, current host
    state its producer would send again unchanged (the roster chain, skill snapshots, mark changes and a return's row no
    later row states anew: cutting them frees nothing; an earlier facts row or clock pays, each request samples its own),
    earlier cut records (folded into the new one), the newest owner turn with the citation and return context beside
    it, the newest exchange (the span holding the mind's last reply or tool result, or the batch the host's bound
    record of an outward message closed) and every row after that act, a batch nobody answered yet even when the owner
    spoke after it; before any act, every row after the newest owner turn (with no owner turn either, the last row).
    A call and all its results, complete or not, are one unit (``_protocol_spans``), and an exchange whose native
    replay is still unconsumed stays whole wherever it sits. Work after the newest owner turn is not protected for its
    position: hours of later tool traffic leave before the owner's earlier words do. The standing review part of a
    record whose change the task accounts name concluded (``review_resident_rows.concluded_parts``), outside any
    exchange, is a unit of its own that never leaves: spent, it is shown as its decision list; the third value maps
    each such unit to its record and how it ended."""
    from ouroboros.anthropic_native_custody import native_tool_unit_active
    from ouroboros.context_budget import (HOST_TEXT_SHA_KEY, OWNER_INPUT_STAMP_KEY, OWNER_WORDS_KIND, REPLY_CITATION_KIND,
                                         REPLY_SOURCE_SHA_KEY, RETURN_FACTS_KIND, host_row_intact)
    from ouroboros.context_source_view import _obsolete_host_rows, chosen_read_rows
    from ouroboros.main_context_authority import LATE_ANSWER_NOTES_NAME, PREDECESSOR_NOTES_NAME
    from ouroboros.held_note_relay import HEAD_CHANGES_KIND
    from ouroboros.mark_anchors import MARK_CHANGES_KIND
    from ouroboros.review_history_view import REVIEW_HISTORY_MESSAGE_KEY
    from ouroboros.review_resident_rows import (REVIEW_CONTEXT_INDEX_KEY, concluded_parts,
                                                obsolete_review_index_positions)
    from ouroboros.start_lease import RETURN_CHANGES_NAME
    first = next((i for i, row in enumerate(messages) if row.get('role') == 'user'), -1)
    newest = max((i for i, row in enumerate(messages) if i > first
                  and row.get(HOST_CONTEXT_KIND_KEY) == OWNER_WORDS_KIND), default=None)
    turn = set()
    if newest is not None:
        start = newest
        while start > first + 1 and messages[start - 1].get(HOST_CONTEXT_KIND_KEY) in {
                OWNER_WORDS_KIND, REPLY_CITATION_KIND, RETURN_FACTS_KIND}:  # context beside the newest owner turn
            start -= 1
        turn = set(range(start, newest + 1))
    obsolete = set(obsolete_review_index_positions(messages))
    feedback = _current_feedback_positions(messages)
    spans = _protocol_spans(messages)
    inside = {i for start, end in spans.items() for i in range(start, end + 1)}
    listed = {i: ended for i, ended in concluded_parts(messages).items() if i not in inside}
    # The newest exchange: the span of the mind's last reply or call when it acted after the newest owner turn (else
    # the owner turn is the newest thing to act on), and every row that arrived after that act. Nobody has seen what
    # arrived before a first act.
    # A note I wrote at my own fold marks where I acted as surely as a reply, though the host returns it as its own
    # row; the memory floor's account of owner commitments is no act, as it never was.
    acts = [i for i, row in enumerate(messages)
            if i > first and (row.get('role') in ('assistant', 'tool') or _is_note(row, folded=True))]
    if acts:
        since = next((start for start, end in spans.items() if start <= acts[-1] <= end), acts[-1])
        unanswered = messages[acts[-1]].get('role') == 'tool'  # no reply of the mind after its batch's results yet

        def outward_record(row):
            return row.get(HOST_CONTEXT_KIND_KEY) == 'owner_dialogue' and host_row_intact(row)
        if since == acts[-1] and outward_record(messages[since]):
            # After a batch's results the host appends its own rows before any new reply: review updates, then the
            # record of an outward message (role assistant, bound to its text at ``tools/owner_delivery``), which
            # answers none of those results; so the batch it closes belongs to the newest exchange too. Completed
            # speech in a call carries no binding: it is the mind's answer, so the walk stops there and the batch
            # before it is older work.
            cursor = since
            while cursor - 1 > first and (outward_record(messages[cursor - 1])
                                          or messages[cursor - 1].get(REVIEW_CONTEXT_INDEX_KEY)
                                          or messages[cursor - 1].get(REVIEW_HISTORY_MESSAGE_KEY)):
                cursor -= 1
            closed = next((start for start, end in spans.items() if end == cursor - 1), None)
            if closed is not None:
                since, unanswered = closed, True
        # An unanswered batch stays even when my human spoke after it: the mind has not yet seen its results.
        exchange = range(since if newest is None or since > newest or unanswered else acts[-1] + 1, len(messages))
    else:
        exchange = range(len(messages) - 1 if newest is None else newest + 1, len(messages))
    superseded = _obsolete_host_rows(messages)
    restated = _restated_host_kinds() | {HEAD_CHANGES_KIND, MARK_CHANGES_KIND, RETURN_CHANGES_NAME}
    protected = {i for i, row in enumerate(messages) if i <= first or i in turn or i in exchange or row.get('role') == 'system'
        or _is_note(row) or _restored_address(row)
        or row.get(HOST_CONTEXT_KIND_KEY) in {PREDECESSOR_NOTES_NAME, LATE_ANSWER_NOTES_NAME}
        or i in feedback or (row.get(REVIEW_CONTEXT_INDEX_KEY) and i not in obsolete and i not in listed)
        or row.get(HOST_CONTEXT_KIND_KEY) == 'context_physical_cut'
        or (row.get(HOST_CONTEXT_KIND_KEY) in restated and host_row_intact(row) and i not in superseded)}
    protected.update(i for start, end in spans.items() if native_tool_unit_active(messages, start, end)
                     for i in range(start, end + 1))
    protected.update(chosen_read_rows(messages, spans, usable_input=usable_input, density=density))
    # A fresh selection may reuse a source delivered many turns ago. Its digest, rather than adjacency, keeps that
    # exact reading (including its files) beside the protected turn; so does a later Host fact naming it for words that
    # stand protected, by their row's digest in its stamp (``owner_relay.inject_carried``'s promotion): a protected row
    # stamps them, or they stand in a helper's system slot, which no row stamps (``standing``, its caller's proof).
    # That fact binds those words to the source and to this work, so it stands while they do.
    def stamped(row):
        stamp = row.get(OWNER_INPUT_STAMP_KEY)
        return stamp[0] if isinstance(stamp, list) and stamp and isinstance(stamp[0], str) else None
    standing_words = ({stamped(messages[i]) for i in protected} | set(standing)) - {None}
    protected.update(i for i, row in enumerate(messages) if row.get(REPLY_SOURCE_SHA_KEY)
                     and row.get(HOST_CONTEXT_KIND_KEY) != OWNER_WORDS_KIND and stamped(row) in standing_words)
    needed = {row[REPLY_SOURCE_SHA_KEY] for i, row in enumerate(messages)
              if row.get(REPLY_SOURCE_SHA_KEY) and (i in protected or stamped(row) in standing_words)}
    protected.update(i for i, row in enumerate(messages) if row.get(HOST_CONTEXT_KIND_KEY) == REPLY_CITATION_KIND
                     and row.get(HOST_TEXT_SHA_KEY) in needed and host_row_intact(row))
    prior = {i for i, row in enumerate(messages) if i > first
             and row.get(HOST_CONTEXT_KIND_KEY) == 'context_physical_cut' and host_row_intact(row)}
    groups, i = [], first + 1
    while i < len(messages):
        end = spans.get(i, i)
        if messages[i].get(HOST_CONTEXT_KIND_KEY) == REPLY_CITATION_KIND:
            words = i + 1
            if words < len(messages) and messages[words].get(HOST_CONTEXT_KIND_KEY) == RETURN_FACTS_KIND:
                words += 1  # the drain may insert a host fact before its first owner words
            if words < len(messages) and messages[words].get(HOST_CONTEXT_KIND_KEY) == OWNER_WORDS_KIND:
                end = words  # retain or evict the addressed pair together
        group = tuple(range(i, end + 1))
        if not protected.intersection(group):
            groups.append((_cut_tier(messages, group, superseded, listed), group))
        i = group[-1] + 1
    return [group for _tier, group in sorted(groups)], prior, {i: ended for i, ended in listed.items() if i not in protected}


def _position_runs(positions):
    runs = []
    for position in positions:
        if runs and position == runs[-1][1] + 1:
            runs[-1][1] = position
        else:
            runs.append([position, position])
    return ', '.join(str(a) if a == b else f'{a}-{b}' for a, b in runs)


def physical_cut_record(positions, prior, source, *, listed=()):
    """The cut's one host record: which positions left, the owner's words last, which concluded records' review parts
    show as their decision list (``listed``), and the exact checkpoint reader. Every candidate pays for its words, so
    naming the order costs no more than the older record's opening; a cut that lists nothing says what it said before.
    Listed positions are named one by one (no ranges), so each costs its own characters whatever its neighbours."""
    return bound_host_row('context_physical_cut', (
        "[Host record: this window's physical cut, not a summary or an authored fold.] "
        + (f"Rows left the view, owner's words last: zero-based positions {_position_runs(positions)}. " if positions else '')
        + ("Review decisions of changes the data shows ended (merged, landed or concluded by me) show as their decision "
           f"list at positions {', '.join(map(str, listed))}: the reviewers' words are one read away at each "
           "decision's address and each whole earlier row is at its position in this checkpoint; decisions of changes "
           "still in work stay whole. " if listed else '')
        + (f"Earlier physical-cut address records at positions {_position_runs(sorted(prior))} remain exact in that checkpoint. " if prior else '')
        + "Newest owner turn, assignment, core, notes and last exchange stay. "
        f"Read the exact original rows in this checkpoint JSON array: {json.dumps(source, sort_keys=True)}."))


def current_accounts(ctx, messages):
    """``messages`` with the change dispute's task accounts as the producer reads them now appended when the records
    they name ``concluded`` differ from the standing copy's (one written before ``concluded`` existed, or before a
    merge this work has not been told of: Carbon RQ1 F4, Astra F6), so a physical cut about to rewrite the window knows
    which records' changes ended. Only that one row; any other news of the accounts waits for the next ordinary update,
    nothing else is read again or sent, and an unread producer leaves ``messages``."""
    from ouroboros.review_history_view import review_context_updates
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, _review_index_identity

    accounts = ("commit", "accounts")
    standing = [row for row in messages if _review_index_identity(row) == accounts]
    if not getattr(ctx, "task_id", "") or not standing:
        return messages
    try:
        rows = [row for row in review_context_updates(ctx, families={"commit": ""}, messages=messages)
                if _review_index_identity(row) == accounts]
    except Exception:  # noqa: BLE001 -- an unread producer leaves the window as it stands
        return messages
    named = lambda row: set(row[REVIEW_CONTEXT_INDEX_KEY].get("concluded") or ())  # noqa: E731
    return [*messages, *rows] if rows and named(rows[-1]) != named(standing[-1]) else messages


def actor_readers(ctx):
    """The readers this actor's own calls are admitted to (``arg_feedback.repair_call_available``) among those that
    bring a listed review's words back: ``read_file`` (the cut's checkpoint, a retained answer), ``query_data`` (the
    ledger record), ``memory_read`` (a Continue predecessor's answer). An actor whose readers cannot be told has none."""
    from ouroboros.tools.arg_feedback import repair_call_available

    try:
        return frozenset(tool for tool in ('read_file', 'query_data', 'memory_read') if repair_call_available(ctx, tool))
    except Exception:  # noqa: BLE001 -- an unreadable actor reads nothing a list would point to
        return frozenset()


def physical_window_cut(messages, *, drive_root, task_id, measure, usable, density=1.0, readers=None, fine=None,
                        standing=()):
    """Cut whole units in ``_cut_units`` order under physical pressure, never protected judgment; a concluded record's
    review part is not cut but shown in its place as its decision list (``review_resident_rows.decision_list_row``),
    offered only where that list is smaller than the part and this actor (``readers``: ``actor_readers``; ``None`` for
    a call with no actor to ask) can open its words again: the checkpoint or the ledger record, else every listed
    answer's own reader. ``standing``: the row digests of my human's words a helper's system slot holds, as its reader
    proves them (``context_input_selection.helper_owner_rows_in_system``); a Host fact naming a source for those words
    keeps it, as for words a protected row holds.

    Search prefixes in order, bisecting only intervals with unchanged images.
    Batched image floors can raise the price when an image leaves. An expensive
    last prefix proves nothing about an earlier interval. The lists are priced
    together, the cut record's words paid once for all of them: the units before
    them first; then the lists, each leaving the set only when the set still kept
    is no larger without it and never the last, and the fewest of those; then, where
    the window still does not fit, the fewest later units with or without the lists
    (the lists when they let fewer leave, and then the fewest of them). A cheaper
    fitting prefix is never passed over. Publish one exact cut.

    ``fine`` is the unrounded size of the same request (the estimator's characters; for a call, its measured input
    before rounding, at the density admission takes for that size), ``None`` the rounded ``measure`` itself. It decides
    which lists stay, as a rounded price can tie two sets a character apart: characters add up row by row and position
    by position (the record names each listed position on its own), so the one pass keeps exactly the lists that save
    at least one character, the smallest of all list sets whenever any list saves one.
    """
    from ouroboros.artifacts import actor_source_reference, store_actor_source_bytes
    from ouroboros.review_resident_rows import REVIEW_HISTORY_MESSAGE_KEY, _decision_ref, decision_list_row
    before = measure(messages)
    if before <= usable:
        return messages, None
    groups, prior, listable = _cut_units(messages, usable_input=usable, density=density, standing=standing)
    if not groups:
        return messages, None
    raw = json.dumps(messages, ensure_ascii=False, sort_keys=True, default=str).encode('utf-8')
    args = dict(category='context_checkpoints', source_id=hashlib.sha256(raw).hexdigest(), data=raw, extension='json')
    source = actor_source_reference(**args)

    # When a list is used, every earlier-tier unit has already left. A short letter still in the request
    # needs the findings in every decision that shares its exact answer bytes.
    letter_sources = set()
    if listable:
        first_list = next((n for n, group in enumerate(groups) if group[0] in listable), len(groups))
        before_lists = {i for group in groups[:first_list] for i in group}
        for i, row in enumerate(messages):
            meta = row.get(REVIEW_HISTORY_MESSAGE_KEY)
            if (i not in before_lists and isinstance(meta, dict) and meta.get('said_once')
                    and (ref := _decision_ref(meta.get('binding')))):
                letter_sources.add(ref['sha256'])

    def readable(row):
        if readers is None or readers & {'read_file', 'query_data'}:
            return True
        view = json.loads(row['content'].partition('\n')[2])['current']
        return all(((view['addresses'].get(entry['text']) or {}).get('read') or {}).get('tool') in readers
                   for entry in view['decision_rows'] if 'text' in entry)
    lists = {i: row for i, (_record, ended) in listable.items()
             if (row := decision_list_row(messages[i], source=source, position=i, concluded=ended,
                                          letter_sources=letter_sources)) is not None
             and len(row['content']) < len(messages[i]['content']) and readable(row)}
    groups = [group for group in groups if group[0] not in listable or group[0] in lists]
    if not groups:
        return messages, None

    def cut_rows(chosen):  # the rows a cut spending ``chosen`` publishes, what leaves and what is listed
        spent = sorted(i for group in chosen for i in group)
        listed = [i for i in spent if i in lists]
        positions = [i for i in spent if i not in lists]
        gone, shown = set(positions) | prior, set(listed)
        address = physical_cut_record(positions, prior, source, listed=listed)
        rows = []
        for i, row in enumerate(messages):
            if i == spent[0]:
                rows.append(address)
            if i in shown:
                rows.append(lists[i])
            elif i not in gone:
                rows.append(row)
        return rows, positions, listed

    def candidate(chosen):
        rows, positions, listed = cut_rows(chosen)
        return rows, positions, listed, measure(rows)
    from ouroboros.context_images import image_positions
    image_rows = {i for i, _ in image_positions(messages)}

    def first_fit(fixed, units, after=()):  # ``(count, trial)``: the shortest fitting prefix of ``units``
        starts = sorted({1, len(units) + 1, *(n for n, group in enumerate(units, 1) if image_rows.intersection(group))})
        for start, end in zip(starts, starts[1:]):
            low, high = start, end - 1
            trial = candidate([*fixed, *units[:high], *after])
            if trial[-1] > usable:
                continue
            best = high, trial
            while low < high:
                middle = (low + high) // 2
                trial = candidate([*fixed, *units[:middle], *after])
                if trial[-1] <= usable:
                    high, best = middle, (middle, trial)
                else:
                    low = middle + 1
            return best
        return None
    run = [group for group in groups if group[0] in lists]
    if not run:
        found = first_fit([], groups)
    else:  # the units before the lists, then the lists priced together, then the units after them
        head, tail = groups[:groups.index(run[0])], groups[groups.index(run[-1]) + 1:]
        found = first_fit([], head) if head else None
        if found is None:  # which lists stay is decided on ``fine`` sizes, the searches below on ``measure``
            size = fine or measure
            paying, cost = run, size(cut_rows([*head, *run])[0])
            for unit in run:
                rest = [other for other in paying if other is not unit]
                if rest and (trial := size(cut_rows([*head, *rest])[0])) <= cost:
                    paying, cost = rest, trial
            found = first_fit(head, paying)
            if found is None and tail:
                bare, shown = first_fit(head, tail), first_fit([*head, *paying], tail)
                found = (first_fit(head, paying, tail[:shown[0]]) if shown is not None
                         and (bare is None or shown[0] < bare[0]) else bare)
    if found is None:
        return messages, None
    best = found[1]
    try:
        store_actor_source_bytes(drive_root, task_id, **args)
    except OSError:
        return messages, None
    rows, positions, listed, after = best
    return rows, {'source': source, 'positions': positions, **({'listed_positions': listed} if listed else {}),
                  'previous_cuts': sorted(prior), 'before_tokens': before, 'after_tokens': after}


def _cannot_help(limit_ctx: Any, plan: Any) -> bool:
    """Name the frame's largest parts for the named refusal (``loop_transport``), then decline: raw estimates in the
    refused request's shape (the plan the renewal measured with and the round's active effort), kept as the
    ``[label, tokens]`` pairs a same-task checkpoint carries across versions."""
    from ouroboros.context_view_facts import largest_parts

    view = SimpleNamespace(messages=limit_ctx.messages, tool_schemas=getattr(limit_ctx, "tool_schemas", None) or [],
                           accumulated_usage=limit_ctx.accumulated_usage, context_fit_plan=plan,
                           active_effort=getattr(limit_ctx, "active_effort", ""))
    try:
        limit_ctx.accumulated_usage["_context_refusal_frame"] = largest_parts(view, measured=False)
    except Exception:  # the refusal text is facts only; an unreadable frame stays unnamed
        pass
    return False
