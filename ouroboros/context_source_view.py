"""Model-free source-address reconstruction during context-size recovery.

The compactor owns exact checkpoints, units and capsules. This leaf owns only
which complete sources an emergency view represents and the facts it shows.
It never writes a summary or claims that the mind understood an omitted body.
"""
from __future__ import annotations

import hashlib
import logging
import pathlib
import json
from collections import Counter, defaultdict, deque
from dataclasses import replace
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from ouroboros import context_compaction as compaction
from ouroboros.context_budget import (HOST_CONTEXT_KIND_KEY, ContextReclaimRequest, ContextReclaimReceipt, _AtomicUnit,
                                      _Selection, bound_host_row, host_row_intact)
from ouroboros.tool_result_record import read_tool_result_record

log = logging.getLogger(__name__)
# The one record of superseded host state retired at a departure; a later record supersedes it.
HOST_STATE_RETIRED_NAME = "ouroboros_host_state_retired"

EmergencyRung = Literal["host_copies", "bodies", "unseen_bodies", "chosen_bodies"]
_EMERGENCY_LABELS = {  # the record's honest heading: no summary, exact rows retained by checkpoint
    "host_copies": ("Emergency host record during context-size recovery: obsolete host rows "
                    "replaced by typed state and exact addresses; nothing summarized; exact rows retained by checkpoint"),
    "bodies": ("Emergency host record during context-size recovery: tool bodies previously exposed to a "
               "usable Main turn replaced by typed facts and exact addresses; exposure proves no understanding; "
               "nothing summarized; exact rows retained by checkpoint"),
    "unseen_bodies": ("Late source-only rescue after other same-model recovery: tool bodies replaced by typed facts "
                      "and exact addresses; usable Main exposure is UNCONFIRMED, not proof of understanding; "
                      "nothing summarized; exact rows retained by checkpoint"),
    "chosen_bodies": ("Late source-only rescue of a just-chosen body after a real refusal that memory and books could "
                      "not answer: the body replaced by typed facts and its exact address; usable Main exposure is "
                      "UNCONFIRMED; nothing summarized; exact rows retained by checkpoint")}
_FACT_ARGUMENTS_CHARS = 400


def _obsolete_host_rows(messages: Sequence[Mapping[str, Any]]) -> set[int]:
    """Only producer-labelled state replaced by a later full snapshot is obsolete.

    A facts, clock or roster row counts only while it is still exactly what its
    producer wrote (``context_budget.host_row_intact``): a row written before that
    binding, or changed since, stays whole for the mind to fold. Review copies,
    skill snapshots and mark changes follow their producers' own supersession (typed
    from birth, never merged into). Legacy/unlabelled prose stays raw, and neither an old
    warning nor a peer message is obsolete merely because the mind has already
    seen it. Provenance is typed; no text is matched.
    """
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME
    from ouroboros.mark_anchors import superseded_change_rows
    from ouroboros.peer_roster import ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME
    from ouroboros.review_resident_rows import obsolete_review_index_positions
    from ouroboros.send_clock import CLOCK_ROW_NAME
    from ouroboros.skill_context_snapshot import obsolete_snapshot_positions

    obsolete = set()
    for full_name, names in ((CONTEXT_FACTS_NAME, {CONTEXT_FACTS_NAME}), (CLOCK_ROW_NAME, {CLOCK_ROW_NAME}),
                             (ROSTER_SNAPSHOT_NAME, {ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME}),
                             (HOST_STATE_RETIRED_NAME, {HOST_STATE_RETIRED_NAME})):
        latest = max((i for i, row in enumerate(messages)
                      if row.get("role") == "user" and row.get(HOST_CONTEXT_KIND_KEY) == full_name
                      and host_row_intact(row)), default=-1)
        obsolete.update(i for i, row in enumerate(messages[:max(0, latest)])
                        if row.get("role") == "user" and row.get(HOST_CONTEXT_KIND_KEY) in names
                        and host_row_intact(row))
    return (obsolete | set(obsolete_review_index_positions(messages)) | obsolete_snapshot_positions(messages)
            | superseded_change_rows(messages))



def superseded_host_fact(messages: Sequence[Mapping[str, Any]]) -> str:
    """The count, for the facts row being written now, of superseded host rows in view: the latest facts
    row is one of them once this one follows it. They leave at a rebuild that starts before them (a departure, or a
    fold whose note precedes them); rows that stand through a fold (``compact_context.standing_rows``) are not
    counted."""
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME
    from ouroboros.tools.compact_context import standing_rows
    from ouroboros.utils import estimate_tokens

    latest = max((i for i, row in enumerate(messages) if row.get("role") == "user"
                  and row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME and host_row_intact(row)), default=None)
    positions = _obsolete_host_rows(messages) | ({latest} if latest is not None else set())
    positions -= set(standing_rows(messages)) if positions else set()
    tokens = sum(estimate_tokens(str(messages[i].get("content") or "")) for i in positions)
    return (f"superseded host rows {len(positions)} ~{tokens:,} (leave at a rebuild that starts before them)"
            if positions else "")


def retire_superseded_at_departure(slot: Any, messages: list, tools: Any, *, drive_root: Any,
                                   task_id: str) -> Tuple[list, Optional[Dict[str, Any]]]:
    """Superseded host state leaves where this request already departs from the last send.

    From the departure on (``transcript_prefix.departure``: a tool load re-reads from the start, a
    rewrite at least from its first change; on Codex from the nearest earlier end of the leading system
    group or of a whole earlier answered request) every row is read again anyway, so retiring
    the superseded host rows there costs no extra re-read and retires no reasoning the departure
    itself does not. Rows between that end and the departure stay even where a route
    reads them again (a disclosed residual, C2 S6). Their exact rows are retained first; one host record names what left and
    where it is. Nothing before the departure moves, and a round that only appends keeps its
    cached prefix: this never starts a rewrite, it only rides one. Without a recorded send nothing
    proves the provider's cached prefix is gone, so nothing leaves. Whole-checkout review rows from
    before parts hand over here too: their parts are written right after them
    (``review_history_view.materialize_change_parts``), so they leave in this same request.
    """
    from ouroboros.review_history_view import materialize_change_parts
    from ouroboros.review_resident_rows import standing_checkout_rows
    from ouroboros.transcript_prefix import departure

    superseded = _obsolete_host_rows(messages)  # the cheap scan first: most rounds have nothing to retire
    old = standing_checkout_rows(messages)  # whole-checkout review rows waiting for a rewrite to hand over
    found = departure(slot, messages, tools) if superseded or old else None
    if found is None or found[1] == "no_baseline":
        return messages, None
    start, cause = found
    original = messages  # what stands when nothing leaves: never parts beside rows that stay
    if old and old[-1] >= start:  # their parts are written after them here, so they leave with this departure
        messages = materialize_change_parts(slot, messages, start=start)
        superseded = _obsolete_host_rows(messages)
    first_user = next((i for i, row in enumerate(messages) if row.get("role") == "user"), -1)
    positions = sorted(i for i in superseded if i >= start and i != first_user
                       and messages[i].get(HOST_CONTEXT_KIND_KEY) != HOST_STATE_RETIRED_NAME)
    if not positions:
        return original, None
    # One record names what left: earlier records from the departure on join its exact rows.
    positions = sorted({*positions, *(i for i, row in enumerate(messages) if i >= start and host_row_intact(row)
                                      and row.get(HOST_CONTEXT_KIND_KEY) == HOST_STATE_RETIRED_NAME)})
    rebuilt, facts = retire_host_rows(messages, positions, start=start, cause=cause, drive_root=drive_root,
                                      task_id=task_id)
    return (original, None) if facts is None else (rebuilt, facts)


def retire_host_rows(messages: list, positions: Sequence[int], *, start: int, cause: str, drive_root: Any,
                     task_id: str, where: str = "where this request already departs from the last one"
                     ) -> Tuple[list, Optional[Dict[str, Any]]]:
    """Superseded host rows leave as one host record that names what left, where and why, their exact rows retained
    first; ``(messages, None)`` when they cannot be retained (nothing leaves unretained)."""
    from ouroboros.utils import estimate_tokens

    rows = [messages[i] for i in positions]
    data = json.dumps({"departure": start, "cause": cause, "positions": list(positions), "rows": rows},
                      ensure_ascii=False, sort_keys=True).encode("utf-8")
    try:
        from ouroboros.artifacts import store_actor_source_bytes

        ref = store_actor_source_bytes(pathlib.Path(drive_root), str(task_id or "context"), category="context_checkpoints",
                                       source_id="host-state-" + hashlib.sha256(data).hexdigest()[:16], data=data,
                                       extension="json")
    except Exception:
        log.warning("Superseded host state kept: its exact rows could not be retained", exc_info=True)
        return messages, None
    kinds = Counter(str(row.get(HOST_CONTEXT_KIND_KEY) or "") for row in rows)
    tokens = sum(estimate_tokens(str(row.get("content") or "")) for row in rows)
    address = {key: ref[key] for key in ("kind", "root", "path", "size", "sha256") if key in ref}
    record = bound_host_row(HOST_STATE_RETIRED_NAME, (
        f"[Host record: {len(rows)} superseded host rows (" + ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items()))
        + f"), ≈{tokens} tokens, left at message {start}, {where} ({cause}); nothing summarized; the latest of each "
        f"stays; exact rows: {json.dumps(address, sort_keys=True)}]"))
    gone = set(positions)
    rebuilt = [record if i == positions[0] else row for i, row in enumerate(messages) if i == positions[0] or i not in gone]
    return rebuilt, {"departure": start, "cause": cause, "rows": len(rows), "tokens": tokens,
                     "kinds": dict(kinds), "checkpoint_ref": address}


def fold_note_position(messages: list, receipt: dict) -> Optional[int]:
    """Where an applied authored fold's note stands in ``messages`` (None without one): no host writer changes a
    row before it (``retire_host_rows_after_fold``, ``review_history_view.refresh_compacted_review_context``)."""
    if receipt.get("status") != "applied" or not receipt.get("selection_fingerprint"):
        return None
    note = "view:" + receipt["selection_fingerprint"]
    return next((i for i, row in enumerate(messages) if (compaction._capsule_metadata(row)[1] or {}).get("unit_id") == note), None)


def retire_host_rows_after_fold(messages: list, receipt: dict, *, observed_messages=(), keep_unit_ids=()) -> list:
    """Retire unselected superseded host rows inside an applied, checkpointed authored fold, none located before the
    note it wrote (``fold_note_position``): a fold changes nothing before its first replaced unit."""
    if receipt.get("status") != "applied" or not receipt.get("selection_fingerprint") or not receipt.get("checkpoint_ref"):
        return messages
    first = fold_note_position(messages, receipt) or 0
    def identity(row):
        return compaction.context_reclaim_transcript_sha256(compaction._view_source_messages([row]))
    units = compaction.context_units(observed_messages, scope="dialogue")
    kept = {unit.unit_id for unit in units} if keep_unit_ids is None else set(keep_unit_ids)
    kept |= compaction.owner_protected_unit_ids(observed_messages, units)
    protected_positions = {i for unit in units if unit.unit_id in kept for i in range(unit.start, unit.end + 1)}
    folded_positions = {i for unit in units if unit.unit_id in receipt.get("selected_unit_ids", ())
                        for i in range(unit.start, unit.end + 1)}
    observed_positions = defaultdict(deque)
    for i, row in enumerate(observed_messages):
        if i not in folded_positions:
            observed_positions[identity(row)].append(i)
    obsolete, retired_positions = set(), set()
    superseded = _obsolete_host_rows(messages)
    for i, row in enumerate(messages):
        positions = observed_positions[identity(row)]
        if not positions:
            continue  # arrivals have no occurrence in the observed checkpoint
        original = positions.popleft()
        if i in superseded and original not in protected_positions and i >= first:
            obsolete.add(i)
            retired_positions.add(original)
    if not obsolete:
        return messages
    retired_units = {unit.unit_id for unit in units
                     if any(i in retired_positions for i in range(unit.start, unit.end + 1))}
    receipt["retained_unit_ids"] = tuple(unit_id for unit_id in receipt.get("retained_unit_ids", ())
                                         if unit_id not in retired_units)
    receipt["retired_host_row_ids"] = [str(messages[i].get("msg_id") or
        compaction._sha256(compaction._canonical_json(messages[i]))) for i in sorted(obsolete)]
    receipt["retired_host_rows_source"] = receipt["checkpoint_ref"]
    return [row for i, row in enumerate(messages) if i not in obsolete]


def _exposed_units(messages: list, units: Sequence[_AtomicUnit], observation: Mapping[str, Any]) -> set[str]:
    """Match an observed original unit, never its current position or a reused call ID.

    Cache presentation may change and host rows may leave. Complete normalized source
    bytes include the producer invocation identity; multiplicity prevents a copied row
    from borrowing another occurrence's exposure. Missing invocation custody stays unknown.
    """
    def key(rows):
        normalized = compaction._view_source_messages(rows)
        results = [row for row in normalized if row.get("role") == "tool"]
        if not results or any(read_tool_result_record(row)["state"] != "recorded" for row in results):
            return None
        return compaction.context_reclaim_transcript_sha256(normalized)

    original = observation.get("messages") or []
    declared = {(ref.get("unit_id"), ref.get("raw_sha256")) for ref in observation.get("exposed_units") or ()}
    remaining = Counter()
    for unit in compaction.context_units(original, scope="tool"):
        if (unit.unit_id, unit.raw_sha256) in declared and compaction.unit_kind(original, unit) == "tool":
            if identity := key(original[unit.start:unit.end + 1]):
                remaining[identity] += 1
    exposed = set()
    for unit in units:
        if identity := key(messages[unit.start:unit.end + 1]):
            if remaining[identity] > 0:
                remaining[identity] -= 1
                exposed.add(unit.unit_id)
    return exposed


def _unit_facts(messages: Sequence[Mapping[str, Any]], unit: _AtomicUnit, *, error_text: bool = True) -> str:
    """Typed facts and exact source reader from the producer's bound record, never a retelling.

    A recorded outcome other than ``ok`` keeps its result text verbatim (``error_text``) when that text is no longer
    than the record naming it: the error a work must act on is not reduced to a size, while a long log leaves its
    exact reader (and a record that would not save room leaves the body in place, ``emergency_address_view``)."""
    rows = compaction._view_source_messages(messages[unit.start:unit.end + 1])
    lines, texts = [f"Unit {unit.unit_id}: tool, {unit.context_size_tokens} tokens estimated"], []
    results = {str(row.get("tool_call_id") or ""): row for row in rows if str(row.get("role") or "") == "tool"}
    for call in rows[0].get("tool_calls") or []:
        if not (isinstance(call, Mapping) and isinstance(call.get("function"), Mapping)):
            continue  # no call the unit scanner would accept (a departing physical exchange may hold one)
        function = call["function"]
        call_id, arguments = str(call.get("id") or ""), str(function.get("arguments") or "")
        shown = (arguments if len(arguments) <= _FACT_ARGUMENTS_CHARS
                 else f"<arguments {len(arguments)} chars, sha256 {compaction._sha256(arguments)[:16]}>")
        result_row = results.get(call_id, {})
        record = read_tool_result_record(result_row)
        result = result_row.get("content")
        result_text = compaction._plain_text(result)
        result_chars = len(result_text) if result_text is not None else len(compaction._canonical_json(result))
        detail = f"; outcome {compaction._canonical_json(record['facts'])}"
        if record["state"] == "unknown":
            detail += f"; outcome binding unknown ({record['reason']})"
        elif record["state"] == "not_started":
            detail += "; not started (no tool invocation)"
        else:
            detail += f"; invocation {record['invocation']['invocation_id']}"
        if record.get("source_ref"):
            detail += f"; source {compaction._canonical_json(record['source_ref'])}"
        lines.append(f"- {function.get('name') or '?'} {shown} -> result {result_chars} chars{detail}")
        status = str(record["facts"].get("status") or "unknown")
        if record["state"] == "recorded" and status not in ("ok", "unknown") and result_text:
            texts.append((len(lines), f"  {status} result, verbatim:\n{result_text}"))
    bare = "\n".join(lines)  # an error text no longer than the record naming it stays; a longer log, its reader
    for offset, (index, text) in enumerate([item for item in texts if len(item[1]) <= len(bare)] if error_text else ()):
        lines.insert(index + offset, text)
    return "\n".join(lines)


def _holds_chosen_read(messages, start, end, *, usable_input=None, density=1.0) -> bool:
    """Whether the exchange from its call row ``start`` to ``end`` holds an explicitly chosen body that fits known
    usable input alone (any size when it is unknown). Only its tool rows are results, read in place: a row the batch
    attached between the call and them (an image a viewing call appended) changes nothing."""
    from ouroboros.tool_capabilities import requested_call_view

    rows = messages[start:end + 1]
    results = {str(row.get("tool_call_id") or ""): row for row in rows if row.get("role") == "tool"}
    for call in rows[0].get("tool_calls") or ():
        if not (isinstance(call, Mapping) and isinstance(call.get("function"), Mapping)):
            continue  # no call the unit scanner would accept (``context_compaction._atomic_units``): no chosen read
        try:
            arguments = json.loads(call.get("function", {}).get("arguments") or "{}")
        except (ValueError, TypeError, RecursionError):  # nesting past the decoder's depth chose no read
            continue
        row = results.get(str(call.get("id") or ""))
        if (row is None or requested_call_view(str(call.get("function", {}).get("name") or ""), arguments) is None
                or read_tool_result_record(row)["state"] == "not_started"):  # only a chosen read's result is hashed
            continue
        cost = compaction._context_tokens_for_messages([row], density) - compaction._context_tokens_for_messages(
            [{**row, "content": ""}], density)
        if usable_input is None or cost <= usable_input:
            return True
    return False


def chosen_read_units(messages, units, *, usable_input=None, density=1.0):
    """Explicitly chosen bodies that fit known usable input alone (every chosen body when it is unknown)."""
    return {unit.unit_id for unit in units
            if _holds_chosen_read(messages, unit.start, unit.end, usable_input=usable_input, density=density)}


def chosen_read_rows(messages, spans, *, usable_input=None, density=1.0) -> set[int]:
    """Every row of each physical exchange in ``spans`` (``{call row: last result row}``, whether or not the mind may
    fold it) that holds an explicitly chosen body, by ``chosen_read_units``' rules, at its original positions."""
    return {i for start, end in spans.items()
            if _holds_chosen_read(messages, start, end, usable_input=usable_input, density=density)
            for i in range(start, end + 1)}


def emergency_address_view(
    messages: list,
    request: ContextReclaimRequest,
    *,
    rung: EmergencyRung,
    cause: str = "context_size",
    observation: Optional[Mapping[str, Any]] = None,
    measure_candidate: Optional[Callable[[list], int]] = None,
    trace_refs_by_tool_call_id: Optional[Mapping[str, Any]] = None,
    drive_root: pathlib.Path,
    task_id: str,
    usable_input: Optional[int] = None,
    replacing_host_kinds: Sequence[str] = (),
    release_shown_chosen: bool = False,
    hand_over: Optional[Callable[[list], list]] = None,
) -> Tuple[list, ContextReclaimReceipt]:
    """Model-free pass after the provider's typed refusal of this very request.

    Obsolete host rows share one exact original-checkpoint pointer; review indexes
    have no invented selectable unit IDs. ``bodies`` takes confirmed exposed complete
    tool units oldest first, stopping at the measured goal; a chosen read a usable turn showed is an ordinary
    shown body only when a provider's refusal started the round (``release_shown_chosen``: an estimate never
    cuts a chosen read, BIBLE P1). ``unseen_bodies`` is the
    separately disclosed late rescue of units whose exposure is unconfirmed;
    ``chosen_bodies`` alone reaches such a just-chosen body that fits by itself. Exact
    body units remain restorable; no view claims understanding. ``measure_candidate``
    measures the complete final request, including the seal and fresh host facts.
    ``replacing_host_kinds`` names snapshots the caller's final envelope supplies
    afresh; their last old occurrence is superseded too, while intact. ``hand_over`` (the
    ``host_copies`` rung of every driver, text and voice) writes the parts that supersede
    whole-checkout review rows (``review_history_view.materialize_change_parts``) before the
    obsolete rows are named; the exact input, never that union, is checkpointed and priced.
    """
    label = _EMERGENCY_LABELS[rung]
    if cause == "output_exhaustion":
        label = label.replace("context-size recovery", "empty-output recovery")
    trace_refs = trace_refs_by_tool_call_id or {}
    density = request.measurement_density
    before_sha = compaction.context_reclaim_transcript_sha256(messages)
    if str(request.transcript_sha256 or "") != before_sha:
        return messages, compaction._receipt("binding_mismatch", before_sha=before_sha)
    actual = messages  # what the request holds: checkpointed, priced and returned when nothing applies
    if rung == "host_copies" and hand_over is not None:
        messages = hand_over(list(messages))
    units = compaction.context_units(messages, scope="dialogue", trace_refs_by_tool_call_id=trace_refs,
                          measurement_density=density)
    protected = compaction.owner_protected_unit_ids(messages, units)
    fitting = chosen_read_units(messages, units, usable_input=usable_input, density=density)
    tool_units = [u for u in units if compaction.unit_kind(messages, u) == "tool" and u.generation == 0]
    exposed = _exposed_units(messages, tool_units, observation or {})
    protected |= set() if rung == "chosen_bodies" else (fitting - exposed if release_shown_chosen else fitting)
    obsolete = _obsolete_host_rows(messages) if rung == "host_copies" else set()
    if rung == "host_copies" and replacing_host_kinds:
        from ouroboros.context_budget import host_row_intact
        obsolete.update(i for i, row in enumerate(messages)
                        if row.get(HOST_CONTEXT_KIND_KEY) in replacing_host_kinds and host_row_intact(row))
    first_user = next((i for i, row in enumerate(messages) if row.get("role") == "user"), -1)
    obsolete = {i for i in obsolete if i != first_user and not messages[i].get("function_call")
                and compaction._plain_text(messages[i].get("content")) is not None}
    raw = [u for u in tool_units if u.unit_id not in protected]
    oversized = chosen_read_units(messages, raw) - fitting  # chosen bodies that alone exceed usable input
    if rung == "bodies":
        eligible = [u for u in raw if u.unit_id in exposed]
    elif rung != "host_copies":
        eligible = [u for u in raw if u.unit_id not in exposed and (u.unit_id in fitting) == (rung == "chosen_bodies")]
    else:
        eligible = []
    if not eligible and not obsolete:
        return actual, compaction._receipt("no_eligible", before_sha=before_sha)
    fingerprint = compaction._sha256(compaction._canonical_bytes({"rung": rung, "transcript": before_sha,
                                           "units": [u.unit_id for u in eligible], "host_positions": sorted(obsolete)}))
    # One exact source write for the entire pass. This empty selection checkpoints the
    # original before materialization; only the receipt below names units actually removed.
    selection = _Selection((), fingerprint, 0)
    checkpoint_ref = compaction._persist_reclaim_checkpoint(actual, request, selection, drive_root=drive_root, task_id=task_id)
    if checkpoint_ref is None:
        return actual, compaction._receipt("checkpoint_failed", before_sha=before_sha, selection=selection)
    measure = measure_candidate or (lambda rows: compaction._context_tokens_for_messages(rows, density))
    before_tokens = measure(actual)
    if obsolete:
        source = [messages[i] for i in sorted(obsolete)]
        unit = compaction._unit_from_slice(source, 0, len(source) - 1, trace_refs_by_tool_call_id={},
                                           measurement_density=density)
        # This is the host record's identity, not a selectable unit of the original.
        unit = replace(unit, unit_id=f"host-copies:{fingerprint}")
        record, ref = compaction._capsule_message(unit,
            f"{len(obsolete)} obsolete host rows replaced together; latest full snapshots retained.",
            [compaction._part(unit.unit_id, unit.source_text)], checkpoint_ref, request,
            retention="source_view", label=label, address={"checkpoint_ref": dict(checkpoint_ref)})
        first = min(obsolete)
        rebuilt = [record if i == first else row for i, row in enumerate(messages) if i == first or i not in obsolete]
        reclaimed = before_tokens - measure(rebuilt)
        return (rebuilt, compaction._receipt("applied", before_sha=before_sha,
            after_sha=compaction.context_reclaim_transcript_sha256(rebuilt), selection=selection,
            reclaimed_tokens=reclaimed, goal_reached=reclaimed >= request.reclaim_goal_tokens,
            checkpoint_ref=checkpoint_ref, capsule_refs=[ref], source_refs=(checkpoint_ref,))
        ) if reclaimed > 0 else (actual, compaction._receipt("no_measurable_shrink", before_sha=before_sha,
                                                           selection=selection, checkpoint_ref=checkpoint_ref))
    # Rebuild each cumulative prefix with the real checkpoint address. A complete unit
    # may overshoot the goal; later units remain raw once the final request has reclaimed it.
    groups: List[List[_AtomicUnit]] = []
    replacements: Dict[int, tuple] = {}
    selected: List[_AtomicUnit] = []
    source_refs: List[Dict[str, Any]] = []
    rebuilt, capsule_refs, reclaimed = messages, [], 0
    for unit in eligible:
        if groups and groups[-1] and groups[-1][-1].end + 1 == unit.start:
            groups[-1].append(unit)
        else:
            groups.append([unit])
        group = groups[-1]
        start, end = group[0].start, group[-1].end
        combined = compaction._unit_from_slice(messages, start, end, trace_refs_by_tool_call_id=trace_refs,
                                    measurement_density=density)
        if combined is None:
            continue
        members = [{"unit_id": u.unit_id, "raw_sha256": u.raw_sha256} for u in group]
        member_refs = [{"checkpoint_ref": checkpoint_ref, **member} for member in members]
        combined = replace(
            combined,
            lineage_hashes=compaction._unique_strings([*combined.lineage_hashes, *(h for u in group for h in u.lineage_hashes)]),
            source_refs=compaction._unique_refs([*combined.source_refs, *(r for u in group for r in u.source_refs), *member_refs]))
        record, ref = compaction._capsule_message(
            combined, "\n".join(_unit_facts(messages, u) for u in group),
            [compaction._part(combined.unit_id, combined.source_text)], checkpoint_ref, request, retention="source_view",
            label=label + ("; chosen_body_exceeds_usable_input" if any(u.unit_id in oversized for u in group) else ""),
            address={"checkpoint_ref": dict(checkpoint_ref), "units": members})
        proposal = {**replacements, start: (end, [record], [ref])}
        candidate, refs = compaction._materialize_replacements(messages, proposal)
        delta = before_tokens - measure(candidate)
        if delta <= reclaimed:
            group.pop()  # a non-economic unit stays raw and breaks adjacency
            continue
        replacements, rebuilt, capsule_refs, reclaimed = proposal, candidate, refs, delta
        selected.append(unit)
        source_refs.append(member_refs[-1])
        if reclaimed >= request.reclaim_goal_tokens:
            break
    selection = replace(selection, units=tuple(selected),
                        predicted_reclaim_tokens=sum(u.predicted_reclaim_tokens for u in selected))
    if reclaimed <= 0:
        return messages, compaction._receipt("no_measurable_shrink", before_sha=before_sha, selection=selection,
                                  checkpoint_ref=checkpoint_ref)
    return rebuilt, compaction._receipt(
        "applied", before_sha=before_sha, after_sha=compaction.context_reclaim_transcript_sha256(rebuilt),
        selection=selection, reclaimed_tokens=reclaimed, goal_reached=reclaimed >= int(request.reclaim_goal_tokens),
        checkpoint_ref=checkpoint_ref, capsule_refs=capsule_refs,
        source_refs=compaction._unique_refs([*source_refs, checkpoint_ref]),
    )


def fresh_room_rows(messages, *, drive_root, task_id, persist=False):
    """Price a fixed-width reader; retain exact bytes only for the published selection."""
    from ouroboros.artifacts import actor_source_reference, store_actor_source_bytes
    data = json.dumps(messages, ensure_ascii=False, sort_keys=True, default=str).encode('utf-8') if persist else b''
    args = dict(category='context_checkpoints', source_id='room-' + hashlib.sha256(data).hexdigest()[:16],
                data=data, extension='json')
    try:
        ref = (store_actor_source_bytes(pathlib.Path(drive_root), str(task_id or 'context'), **args) if persist
               else actor_source_reference(**args))
    except OSError:
        log.warning('Room facts kept: exact prior view could not be retained', exc_info=True)
        return messages, ''
    rows = [row for row in messages if not (host_row_intact(row)
            and row.get(HOST_CONTEXT_KIND_KEY) == 'ouroboros_context_facts')]
    return rows, f" Exact view before this refresh: read_file(root='artifact_store', path={json.dumps(ref['path'])})."
