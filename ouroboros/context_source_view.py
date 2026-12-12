"""Model-free source views and proof recovery at context boundaries.

The compactor owns exact checkpoints, units and capsules. This leaf projects
their retained addresses and restores exposure evidence for its saved choices.
It never retells a source or claims the mind understood it.
"""
from __future__ import annotations

import hashlib
import logging
import math
import pathlib
import json
from collections import Counter, defaultdict, deque
from dataclasses import replace
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

from ouroboros import context_compaction as compaction
from ouroboros.context_budget import (HOST_CONTEXT_KIND_KEY, NATIVE_TOOL_FOLD_HOLD_KEY, ContextReclaimRequest,
                                      ContextReclaimReceipt, _AtomicUnit, _Selection, bound_host_row, host_row_intact)
from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, logical_tool_result_text, read_tool_result_record

log = logging.getLogger(__name__)
# The one record of superseded host state retired at a departure; a later record supersedes it.
HOST_STATE_RETIRED_NAME = "ouroboros_host_state_retired"
HOST_COPIES_SOURCE_KIND = "context_reclaim_host_copies"

EmergencyRung = Literal["host_copies", "bodies", "unseen_bodies", "chosen_bodies"]
_EMERGENCY_LABELS = {  # the record's honest heading: no summary, exact rows retained by checkpoint
    "host_copies": ("Emergency host record during context-size recovery: obsolete host rows "
                    "replaced by typed state and exact addresses; nothing summarized; source holds only removed rows and positions"),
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
    skill snapshots, mark changes and held note head changes follow their producers' own supersession (typed
    from birth, never merged into). Legacy/unlabelled prose stays raw, and neither an old
    warning nor a peer message is obsolete merely because the mind has already
    seen it. Provenance is typed; no text is matched.
    """
    from ouroboros.held_note_relay import superseded_head_rows
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME
    from ouroboros.mark_anchors import superseded_change_rows
    from ouroboros.peer_roster import ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME
    from ouroboros.review_resident_rows import obsolete_review_index_positions
    from ouroboros.send_clock import CLOCK_ROW_NAME
    from ouroboros.skill_context_snapshot import obsolete_snapshot_positions
    from ouroboros.start_lease import RETURN_CHANGES_NAME

    obsolete: set[int] = set()
    for full_name, names in ((CONTEXT_FACTS_NAME, {CONTEXT_FACTS_NAME}), (CLOCK_ROW_NAME, {CLOCK_ROW_NAME}),
                             (ROSTER_SNAPSHOT_NAME, {ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME}),
                             (RETURN_CHANGES_NAME, {RETURN_CHANGES_NAME}),
                             (HOST_STATE_RETIRED_NAME, {HOST_STATE_RETIRED_NAME})):
        latest = max((i for i, row in enumerate(messages)
                      if row.get("role") == "user" and row.get(HOST_CONTEXT_KIND_KEY) == full_name
                      and host_row_intact(row)), default=-1)
        obsolete.update(i for i, row in enumerate(messages[:max(0, latest)])
                        if row.get("role") == "user" and row.get(HOST_CONTEXT_KIND_KEY) in names
                        and host_row_intact(row))
    return (obsolete | set(obsolete_review_index_positions(messages)) | obsolete_snapshot_positions(messages)
            | superseded_change_rows(messages) | superseded_head_rows(messages))



def superseded_host_fact(messages: Sequence[Mapping[str, Any]], *,
                         carried: Optional[Dict[str, str]] = None,
                         delta_state: Optional[Dict[str, Any]] = None) -> str:
    """The count, for the facts row being written now, of superseded host rows in view: the latest facts
    row is one of them once this one follows it. They leave at a rebuild that starts before them (a departure, or a
    fold whose note precedes them); rows that stand through a fold (``compact_context.standing_rows``) are not
    counted."""
    from ouroboros.context_budget import with_gloss
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME
    from ouroboros.tools.compact_context import standing_rows
    from ouroboros.utils import estimate_tokens

    latest = max((i for i, row in enumerate(messages) if row.get("role") == "user"
                  and row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME and host_row_intact(row)), default=None)
    positions = _obsolete_host_rows(messages) | ({latest} if latest is not None else set())
    positions -= set(standing_rows(messages)) if positions else set()
    tokens = sum(estimate_tokens(str(messages[i].get("content") or "")) for i in positions)
    return (with_gloss(carried, delta_state, "superseded", f"superseded host rows {len(positions)} ~{tokens:,}",
                       " (leave at a rebuild that starts before them)") if positions else "")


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


def _saved_compact_arguments(pending, rows, messages):
    """Recognize only a unique queued invocation after the same observed source."""
    from ouroboros.context_renewal import _image_attachment
    from ouroboros.tools.compact_context import _REQUESTED

    # Match the prefix exactly as the pending fold will: a reseal can move its cache marker.
    if compaction._view_source_messages(messages[:len(rows)]) != compaction._view_source_messages(rows):
        return None
    tail = messages[len(rows):]
    matches = []
    for index, row in enumerate(tail):
        if row.get("role") != "assistant":
            continue
        for call in row.get("tool_calls") or ():
            fn, ident = call.get("function") or {}, call.get("id")
            if fn.get("name") != "compact_context" or not ident:
                continue
            try:
                args = json.loads(fn["arguments"])
            except (KeyError, TypeError, ValueError, RecursionError):
                continue
            if (not isinstance(args, dict) or args.get("inspect")
                    or args.get("working_note") != pending.get("working_note")
                    or args.get("expected_view_revision") not in (None, "", pending.get("expected_view_revision"))):
                continue
            if args.get("keep_unit_ids") and list(pending.get("keep_unit_ids") or ()) != args["keep_unit_ids"]:
                continue
            # Match within this tool batch, its attached image included; a later reuse of the id answers another call.
            replies = []
            for pos in range(index + 1, len(tail)):
                result = tail[pos]
                if result.get("role") != "tool" and not _image_attachment(result):
                    break
                if result.get("tool_call_id") == ident:
                    replies.append(result)
            # A Max ask or its refusal follows the same first sentence (``_REQUESTED`` with its suffixes).
            if len(replies) == 1 and str(logical_tool_result_text(replies[0].get("content")) or "").startswith(_REQUESTED):
                outcome = read_tool_result_record(replies[0])
                # A legacy receipt may have no typed facts; a recorded failure still is not an acknowledgement.
                if outcome["state"] != "not_started" and outcome["facts"]["is_error"] is not True:
                    matches.append(args)
    return matches[0] if len(matches) == 1 else None


def _legacy_fold_requirements(pending, keep, messages):
    """An old keep list may hide a tail fold: a prefix plus standing rows also describes an ordinary keep choice.
    Without the call, only a fully shown tail may apply. A saved count above the turns left to fold is refused even
    if the producer saved ``required_exposed_unit_ids``. Count from its keep list, since standing rows rules changed.
    """
    from ouroboros.tools.compact_context import _standing_unit_ids, fold_count_refusal, standing_rows

    rows = (pending.get("observed") or {}).get("messages")
    if not isinstance(rows, list) or not str(pending.get("working_note") or "").strip():
        return ()
    named, kept = set(pending.get("replace_note_ids") or ()), set(keep)
    units = compaction.context_units(rows, scope="dialogue")
    tools = [unit for unit in units if unit.unit_id not in kept and compaction.unit_kind(rows, unit) == "tool"]
    if not tools:
        return ()
    args = _saved_compact_arguments(pending, rows, messages)
    if args is not None and type(asked := args.get("fold_last_n")) is int and asked > len(tools):
        return fold_count_refusal(rows, tools, asked, (pending.get("observed") or {}).get("exposed_units"))
    named_at = {unit.start for unit in units if unit.unit_id in named}
    standing = {index: owner for index, owner in standing_rows(rows).items() if owner not in named_at}
    stand = _standing_unit_ids(units, standing, named)
    prefix = [unit.unit_id for unit in units if unit.start < tools[0].start and unit.unit_id not in named]
    expected = (*prefix, *(unit_id for unit_id in stand if unit_id not in prefix))
    if tuple(keep) != expected:
        return ()
    if args is not None and args.get("fold_last_n") is None:
        explicit = args.get("keep_unit_ids")
        if explicit is None or (explicit or stand) == list(keep):
            return ()  # an acknowledged ordinary choice keeps its existing best-effort semantics
    return tuple(unit.unit_id for unit in tools)


# The same short identities on the physical and canonical sides; an entire exchange participates once.
# Older manifests can derive these from their own retained ordinary projection, never from a bag of atoms.
_ORDERED_TOOL_KEY = "exposure_ordered_exchanges_v1"


def exchange_digest(rows, *, canonical=False, named=False):
    """Identity of one bounded assistant span: its shown parts in order, beside the bindings of its calls and results.
    The serial function lane binds a result by its call's name, every other lane by the call's ID."""
    first, *results = rows
    calls = [(call.get("function") or {}).get("name") if named else call.get("id") for call in first.get("tool_calls") or ()]
    answers = [row.get("name" if named else "tool_call_id") for row in results]
    if (len(calls) != len(answers) or not all(isinstance(key, str) and key for key in calls + answers)
            or len(set(calls)) != len(calls) or set(calls) != set(answers)):
        return None
    sequence = []
    atoms = compaction._source_atoms(rows, canonical=canonical, fields=Counter(), ordered=sequence)
    if sequence and compaction.UNENCODABLE_SOURCE_ATOM not in atoms:
        return compaction._sha256(compaction._canonical_bytes(("exchange", named, calls, answers, sequence)))
    return None


def native_exchange_digest(key, receipt):
    """An exact native replay is that same visible span with an independently bound receipt."""
    return compaction._sha256(compaction._canonical_bytes((key, receipt)))


def _chat_exchange_digests(rows):
    i = 0
    while i < len(rows):
        first = rows[i]
        i += 1
        if not isinstance(first, dict) or first.get("role") != "assistant":
            continue
        j = i
        while j < len(rows) and isinstance(rows[j], dict) and rows[j].get("role") in {"tool", "function"}:
            j += 1
        results, i = rows[i:j], j
        if i < len(rows) and rows[i] is None:
            continue  # a masked next row may have been part of this exchange
        named = bool(first.get("function_call")) and not first.get("tool_calls")
        if named:
            first = {**first, "tool_calls": [{"function": first["function_call"]}], "function_call": None}
        if all(r.get("role") == ("function" if named else "tool") for r in results):
            yield exchange_digest([first, *results], named=named)


def exchange_form(payload):
    """The one form a wire gives its exchanges: Responses items, the serial function lane's names, or Chat call IDs."""
    rows = payload.get("messages")
    if not isinstance(rows, list):
        return "responses"
    return "named" if any(isinstance(row, dict) and row.get("role") == "function" for row in rows) else "chat"


def ordered_wire_exchanges(payload, *, responses_spans=None):
    """Hashes only; run at the existing physical seam, not by reloading each healthy payload."""
    try:
        if isinstance(payload.get("messages"), list):
            digests = _chat_exchange_digests(payload["messages"])
        else:
            from ouroboros.openai_responses_custody import response_exchange_digests

            digests = response_exchange_digests(payload.get("input") or (), responses_spans)
        return dict(Counter(key for key in digests if key is not None))
    except (TypeError, KeyError, ValueError, AttributeError, RecursionError):
        return {}  # unsupported evidence changes no send and never supplies a digest


# What a canonical row holds of a native reply: its part kinds, each with the fields the row says or only a protocol reads.
_HELD_BLOCKS = {"text": {"text"}, "tool_use": {"id", "name", "input", "caller"}}
_HELD_ITEMS = {"message": {"id", "role", "status", "phase", "content"},
               "function_call": {"id", "status", "call_id", "name", "arguments"}}
_HELD_TEXT = {"output_text": {"text"}}


def native_exposure(row):
    """What a row's native receipt says of its visible source: ``(whole, blocks, replay)``.

    ``whole``: the row's own text and calls hold everything the reply showed, in its order, so a wire without its replay
    can show it. Reasoning aside, a server block, a citation or any other filled field exists only in the exact replay,
    a canonical row puts its text before its calls, so shown text after a call is order only the replay keeps, and a
    receipt no longer bound to its row cannot say what was shown. ``blocks``: the exact direct-Anthropic content.
    ``replay``: the digest of a Responses reply's items, ``""`` for a reply that never replays. A row without a receipt is whole unless
    the route change that discarded it left its mark (``NATIVE_TOOL_FOLD_HOLD_KEY``)."""
    from ouroboros.anthropic_native_custody import ANTHROPIC_NATIVE_RECEIPT_KEY, native_content_for_exposure
    from ouroboros.llm_messages import route_only_block
    from ouroboros.openai_responses_custody import RESPONSES_RECEIPT_KEY, items_for_exposure

    def held(parts, kinds):
        for part in parts if isinstance(parts, list) else [parts]:
            fields = kinds.get(str(part.get("type"))) if isinstance(part, dict) else None
            if not route_only_block(part) and (fields is None or {
                    key for key, value in part.items() if value not in (None, "", [], {})} - fields - {"type", "cache_control"}):
                return False
        return True

    def in_order(parts, call, said):  # no shown text after the first call: the canonical row's text-then-calls order
        called = False
        for part in parts:
            if route_only_block(part):
                continue
            called = called or part.get("type") == call
            if called and said(part):
                return False
        return True

    if ANTHROPIC_NATIVE_RECEIPT_KEY in row:
        blocks = native_content_for_exposure(row)
        text = "".join(str(block.get("text") or "") for block in blocks or () if block.get("type") == "text")
        if blocks is None or text != (row.get("content") or ""):
            return False, None, None
        return held(blocks, _HELD_BLOCKS) and in_order(blocks, "tool_use", lambda block: block.get(
            "type") == "text" and bool(block.get("text"))), blocks, None
    if RESPONSES_RECEIPT_KEY in row:
        from ouroboros.openai_responses_custody import message_text

        replay, items = items_for_exposure(row) or (None, ())
        # The call fragment of an incomplete reply is no canonical call (``_bound_items``).
        items = [item for item in items if replay or item.get("type") != "function_call"]
        return replay is not None and held(items, _HELD_ITEMS) and all(
            held(item.get("content") or [], _HELD_TEXT) for item in items if item.get("type") == "message") and in_order(
            items, "function_call", lambda item: item.get("type") == "message" and bool(message_text(item))), None, replay
    return not row.get(NATIVE_TOOL_FOLD_HOLD_KEY), None, None


def ordered_source_exchanges(rows, *, form="chat", native=None):
    """This source in one wire's form (``exchange_form``). An inline display is a complete text, or the exact container
    carrying it."""
    from ouroboros.llm_messages import DISPLAY_KEY, shown_content, text_part

    first, *results = rows
    display = first.get(DISPLAY_KEY)
    faces = [first]
    if isinstance(display, dict) and isinstance(display.get("text"), str):
        # The local tool producer stamps an unchanged string; the unfinished-list producer's
        # projection must match directly (do not treat a flattened mixed list as the full container).
        faces = ([first] if isinstance(first.get("content"), str) else []) + [{**first, "content": shown_content(first)}]
    keys, named = [], form == "named" and bool(results)
    if form == "responses":
        from ouroboros.openai_responses import _call_id

        faces = [{**row, "tool_calls": [{**call, "id": _call_id(call["id"])} for call in row.get("tool_calls") or ()]}
                 for row in faces]
        results = [{**row, "tool_call_id": _call_id(row["tool_call_id"])} for row in results]
    elif named:
        from ouroboros.llm import LLMClient

        def document(body):  # the lane's own encoder: a JSON document of a result's text; an image it only names
            return body if isinstance(body, list) and not all(map(text_part, body)) else LLMClient._gigachat_function_result(body)

        names = {call.get("id"): (call.get("function") or {}).get("name") for call in first["tool_calls"]}
        results = [{"role": "function", "name": names.get(row.get("tool_call_id")), "content": document(row.get("content"))}
                   for row in results]
    for face in faces:
        key = exchange_digest([face, *results], canonical=True, named=named)
        if key is not None:
            if form == "responses" and native:
                keys.append((native_exchange_digest(key, native), True))
            keys.append((key, False))
    return keys


def restore_context_exposure(ctx, messages, *, source_task_id=None):
    """Recheck only older physical proofs; preserve independent delivery evidence."""
    from ouroboros.model_send_seal import PHYSICAL_EXPOSURE_VERSION, read_context_observation_exposure

    pending = getattr(ctx, "_pending_compaction", None)
    if not isinstance(pending, dict):
        pending = {}  # The next round still owns discarding and disclosing a saved count-only request.
    views = (getattr(ctx, "_last_context_observation", None),
             getattr(ctx, "_inspected_context_view", None), pending.get("observed"))
    proofs = {}
    for view in views:
        if (not isinstance(view, dict) or view.get("exposure_version") == PHYSICAL_EXPOSURE_VERSION
                or view.get("exposure_basis") == "live_delivered_rows"):
            continue
        ref = view.get("physical_source_ref")
        if not isinstance(ref, dict):
            continue
        key = (view["revision"], ref.get("sha256"))
        if key not in proofs:
            proofs[key] = read_context_observation_exposure(ctx, view["messages"], ref, source_task_id=source_task_id)
        basis, exposed, carriers = proofs[key] or ("unavailable", (), [])
        view.update(exposure_version=PHYSICAL_EXPOSURE_VERSION, exposure_basis=basis, exposed_units=list(exposed), physical_carriers=carriers,
                    physical_source_status="observed_projection" if proofs[key] else "unavailable")
    # Every saved keep list is checked: an earlier version saved required_exposed_unit_ids for a clamped count too.
    if isinstance(keep := pending.get("keep_unit_ids"), (list, tuple)):
        required = _legacy_fold_requirements(pending, keep, messages)
        if isinstance(required, str):  # refused as today's tool refuses it: its receipt says why nothing left
            from ouroboros.tools.compact_context import receipt_row
            ctx._pending_compaction = None
            messages.append(receipt_row({"status": "selection_failed", "reason": required}))
        else:  # IDs a request saved stay as proven; only a keep list saved without them gains them
            pending.setdefault("required_exposed_unit_ids", required)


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
    from ouroboros.llm_messages import shown_content

    rows = compaction._view_source_messages(messages[unit.start:unit.end + 1])
    lines, texts = [f"Unit {unit.unit_id}: tool, {unit.context_size_tokens} tokens estimated"], []
    prose = compaction._plain_text(shown_content(rows[0])) if rows else None
    if prose and prose.strip():
        lines.append(f"  assistant: {prose.strip()}")
    results = {str(row.get("tool_call_id") or ""): row for row in rows if str(row.get("role") or "") == "tool"}
    from ouroboros.tools.tool_discovery import unwrap_tool_call_function

    for call in rows[0].get("tool_calls") or []:
        if not (isinstance(call, Mapping) and isinstance(call.get("function"), Mapping)):
            continue  # no call the unit scanner would accept (a departing physical exchange may hold one)
        function = call["function"]
        call_id = str(call.get("id") or "")
        fn_name, _inner, arguments = unwrap_tool_call_function(function)
        shown = (arguments if len(arguments) <= _FACT_ARGUMENTS_CHARS
                 else f"<arguments {len(arguments)} chars, sha256 {compaction._sha256(arguments)[:16]}>")
        result_row = results.get(call_id, {})
        record = read_tool_result_record(result_row)
        executed = str(record.get("tool") or "").strip() if record.get("state") == "recorded" else ""
        display_name = (f"{executed} (requested {fn_name})"
                        if executed and fn_name and executed != fn_name else (executed or fn_name or "?"))
        result = result_row.get("content")
        result_text = compaction._plain_text(result)
        result_chars = len(result_text) if result_text is not None else len(compaction._canonical_json(result))
        raw_facts = record["facts"]
        clean_facts = {k: v for k, v in raw_facts.items()
                       if not (k == "runtime_provenance" and (not v or (isinstance(v, Mapping) and not any(v.values()))))}
        detail = f"; outcome {compaction._canonical_json(clean_facts)}"
        if record["state"] == "unknown":
            detail += f"; outcome binding unknown ({record['reason']})"
        elif record["state"] == "not_started":
            detail += "; not started (no tool invocation)"
        else:
            detail += f"; invocation {record['invocation']['invocation_id']}"
        if record.get("source_ref"):
            detail += f"; source {compaction._canonical_json(record['source_ref'])}"
        lines.append(f"- {display_name} {shown} -> result {result_chars} chars{detail}")
        status = str(record["facts"].get("status") or "unknown")
        if record["state"] == "recorded" and status not in ("ok", "unknown") and result_text:
            texts.append((len(lines), f"  {status} result, verbatim:\n{result_text}"))
    bare = "\n".join(lines)  # an error text no longer than the record naming it stays; a longer log, its reader
    for offset, (index, text) in enumerate([item for item in texts if len(item[1]) <= len(bare)] if error_text else ()):
        lines.insert(index + offset, text)
    return "\n".join(lines)


def _holds_chosen_read(messages, start, end, *, usable_input=None, density=1.0) -> bool:
    """Whether the exchange from its call row ``start`` to ``end`` holds an explicitly chosen body that fits known
    usable input alone (any size when it is unknown). An unanswered Safety return (no later assistant reply) is chosen
    too: its copy of my human's sources is what the mind compares a repeat with (``tool_result_delivery._measured_frame``).
    Only its tool rows are results, read in place: a row the batch attached between the call and them (an image a viewing
    call appended) changes nothing."""
    from ouroboros.tool_capabilities import requested_call_view

    rows, answered = messages[start:end + 1], None  # whether the mind replied after it: read once, for a return only
    results = {str(row.get("tool_call_id") or ""): row for row in rows if row.get("role") == "tool"}
    for call in rows[0].get("tool_calls") or ():
        if not (isinstance(call, Mapping) and isinstance(call.get("function"), Mapping)):
            continue  # no call the unit scanner would accept (``context_compaction._atomic_units``): no chosen read
        try:
            arguments = json.loads(call.get("function", {}).get("arguments") or "{}")
        except (ValueError, TypeError, RecursionError):  # nesting past the decoder's depth chose no read
            continue
        row = results.get(str(call.get("id") or ""))
        mark = row.get(TOOL_RESULT_RECORD_KEY) if row is not None else None  # a return's own code, verified below
        returned = isinstance(mark, Mapping) and isinstance(mark.get("facts"), Mapping) and (
            mark["facts"].get("code") == "SAFETY_RETURNED")
        if returned and answered is None:  # forward to the mind's next reply, never a copy of the rows after it
            answered = any(later.get("role") == "assistant" and not (
                later.get(HOST_CONTEXT_KIND_KEY) == "owner_dialogue" and host_row_intact(later))
                for later in map(messages.__getitem__, range(end + 1, len(messages))))
        returned = returned and not answered
        chosen = row is not None and requested_call_view(str(call["function"].get("name") or ""), arguments) is not None
        if not (chosen or returned) or (record := read_tool_result_record(row))["state"] == "not_started" or not (
                chosen or record["facts"].get("code") == "SAFETY_RETURNED"):
            continue  # only a chosen read's result, or an unanswered Safety return's by its mark, is hashed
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


def _host_copies_record(row: Mapping[str, Any]) -> bool:
    """Recognize this rung's intact capsules, including legacy full-checkpoint receipts."""
    if row.get("role") != "user" or row.get("function_call"):
        return False
    _, meta = compaction._capsule_metadata(row)
    if not meta or meta.get("authorship") != "host" or meta["retention"] != "source_view":
        return False
    tag, _, fingerprint = str(meta["unit_id"]).partition(":")
    checkpoint = meta["checkpoint_ref"]
    digest = checkpoint.get("sha256")
    return (tag == "host-copies" and len(fingerprint) == 64 and checkpoint.get("kind") == "task_source"
            and checkpoint.get("root") == "artifact_store" and isinstance(digest, str) and len(digest) == 64
            and checkpoint.get("path") in {
                f"source_handles/context_checkpoints/{prefix}{fingerprint}-{digest}.json"
                for prefix in ("", "host-copies-")})


def _input_positions(actual: Sequence[Mapping[str, Any]], view: Sequence[Mapping[str, Any]]) -> Optional[Dict[int, int]]:
    """``{position in view: position in the request}`` of the request's own rows in a handed-over view; the rows the
    hand-over wrote have none. None unless every row of the request still stands, in order."""
    kept: Dict[int, int] = {}
    for i, row in enumerate(view):
        at = len(kept)
        if at < len(actual) and (row is actual[at] or row == actual[at]):
            kept[i] = at
    return kept if len(kept) == len(actual) else None


def _register_host_copies(checkpoint, request, fingerprint, before_sha, *, drive_root, task_id) -> bool:
    """Root a receipt's source in the task's call inventory before its card is shown.

    Until a later request's manifest carries the card, no durable record names the source, and a child cancelled
    before that request settles without it. ``source_retention.RetentionWalk.inventory`` walks every call manifest
    of the task; this reclaim record's payload names the source on a followed ``checkpoint_ref`` edge
    (``review_source_closure.source_carrier``) and holds no rows, transcript or model usage."""
    from ouroboros.observability import new_call_id, persist_call

    try:
        persisted = persist_call(
            pathlib.Path(drive_root).resolve(strict=False), task_id=str(task_id or "context_compaction"),
            call_id=new_call_id("context_reclaim_checkpoint"), call_type="context_reclaim_checkpoint",
            payload={"checkpoint_ref": dict(checkpoint), "observed_view_revision": before_sha,
                     "selection_fingerprint": fingerprint},
            manifest={"route_fp": request.route_fp, "round_id": request.round_id,
                      "selection_fingerprint": fingerprint, "selected_unit_ids": []},
            keep_raw=True)
    except Exception:
        log.warning("Host-copies source not registered for promotion", exc_info=True)
        return False
    return isinstance(persisted, Mapping) and bool(persisted.get("manifest_ref"))


def _dominant_host_section_fit(messages: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """Name the largest ``## `` host section in ``messages[0]`` when reclaim cannot shrink further."""
    if not messages or not isinstance(messages[0], dict) or messages[0].get("role") != "system":
        return None
    content = messages[0].get("content")
    texts = [content] if isinstance(content, str) else [
        str(b.get("text") or "") for b in (content or ()) if isinstance(b, dict) and b.get("type") == "text"]
    joined = "\n\n".join(texts)
    if not joined:
        return None
    best_heading, best_chars = "", 0
    parts = ("\n" + joined).split("\n## ")
    for part in parts[1:]:
        heading = "## " + part.split("\n", 1)[0].strip()
        if len(part) > best_chars:
            best_heading, best_chars = heading, len(part)
    if best_heading and (best_chars >= 16_384 or best_chars * 4 >= len(joined)):
        return {"dominant_host_section": {"heading": best_heading, "chars": best_chars, "system_chars": len(joined)}}
    return None


def _emergency_host_copies(messages, request, *, before_sha, cause, label, measure,
                           drive_root, task_id, replacing_host_kinds, hand_over=None):
    """A receipt for removed rows, never a checkpoint for replaying the surrounding dialogue.

    Its source names every removed position, prior receipts included. The one fresh card is written after the newest
    authored note, so it stands after it (``context_renewal.renewal_seed`` keeps address records after that note): at
    the earliest removed position there, prior receipt included, else directly after the note when every removed row
    precedes it. Where the card stands changes no source position; the request still changes from the earliest removed
    row. The source is written, then registered for child
    promotion (``_register_host_copies``), before the card is published; either failure keeps the view.
    ``hand_over`` decides what is superseded and what the outgoing view gains; positions, rows, digest and the price
    before are always those of ``messages``, the request itself."""
    from ouroboros.artifacts import actor_source_reference, store_actor_source_bytes
    from ouroboros.context_renewal import _newest_note

    view = messages if hand_over is None else hand_over(list(messages))
    kept = _input_positions(messages, view)
    if kept is None:
        log.warning("Review parts not handed over: the request's own rows no longer stand in their order")
        view, kept = messages, {i: i for i in range(len(messages))}
    obsolete = {kept[i] for i in _obsolete_host_rows(view) if i in kept}
    obsolete.update(i for i, row in enumerate(messages)
                    if row.get(HOST_CONTEXT_KIND_KEY) in replacing_host_kinds and host_row_intact(row))
    first_user = next((i for i, row in enumerate(messages) if row.get("role") == "user"), -1)
    obsolete = {i for i in obsolete if i != first_user and messages[i].get("role") == "user"
                and not messages[i].get("function_call")
                and compaction._plain_text(messages[i].get("content")) is not None}
    if not obsolete:
        return messages, compaction._receipt("no_eligible", before_sha=before_sha)
    positions = sorted(obsolete | {i for i, row in enumerate(messages) if i != first_user and _host_copies_record(row)})
    rows = [messages[i] for i in positions]
    unit = compaction._unit_from_slice(rows, 0, len(rows) - 1, trace_refs_by_tool_call_id={},
                                      measurement_density=request.measurement_density)
    if unit is None:
        return messages, compaction._receipt("no_eligible", before_sha=before_sha)
    fingerprint = compaction._sha256(compaction._canonical_bytes({"rung": "host_copies", "transcript": before_sha,
                                                                  "units": [], "host_positions": positions}))
    selection = _Selection((), fingerprint, 0)
    data = compaction._canonical_bytes({"kind": HOST_COPIES_SOURCE_KIND, "schema_version": 1,
        "observed_view_revision": before_sha, "selection_fingerprint": fingerprint, "cause": cause,
        "route_fp": request.route_fp, "round_id": request.round_id, "positions": positions, "rows": rows})
    args = dict(category="context_checkpoints", source_id=f"host-copies-{fingerprint}", data=data, extension="json")
    checkpoint = actor_source_reference(**args)
    unit = replace(unit, unit_id=f"host-copies:{fingerprint}")  # identity of this record, not an original tool unit
    record, ref = compaction._capsule_message(unit,
        f"{len(obsolete)} obsolete host rows replaced together; prior receipts, if any, are in the source.",
        [compaction._part(unit.unit_id, unit.source_text)], checkpoint, request,
        retention="source_view", label=label, address={"checkpoint_ref": checkpoint})
    gone, newest = set(positions), _newest_note(messages)
    first = min((p for p in positions if p > newest), default=None)  # None: every removed row precedes the note
    rebuilt = []
    for i, row in enumerate(view):
        at = kept.get(i)
        if at is None or at not in gone:
            rebuilt.append(row)
        elif at == first:
            rebuilt.append(record)
        if first is None and at == newest:
            rebuilt.append(record)
    reclaimed = measure(messages) - measure(rebuilt)
    if reclaimed <= 0:
        return messages, compaction._receipt("no_measurable_shrink", before_sha=before_sha, selection=selection,
                                  fit=_dominant_host_section_fit(messages))
    try:
        store_actor_source_bytes(pathlib.Path(drive_root), str(task_id or "context_compaction"), **args, fsync=True)
    except Exception:
        log.warning("Obsolete host rows kept: their exact source could not be retained", exc_info=True)
        return messages, compaction._receipt("checkpoint_failed", before_sha=before_sha, selection=selection)
    if not _register_host_copies(checkpoint, request, fingerprint, before_sha, drive_root=drive_root, task_id=task_id):
        return messages, compaction._receipt("checkpoint_failed", before_sha=before_sha, selection=selection)
    return rebuilt, compaction._receipt("applied", before_sha=before_sha,
        after_sha=compaction.context_reclaim_transcript_sha256(rebuilt), selection=selection,
        reclaimed_tokens=reclaimed, goal_reached=reclaimed >= request.reclaim_goal_tokens,
        checkpoint_ref=checkpoint, capsule_refs=[ref], source_refs=(checkpoint,))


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

    Obsolete host rows share an exact removed-rows source; review indexes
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
    obsolete rows are named; the rows and positions retained and the price before are the exact
    input's, never that union's.
    """
    label = _EMERGENCY_LABELS[rung]
    if cause == "output_exhaustion":
        label = label.replace("context-size recovery", "empty-output recovery")
    trace_refs = trace_refs_by_tool_call_id or {}
    density = request.measurement_density
    before_sha = compaction.context_reclaim_transcript_sha256(messages)
    if str(request.transcript_sha256 or "") != before_sha:
        return messages, compaction._receipt("binding_mismatch", before_sha=before_sha)
    measure = measure_candidate or (lambda rows: compaction._context_tokens_for_messages(rows, density))
    if rung == "host_copies":
        return _emergency_host_copies(messages, request, before_sha=before_sha, cause=cause, label=label, measure=measure,
                                     drive_root=drive_root, task_id=task_id, replacing_host_kinds=replacing_host_kinds,
                                     hand_over=hand_over)
    units = compaction.context_units(messages, scope="dialogue", trace_refs_by_tool_call_id=trace_refs,
                          measurement_density=density)
    protected = compaction.owner_protected_unit_ids(messages, units)
    fitting = chosen_read_units(messages, units, usable_input=usable_input, density=density)
    tool_units = [u for u in units if compaction.unit_kind(messages, u) == "tool" and u.generation == 0]
    exposed = _exposed_units(messages, tool_units, observation or {})
    protected |= set() if rung == "chosen_bodies" else (fitting - exposed if release_shown_chosen else fitting)
    raw = [u for u in tool_units if u.unit_id not in protected]
    oversized = chosen_read_units(messages, raw) - fitting  # chosen bodies that alone exceed usable input
    if rung == "bodies":
        eligible = [u for u in raw if u.unit_id in exposed]
    else:
        eligible = [u for u in raw if u.unit_id not in exposed and (u.unit_id in fitting) == (rung == "chosen_bodies")]
    if not eligible:
        return messages, compaction._receipt("no_eligible", before_sha=before_sha)
    fingerprint = compaction._sha256(compaction._canonical_bytes({"rung": rung, "transcript": before_sha,
                                           "units": [u.unit_id for u in eligible], "host_positions": []}))
    # One exact source write for the entire pass. This empty selection checkpoints the
    # original before materialization; only the receipt below names units actually removed.
    selection = _Selection((), fingerprint, 0)
    checkpoint_ref = compaction._persist_reclaim_checkpoint(messages, request, selection, drive_root=drive_root, task_id=task_id)
    if checkpoint_ref is None:
        return messages, compaction._receipt("checkpoint_failed", before_sha=before_sha, selection=selection)
    before_tokens = measure(messages)
    # Precompute each unit's fact text and marginal raw saving once (O(N), never O(N^2)
    # full-transcript re-measurements). Contiguous selected units merge into one capsule
    # and the assembled candidate is verified by ``measure`` once per batch until the goal
    # is reached (or eligible units run out).
    goal = int(request.reclaim_goal_tokens)
    # Price any fixed per-candidate overhead once (e.g. a fresh [CONTEXT_FACTS] row carried by every
    # candidate copy, #4207) so adjacent units can amortize it together while staying O(N).
    base_delta = min(0, before_tokens - measure(list(messages))) if measure_candidate is not None else 0
    facts_by_id = {u.unit_id: _unit_facts(messages, u) for u in eligible}

    def _build_candidate(chosen: Sequence[_AtomicUnit]):
        grouped: List[List[_AtomicUnit]] = []
        for u in chosen:
            if grouped and grouped[-1][-1].end + 1 == u.start:
                grouped[-1].append(u)
            else:
                grouped.append([u])
        proposal: Dict[int, tuple] = {}
        refs_out: List[Dict[str, Any]] = []
        for group in grouped:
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
                combined, "\n".join(facts_by_id[u.unit_id] for u in group),
                [compaction._part(combined.unit_id, combined.source_text)], checkpoint_ref, request, retention="source_view",
                label=label + ("; chosen_body_exceeds_usable_input" if any(u.unit_id in oversized for u in group) else ""),
                address={"checkpoint_ref": dict(checkpoint_ref), "units": members})
            proposal[start] = (end, [record], [ref])
            refs_out.extend(member_refs)
        candidate, c_refs = compaction._materialize_replacements(messages, proposal)
        return candidate, c_refs, refs_out

    from ouroboros.context_measurement import estimate_context_prompt_tokens
    empty_chars = estimate_context_prompt_tokens([], chars=True)
    base_addr = compaction._canonical_json({"checkpoint_ref": dict(checkpoint_ref), "units": []})

    def _hdr_chars(lbl: str) -> int:
        row = {"role": "user", "content": [{"type": "text", "text": f"[{lbl}]\nSource reference: {base_addr}\n"}]}
        return estimate_context_prompt_tokens([row], chars=True) - empty_chars - 2  # +1 array comma, -3 first-member sep

    base_hdr, over_hdr = _hdr_chars(label), _hdr_chars(label + "; chosen_body_exceeds_usable_input")

    def _unit_net_chars(u: _AtomicUnit) -> int:
        member = compaction._canonical_json({"unit_id": u.unit_id, "raw_sha256": u.raw_sha256})
        removed = estimate_context_prompt_tokens(messages[u.start:u.end + 1], chars=True) - empty_chars + 1
        return removed - (len(compaction._canonical_json(facts_by_id[u.unit_id] + "\n," + member)) - 2)

    def _optimal_subruns(block: Sequence[tuple[_AtomicUnit, int]]) -> List[List[tuple[_AtomicUnit, int]]]:
        """Exact 2-state DP maximizing sum(net_chars) - (#capsules)*H over one contiguous block."""
        hdr = over_hdr if any(u.unit_id in oversized for u, _ in block) else base_hdr
        out_v, in_v, out_prev, in_ext = 0, -10**12, [], []
        for _u, g in block:
            close = in_v > out_v
            ext = (in_v + g) >= (out_v - hdr + g)
            out_prev.append(close)
            in_ext.append(ext)
            out_v, in_v = (in_v if close else out_v), ((in_v if ext else out_v - hdr) + g)
        if max(out_v, in_v) <= 0:
            return []
        state_in, runs_rev, cur = in_v > out_v, [], []
        for idx in range(len(block) - 1, -1, -1):
            if state_in:
                cur.append(block[idx])
                if not in_ext[idx]:
                    runs_rev.append(cur[::-1])
                    cur, state_in = [], False
            else:
                state_in = out_prev[idx]
        if cur:
            runs_rev.append(cur[::-1])
        return [r for r in reversed(runs_rev) if sum(g for _, g in r) > (
            over_hdr if any(u.unit_id in oversized for u, _ in r) else base_hdr)]

    blocks: List[List[tuple[_AtomicUnit, int]]] = []
    for u in eligible:
        nc = _unit_net_chars(u)
        if blocks and blocks[-1][-1][0].end + 1 == u.start:
            blocks[-1].append((u, nc))
        else:
            blocks.append([(u, nc)])
    profitable: List[tuple[_AtomicUnit, int, int, int]] = []
    run_id = 0
    for block in blocks:
        for sub in _optimal_subruns(block):
            hdr = over_hdr if any(u.unit_id in oversized for u, _ in sub) else base_hdr
            profitable.extend((u, run_id, nc, hdr) for u, nc in sub)
            run_id += 1

    rebuilt, capsule_refs, reclaimed = messages, [], base_delta
    selected: List[_AtomicUnit] = []
    source_refs: List[Dict[str, Any]] = []
    cursor = 0
    while cursor < len(profitable) and reclaimed < goal:
        needed = max(1, goal - reclaimed)
        batch, est_chars, cur_rid, cur_rchars, last_nc = [], 0, -1, 0, 0
        while cursor < len(profitable):
            u, rid, nc, hdr = profitable[cursor]
            if batch and cur_rchars > 0 and last_nc > 0 and math.floor((est_chars / 4) * density) >= needed:
                break
            cursor += 1
            batch.append(u)
            step = nc - hdr if rid != cur_rid else nc
            cur_rid, cur_rchars, est_chars, last_nc = rid, (step if rid != cur_rid else cur_rchars + nc), est_chars + step, nc
        if not batch:
            break
        trial_selected = [*selected, *batch]
        candidate, refs, s_refs = _build_candidate(trial_selected)
        delta = before_tokens - measure(candidate)
        if delta > reclaimed:
            selected, rebuilt, capsule_refs, source_refs, reclaimed = trial_selected, candidate, refs, s_refs, delta
        elif measure_candidate is not None and len(batch) > 1:
            for u in batch:
                one_selected = [*selected, u]
                c_one, r_one, sr_one = _build_candidate(one_selected)
                d_one = before_tokens - measure(c_one)
                if d_one > reclaimed:
                    selected, rebuilt, capsule_refs, source_refs, reclaimed = one_selected, c_one, r_one, sr_one, d_one
                    if reclaimed >= goal:
                        break
    if reclaimed <= 0:  # no measurable shrink: the receipt names no unit, as none left the view
        return messages, compaction._receipt("no_measurable_shrink", before_sha=before_sha, selection=selection,
                                  checkpoint_ref=checkpoint_ref, fit=_dominant_host_section_fit(messages))
    selection = replace(selection, units=tuple(selected),
                        predicted_reclaim_tokens=sum(u.predicted_reclaim_tokens for u in selected))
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
