"""The mind's own context view: inspect the observed send, author a working note, restore sources."""

from __future__ import annotations

import logging
import copy
import hashlib
import json
import math
import threading
from collections import Counter
from dataclasses import asdict
from itertools import accumulate
from pathlib import Path
from typing import List

from ouroboros.store_connections import StoreBusy
from ouroboros.tools.registry import ToolEntry

log = logging.getLogger(__name__)
_CANONICAL_OBSERVATION = object()
_OBSERVATION_LOCK = threading.Lock()  # Only exchanges observation and map references.
_NOTE_REQUIRED = ("authored_note_required: supply your own working_note "
                  "(keep_unit_ids or keep_last_n select what stays raw, fold_last_n what folds); "
                  "no helper writes it for you.")
# How the host's row after a context view begins (``loop_round_limits._run_authored_context_view`` writes it).
RECEIPT_ROW_PREFIX = "[Context view receipt]"


def receipt_row(notice: dict) -> dict:
    """The host's receipt row: ``RECEIPT_ROW_PREFIX``, a newline, the notice JSON: ``status`` first, then ``note``
    (the unit id of the note this request wrote) when it wrote one (``receipt_note`` reads it back)."""
    return {"role": "user", "content": RECEIPT_ROW_PREFIX + "\n" + json.dumps(notice, ensure_ascii=False)}


def receipt_head(receipt: dict, observed, candidate: list) -> dict:
    """The receipt row's first fields: ``status``, then ``note`` when this request wrote that note (it is in the
    candidate and was not in the observed view; a refused request or a transfer that reused a note names none)."""
    from ouroboros.context_source_view import fold_note_position

    if receipt["status"] == "selection_not_exposed":
        return {"status": receipt["status"], "reason": "Full delivery was not established for a unit needed by this choice; "
                "no note or replacement was applied. Inspect the current view before selecting again."}
    if receipt["status"] == "selection_failed":  # fixed words; the error itself stays on the receipt and its event
        reason = receipt.get("reason") or "Fold not applied. The view and review selection are unchanged."
        if receipt.get("retry_later"):
            reason += " Store busy. Inspect the current view before a fresh fold; no new review needed."
        return {"status": receipt["status"], "reason": reason}
    wrote = (observed is not None and fold_note_position(candidate, receipt) is not None
             and fold_note_position(observed, receipt) is None)
    return {"status": receipt["status"], **({"note": "view:" + receipt["selection_fingerprint"]} if wrote else {})}


SELECTION_FAILURES = (OSError, ValueError, TypeError, KeyError, StoreBusy)  # ``selection_failure`` sorts them
RECEIPT_RETENTION_FAILURES = (OSError, ValueError, StoreBusy)


def receipt_retention_error(exc: BaseException) -> str:
    """A busy canonical read doesn't invalidate the already saved local receipt."""
    from ouroboros.review_history import read_refusal

    refusal = read_refusal(exc)
    if isinstance(refusal, StoreBusy) and refusal.reason != "contention":
        raise refusal
    return f"{type(exc).__name__}: {exc}"


def selection_failure(receipt: dict, exc: BaseException, *, publishing: bool = False) -> dict:
    """``selection_failed``: reading, retaining or publishing the fold's review selection failed, so nothing of the fold
    applies. Report only the input's identity, retained source addresses and the refusal, independent of the candidate's
    fields. Before publication there is no selection write. At publication a busy write with unconfirmed rollback
    propagates; a non-contention StoreBusy also propagates."""
    from ouroboros.review_history import read_refusal

    refusal = read_refusal(exc)
    if isinstance(refusal, StoreBusy) and (refusal.reason != "contention" or (
            publishing and getattr(refusal, "rollback_confirmed", None) is not True)):
        raise refusal
    return {"status": "selection_failed", "review_selection_error": f"{type(exc).__name__}: {exc}",
            **{key: receipt[key] for key in ("before_transcript_sha256", "observed_view_revision", "checkpoint_ref",
                                             "source_refs") if receipt.get(key)},
            **({"retry_later": True} if refusal is not None else {})}


def materialize_authored_view(messages, *, request, **inputs):
    """Apply Main's required-read rule while restoring sources, before selecting or publishing anything."""
    from ouroboros.context_compaction import compact_tool_history_llm
    from ouroboros.review_history import complete_reads, read_refusal

    try:
        with complete_reads():
            candidate, receipt = compact_tool_history_llm(messages, request=request, **inputs)
    except SELECTION_FAILURES as exc:
        if read_refusal(exc) is None:
            raise  # unrelated errors are not fold refusals
        return messages, selection_failure({
            "before_transcript_sha256": request.transcript_sha256,
            "observed_view_revision": request.expected_view_revision,
            "source_refs": request.restore_unit_refs,
        }, exc)
    return candidate, asdict(receipt)


def kept_view(messages: list, receipt: dict, measure) -> list:
    """The next request after a fold that did not apply (``selection_failed``): the view as it was, every arrival with
    it, and the receipt row (``receipt_head``) when ``measure`` (the current memory form and tools) fits them; else the
    view alone, the status kept. Nothing of the discarded candidate (note, saving, measurement, address) is in the row."""
    told = [*messages, receipt_row(receipt_head(receipt, None, messages))]
    try:
        fit = measure(copy.deepcopy(told))
        return told if fit.get("accepted") is True and fit.get("capacity_deficit_tokens") in (0, None) else messages
    except Exception:  # noqa: BLE001 -- a row whose fit cannot be measured is not sent
        return messages


_WROTE_NOTE = receipt_row({"status": "applied", "note": ""})["content"][:-2]  # the row's head up to the note's id


def receipt_note(row) -> str:
    """The unit id of the note a host receipt row says its applied request wrote ("" otherwise); no JSON is parsed."""
    content = row.get("content")
    if not isinstance(content, str) or not content.startswith(_WROTE_NOTE):
        return ""
    end = content.find('"', len(_WROTE_NOTE))
    return content[len(_WROTE_NOTE):end] if end > 0 else ""


def _lone_compact_call(messages: list, index: int) -> bool:
    """The assistant row at ``index`` has ``compact_context`` as its only call and the next row is its result."""
    row = messages[index] if 0 <= index < len(messages) else {}
    calls = row.get("tool_calls") if row.get("role") == "assistant" else None
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return False
    function, result = calls[0].get("function"), messages[index + 1] if index + 1 < len(messages) else {}
    return (isinstance(function, dict) and function.get("name") == "compact_context"
            and result.get("role") == "tool" and result.get("tool_call_id") == calls[0].get("id"))


def _note_meta(row) -> dict | None:
    """A capsule row's own metadata, read without validating or hashing it ({} when unreadable); None otherwise."""
    content = row.get("content") if row.get("role") in {"assistant", "user"} else None
    blocks = [block for block in content if isinstance(block, dict) and "_context_capsule" in block] if isinstance(
        content, list) else []
    return (blocks[0]["_context_capsule"] if isinstance(blocks[0]["_context_capsule"], dict) else {}) if blocks else None


def _handed_over(row) -> bool:
    """An account its producer hands over for the mind to fold (typed keys, presence only): a review-history source,
    a predecessor's notes or a late answer's asker notes."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.context_compaction import REVIEW_HISTORY_MESSAGE_KEY
    from ouroboros.main_context_authority import LATE_ANSWER_NOTES_NAME, PREDECESSOR_NOTES_NAME

    return REVIEW_HISTORY_MESSAGE_KEY in row or row.get(HOST_CONTEXT_KIND_KEY) in {PREDECESSOR_NOTES_NAME,
                                                                                   LATE_ANSWER_NOTES_NAME}


def _mark_changes_row(row) -> bool:
    """A journal-backed arrival row: the host states each changed mark's latest change, or my held notes' head changes
    or a linked source's new rows (``held_note_relay``), in one typed row. It is an arrival (not an owner row and not
    a first-request host row), so an ordinary fold may take it."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.held_note_relay import HEAD_CHANGES_KIND, SOURCE_ROWS_KIND
    from ouroboros.mark_anchors import MARK_CHANGES_KIND

    return row.get(HOST_CONTEXT_KIND_KEY) in (MARK_CHANGES_KIND, HEAD_CHANGES_KIND, SOURCE_ROWS_KIND)


def standing_rows(messages: list) -> dict:
    """Positions that stand through an ordinary fold (default selectors), each with the position of the note whose
    own rows they are (None for the start). One walk; no content is hashed or validated and no call is parsed (it
    runs whenever a round's facts row is written).

    The start: every row between the assignment and the model's first answer (or a host source view, whichever comes
    first), typed or not, except capsules and the accounts handed over for the mind to fold (``_handed_over``); a
    journal-backed mark-change row (``_mark_changes_row``) ends that block: it is an arrival, not one of that
    request's own rows, and the mark and its tail there neither stand nor are replayed: the recurring rows after
    it in that first block (the facts, the clock) may be rewritten, and a capability change the dispatch adds
    once is checkpointed on a fold, not regenerated. Then, in order: a note (a capsule that is
    not a host source view) is remembered by its unit id; a
    start row, owner words or a row that is no unit continue the walk; a lone ``compact_context`` call with its result
    is a note's own call when the host's receipt row in its range (up to the next assistant row or capsule) names that
    note as the one its request wrote (``receipt_note``): the call, its result and the rest of that range (the input
    of the request sent after that fold) stand, owned by that note, up to a mark-change arrival in that range: that
    arrival ends what stands there, and the round's own tail after it neither stands nor is replayed (recurring
    facts and clock may be rewritten, a one-time capability notice checkpointed on a fold, not regenerated); unless
    something the host will fold later arrived in that round (a handed-over account or a roster note); then that fold
    leaves nothing that stands. A refused or no-op call, a transfer that reused a note, a fold made before receipts
    named their note, a fold that left something foldable between its note and its call or shared its row with another
    call, and a reviewer session's fold (its notice is not the host's receipt row) leave nothing that stands.
    Anything else a full fold takes (a tool unit, prose, a host source view, a handed-over account) ends the walk.

    A mark-change arrival is not one of those: it ends what stands at its own position (the first block above, a
    fold's own range below) and never stands itself. Before the first answer only the recurring rows after it pass
    (the facts, the clock, a one-time capability change): they neither stand nor end the walk, so a later clean fold
    is still found, while any other typed row, a barrier or a row of the mind's own (its reply, its evidence) still
    ends it. A later arrival keeps its former fold-range handling. The host states an arrival of the fold's own
    round after that fold's receipt, so an
    arrival before a fold's call belongs to an earlier round: that fold's round brought nothing foldable and its
    call, result and receipt stand."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_ROW_KINDS, owner_context_rows
    from ouroboros.capability_breakage import CHANGE_KIND
    from ouroboros.context_compaction import _is_dialogue_prose_row
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME
    from ouroboros.peer_roster import ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME
    from ouroboros.send_clock import CLOCK_ROW_NAME

    # Only these rows may be rewritten: the facts and the clock on every send, and a capability change once by the
    # dispatch that owns the round, checkpointed on a fold, not regenerated. Any other typed host row is content,
    # not a repeating tail, and stays a barrier.
    recurring_tail = {CONTEXT_FACTS_NAME, CLOCK_ROW_NAME, CHANGE_KIND}

    first = next((i for i, row in enumerate(messages) if row.get("role") == "user"), None)
    if first is None:
        return {}
    end = next((i for i in range(first + 1, len(messages)) if (_note_meta(messages[i]) or {}).get("retention")
                == "source_view" or messages[i].get("role") == "assistant" and _note_meta(messages[i]) is None),
               len(messages))
    # A mark-change arrival ends the first request's block: it is not one of that request's own rows, and it and
    # the recurring rows after it in the same block (that round's tail) neither stand nor are replayed: those facts
    # and clock may be rewritten, the one-time capability notice checkpointed on a fold, not regenerated.
    start_end = next((i for i in range(first + 1, end) if _mark_changes_row(messages[i])), end)
    standing = {i: None for i in range(first + 1, start_end)
                if _note_meta(messages[i]) is None and not _handed_over(messages[i])}
    notes, i, beside = {}, first + 1, owner_context_rows(messages)  # the rows my human's words cite stand as theirs
    while i < len(messages):
        row, meta = messages[i], _note_meta(messages[i])
        if meta is not None:
            if meta.get("retention") == "source_view":
                break
            if meta.get("unit_id"):
                notes[meta["unit_id"]] = i
        elif not (i in standing or i in beside or row.get(HOST_CONTEXT_KIND_KEY) in OWNER_ROW_KINDS):
            calls = row.get("role") == "assistant" and bool(row.get("tool_calls"))
            # A mark-change arrival ends what stands at its own position (the first block above, a fold's own range
            # below); it is not prose and not a barrier, so the walk continues and a later clean fold is still found.
            if _mark_changes_row(row):
                # The host rows after it (its round's own tail) neither stand nor are replayed: they do not end the
                # walk. Before the first answer that tail is narrowed to the recurring rows (the facts, the clock) and
                # a one-time capability notice, checkpointed on a fold, not regenerated; a later arrival keeps the
                # wider tail. A barrier or a row that is not a host row (the mind's own reply, its evidence) still ends it.
                tail = i + 1
                while (tail < len(messages) and messages[tail].get(HOST_CONTEXT_KIND_KEY)
                       and (i >= end or messages[tail].get(HOST_CONTEXT_KIND_KEY) in recurring_tail)
                       and not _handed_over(messages[tail])
                       and messages[tail].get(HOST_CONTEXT_KIND_KEY) not in {ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME}):
                    tail += 1
                # The walk resumes after that tail; the row it lands on (a barrier, the mind's own reply, a note) is
                # handled by the ordinary rules and ends the walk only where it ends it elsewhere.
                i = tail - 1
            elif _handed_over(row) or calls or _is_dialogue_prose_row(row):
                lone = calls and notes and _lone_compact_call(messages, i)
                stop = next((j for j in range(i + 2, len(messages)) if messages[j].get("role") == "assistant"
                             or _note_meta(messages[j]) is not None), len(messages)) if lone else i
                span = messages[i + 2:stop]
                # A mark-change arrival in that range ends what stands there: the round's own tail after it (its
                # facts and the clock of that send) neither stands nor is replayed (those facts and clock may be
                # rewritten), so it leaves with the arrival instead of standing for ever.
                mark_at = next((j for j in range(i + 2, stop) if _mark_changes_row(messages[j])), stop)
                owner = next((notes.get(receipt_note(later)) for later in messages[i + 2:mark_at] if receipt_note(later)), None)
                if owner is None or any(_handed_over(later) or later.get(HOST_CONTEXT_KIND_KEY) in {
                        ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME} for later in span):
                    break  # what a full fold takes: no later rows stand
                standing.update({index: owner for index in range(i, mark_at)})
                i = stop
                continue
        i += 1
    return standing


def _standing_unit_ids(units, standing: dict, named=()) -> list:
    return [unit.unit_id for unit in units if unit.unit_id not in named
            and all(i in standing for i in range(unit.start, unit.end + 1))]


def record_context_view(ctx, messages, tool_schemas, *, physical_capture=_CANONICAL_OBSERVATION,
                        fit_measurement=None, answer=None, cache_read=None) -> None:
    """Capture a usable turn's canonical source; prospective pricing never calls this.

    Nothing is added to the prompt or cache identity. Inspect pins this one
    observation for a later authored request, so its own tool pair and newer
    owner messages cannot make that request stale by construction.
    Physical vision/provider projections remain in the existing request artifacts.
    ``answer`` is that turn's message and its operation's route: on Claudexor
    only it names the recipient of a view Max may return to (``answered_recipient``).
    ``cache_read``: ``answer_cache_read`` of this very answer, from a caller that observes
    without a capture; a captured send's own is bound to its round here (``_cache_read``).
    """
    from ouroboros.context_compaction import context_reclaim_transcript_sha256
    from ouroboros.section_floor import shown_core
    from ouroboros.context_view_facts import system_block_origins

    observed = copy.deepcopy(messages)
    plan, mode = getattr(ctx, "context_fit_plan", None), getattr(ctx, "active_context_mode", "") or "max"
    memory = getattr(getattr(plan, "core", None), "memory_view", None) is not None
    observation = {
        "revision": context_reclaim_transcript_sha256(observed),
        "messages": observed, "tool_schemas": copy.deepcopy(tool_schemas),
        # Continuations retain values, never the live plan. The same core can
        # render this captured selection even after another form was chosen.
        "memory_core_sha256": shown_core(plan, mode) if memory else "",
        "memory_mode": mode if memory else None,
        "memory_facts": copy.deepcopy(plan.projection(mode).memory_facts) if memory else {},
        "fit_measurement": copy.deepcopy(fit_measurement),
        "origin_estimator": _origin_estimator(ctx, physical_capture),
        "system_origins": system_block_origins(observed[0], plan, mode) if observed else [],
    }
    if physical_capture is not _CANONICAL_OBSERVATION:  # non-Main keeps its own observation boundary
        from ouroboros.model_send_seal import PHYSICAL_EXPOSURE_VERSION, read_context_observation_exposure

        ref = getattr(physical_capture, "candidate_manifest_ref", None)
        observation["chronicle_lead_rule"] = ref.get("chronicle_lead_rule") if isinstance(ref, dict) else None
        cache_read = _cache_read(ctx, physical_capture)
        observation.update(exposed_units=[], exposure_version=PHYSICAL_EXPOSURE_VERSION, physical_source_status="unavailable")
        sent_mode = getattr(getattr(physical_capture, "physical_context", None), "rendered_mode", None)
        if memory and sent_mode == mode:  # whom this very view went to: a Max asked on it is theirs (``max_recipient``)
            observation["recipient"] = (  # a plan prepared since (a rotation's) names none
                bound_for(physical_capture) if getattr(physical_capture, "provider", "") != "claudexor" else
                [] if max_return_refusal(plan, mode) else answered_recipient(physical_capture, answer, plan))
        if ref and (proof := read_context_observation_exposure(
                ctx, observed, ref, answered_attempt_id=physical_capture.attempt_id)) is not None:
            basis, exposed, carriers = proof
            observation.update(exposed_units=list(exposed), exposure_basis=basis, physical_carriers=carriers,
                               physical_source_status="observed_projection",
                               physical_attempt_id=physical_capture.attempt_id, physical_source_ref=ref)
    if cache_read is not None:
        observation["cache_read"] = cache_read  # the provider's counts of this very send (inspect's ``cached_prefix``)
    publish_context_observation(ctx, observation)


def rebound_view_sha256(observed: list, messages: list) -> str:
    """How a fold of ``observed`` still binds once the answering account's rebind rewrote its memory frame in place
    (``context_compaction._authored_view``): the digest of those rows exactly as that rebind left them. "" where a row
    outside the frame (the system row, the program history) changed or moved: unit ids are positions, so it refuses."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, PROGRAM_HISTORY_KIND
    from ouroboros.context_compaction import _view_source_messages, context_reclaim_transcript_sha256

    prefix = messages[:len(observed)]
    if len(prefix) != len(observed) or observed == prefix:
        return ""  # the ordinary binding suffices
    for index, (old, new) in enumerate(zip(observed, prefix)):
        if old == new or (index == 0 and old.get("role") == new.get("role") == "system"):
            continue
        if old.get(HOST_CONTEXT_KIND_KEY) != PROGRAM_HISTORY_KIND or new.get(HOST_CONTEXT_KIND_KEY) != PROGRAM_HISTORY_KIND:
            return ""
    return context_reclaim_transcript_sha256(_view_source_messages(prefix))


def _cache_read(ctx, capture) -> dict | None:
    """``answer_cache_read`` of the usable send ``capture`` records, from what the loop kept when it accepted that
    answer (``_last_round_cache_usage``); None where the last accepted call is another round's."""
    usage, physical = getattr(ctx, "_accumulated_usage", None) or {}, getattr(capture, "physical_context", None)
    last, record = usage.get("_last_llm_call_meta") or {}, usage.get("_last_round_cache_usage") or {}
    if not last.get("usable_solve_response") or last.get("round_id") != getattr(physical, "round_id", None):
        return None
    return answer_cache_read(record, record.get("round"), getattr(getattr(ctx, "context_fit_plan", None), "provider", ""))


def answer_cache_read(usage, round_idx, provider="") -> dict | None:
    """The provider's own counts of one answer, from that answer's ``usage``, never a running total: its input and what
    of it was read from cache. None where either count is unreported, which no zero may stand for (a send that brought
    no answer reports neither). ``part_of_input`` says whether the cached count is known to lie inside the input count
    (``capability_evidence`` owns which providers report an inclusive total and what a doubled gateway row looks like),
    ``one_request`` whether the two are known to describe one provider request. A Claude Code launch can hold several
    and reports their sum: it was one only where its engine states that whole sum as the input of its first response.
    A place or a cost is derived only where both hold. ``provider``: the route's, for a usage that names none."""
    from ouroboros.capability_evidence import _CACHE_INCLUSIVE_PROMPT_TOKEN_PROVIDERS, gateway_double_counted_cache
    from ouroboros.event_usage import event_token_counts

    counts = event_token_counts(usage)
    given, cached = counts["prompt_tokens"], counts["cached_tokens"]
    if not given or cached is None:
        return None
    provider = str(usage.get("provider") or provider or "")
    inside = (0 <= cached <= given and provider.strip().lower() in _CACHE_INCLUSIVE_PROMPT_TOKEN_PROVIDERS
              and not gateway_double_counted_cache(given, cached))
    # Only a Claude Code answer carries this key (``density_identity.engine_reply_facts``); None: it states none.
    first = usage.get("_density_input_tokens", usage.get("density_input_tokens", given))  # raw, or as the loop keeps it
    return {"round": round_idx, "input_tokens": given, "cached_tokens": cached, "part_of_input": inside,
            "one_request": first == given}


def cached_prefix(observed: dict, units) -> dict | str:
    """Where the provider's cache read of the observed send ended among the listed units: a fact, never advice.

    ``cache_read`` holds that send's own provider counts (``answer_cache_read``); they are exact. The place is a host
    estimate: the tool schemas and each row, sized by the request estimator and scaled to sum to the provider's input,
    are counted back from the request's end until they hold the uncached tail. ``first_uncached_unit`` is the first
    listed unit that read did not hold whole (None: it held them all) and ``uncached_units`` how many stand from it
    on; all of them says the read ended before the first one, in the schemas, the system row or the start's rows.
    ``"unknown"``: this view's observation holds no such counts (the send reported none, or its caller keeps none).
    Where the cached count is not known to be a part of the input count (``part_of_input``: a provider that reports
    them apart, a gateway row that adds the read on top), or the two to describe one request (``one_request``: a launch
    can sum several), both counts stand as given and the place is unknown."""
    from ouroboros.context_measurement import estimate_context_prompt_tokens, tool_schema_tokens

    read = observed.get("cache_read")
    if not isinstance(read, dict):
        return "unknown"
    if not (read.get("part_of_input") and read.get("one_request")):
        gap = ("the two are not known to describe one request (a launch can sum several)" if read.get("part_of_input")
               else "this route's cached count is not known to be a part of its input count")
        return {**read, "first_uncached_unit": "unknown", "uncached_units": "unknown",
                "basis": f"provider counts of the observed send, as given; {gap}, so no place is derived"}
    rows = observed["messages"]
    sizes = [estimate_context_prompt_tokens([row]) for row in rows]
    whole = tool_schema_tokens(observed["tool_schemas"]) + sum(sizes)
    tail, at = (read["input_tokens"] - read["cached_tokens"]) * whole / read["input_tokens"], len(rows)
    while at and tail > 0:  # the rows from the end that hold the uncached tail
        at -= 1
        tail -= sizes[at]
    uncached = [unit.unit_id for unit in units if unit.end >= at]
    return {**read, "first_uncached_unit": uncached[0] if uncached else None, "uncached_units": len(uncached),
            "basis": "provider counts of the observed send; the place is a host estimate (rows sized by the request "
                     "estimator, scaled to the provider's input, counted from the end)"}


def _producing_view(ctx):
    """The send that produced this call: a live call's queued request can outlive its connection."""
    from ouroboros.tool_call_log import current_tool_call_id

    issued = (getattr(ctx, "_issued_views", None) or {}).get(current_tool_call_id())
    return issued if issued is not None else getattr(ctx, "_last_context_observation", None)


def residue_by_kind(messages: list) -> dict:
    """What a view keeps in dialogue units, by kind, protected dialogue apart (host estimates); the fold's own call (the
    view's newest call, when it is a lone ``compact_context`` call with its result) is not a tool turn it kept. A lane
    that keeps that open exchange out of its units (``native_tool_unit_active``) has none to leave out."""
    from ouroboros.context_compaction import context_units, owner_protected_unit_ids, unit_kind

    units = context_units(messages, scope="dialogue")
    protected, residue = owner_protected_unit_ids(messages, units), {}
    own = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") == "assistant"
                and messages[i].get("tool_calls")), -1)
    for unit in units:
        if unit.start == own and _lone_compact_call(messages, own):
            continue  # the fold's own call
        row = residue.setdefault("protected" if unit.unit_id in protected else unit_kind(messages, unit), [0, 0])
        row[0], row[1] = row[0] + 1, row[1] + unit.context_size_tokens
    return {kind: {"units": units_, "tokens": tokens} for kind, (units_, tokens) in sorted(residue.items())}


def note_name(meta: dict | None, unit_id: str) -> str:
    """The name a note keeps: the ``view:…`` id its own fold gave it, which no later fold moves; a note without one
    (written before those ids, or by a helper) has only the unit id of its place. ``replace_note_ids`` takes both."""
    given = str((meta or {}).get("unit_id") or "")
    return given if given.startswith("view:") else unit_id


def view_notes(messages: list, *, own: bool = False) -> list:
    """The working-view notes in ``messages``, in transcript order: ``{id, written, first_line}`` for every capsule
    except a host source view, under the name it keeps (``note_name``), which ``replace_note_ids`` takes; ``own``: only the notes
    the mind authored (``authorship`` actor, as the round facts count its own notes), never a helper's or one whose
    author is not recorded. ``written`` is ``context_compaction.note_written``: the note's own write time, or "not
    recorded" for a note older than that. The one reader of notes for a fold receipt and an arrival line."""
    from ouroboros.context_compaction import _capsule_metadata, _first_line, _unit_from_slice, note_written

    notes = []
    for index, message in enumerate(messages):
        meta = _capsule_metadata(message)[1]
        if meta is None or meta.get("retention") == "source_view" or own and meta.get("authorship") != "actor":
            continue
        unit = _unit_from_slice(messages, index, index, trace_refs_by_tool_call_id={}, capsule_meta=meta)
        if unit is not None:
            notes.append({"id": note_name(meta, unit.unit_id), "written": note_written(meta), "first_line": _first_line(message)})
    return notes


def _body_source(messages: list, unit) -> str:
    """What a removed unit was, as inspect names its kind; a tool unit adds each call's name and argument head, pictures
    a tool attached their captions."""
    from ouroboros.context_compaction import _BODY_ARGUMENT_CHARS, unit_kind
    from ouroboros.context_images import attached_captions
    from ouroboros.tools.tool_discovery import unwrap_tool_call_function

    kind = unit_kind(messages, unit)
    if kind != "tool":
        return " ".join([kind, *attached_captions(messages[unit.start])])
    calls = []
    for call in messages[unit.start].get("tool_calls") or ():
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        fn_name, _inner, arguments = unwrap_tool_call_function(function)
        calls.append(f"{fn_name or '?'} " + (arguments if len(arguments) <= _BODY_ARGUMENT_CHARS
                                            else arguments[:_BODY_ARGUMENT_CHARS] + "…"))
    return "tool " + "; ".join(call.rstrip() for call in calls)


def turn_calls(rows: list, start: int) -> list:
    """The tools the model turn at ``start`` called, in order; a gateway call (``call_tool``) by the tool it reached."""
    from ouroboros.tools.tool_discovery import unwrap_tool_call_function

    calls = rows[start].get("tool_calls") if 0 <= start < len(rows) and isinstance(rows[start], dict) else None
    return [unwrap_tool_call_function(call.get("function") if isinstance(call, dict) else None)[0] or "?"
            for call in (calls if isinstance(calls, list) else ())]


def turn_shape(names) -> str:
    """``name×count`` per tool in first-call order: what one turn called, without arguments."""
    return ", ".join(f"{name}×{count}" for name, count in Counter(names).items())


def foldable_tool_units(rows: list, units=None, stand=None) -> list:
    """The tool units ``fold_last_n`` counts, oldest first: each one model turn with all its calls and their results,
    none that stands through a fold (``standing_rows``). Inspect's facts and the round facts count the same."""
    from ouroboros.context_compaction import context_units, unit_kind

    units = context_units(rows, scope="dialogue") if units is None else units
    stand = set(_standing_unit_ids(units, standing_rows(rows)) if stand is None else stand)
    return [unit for unit in units if unit_kind(rows, unit) == "tool" and unit.unit_id not in stand]


def fold_count_refusal(rows: list, tool_units: list, asked: int, exposed_units=None) -> str:
    """Why ``fold_last_n`` above the foldable tool turns is refused, never clamped to them: a count meant as calls
    would otherwise fold every turn there is, the reads the author meant to keep raw among them. The refusal names
    how many turns and calls there are and the newest eight turns' shapes, so the author can count again. With the
    observed send's proof of what it showed (``exposed_units``) the retry it names folds only the newest turns that
    send showed: the boundary takes no turn it did not show (``selection_not_exposed``)."""
    have = len(tool_units)
    exposed = {(ref.get("unit_id"), ref.get("raw_sha256")) for ref in exposed_units or ()}
    shown = have if exposed_units is None else next((n for n, unit in enumerate(reversed(tool_units))
                                                     if (unit.unit_id, unit.raw_sha256) not in exposed), have)
    shapes = [f"{unit.unit_id}: {turn_shape(turn_calls(rows, unit.start))}" for unit in tool_units[-8:]]
    calls = sum(len(turn_calls(rows, unit.start)) for unit in tool_units)
    return (f"fold_last_n={asked} counts tool turns (one model turn with all its calls and results), not calls; the "
            f"observed view has {have} foldable tool turn{'s' * (have != 1)} with {calls} call{'s' * (calls != 1)}"
            f"{f', the newest {len(shapes)}' if have > len(shapes) else ''}, oldest first: {'; '.join(shapes)}. "
            + (f"fold_last_n={have} folds them all, with the rows after the first; keep_unit_ids=[] also folds the "
               "eligible rows before it" if shown == have else f"The observed send showed only the newest {shown} of "
               "them, and a fold takes only turns it showed: " + (f"fold_last_n={shown} folds those, with the rows "
               "after the first" if shown else "no count folds them now")) + ". Current context is unchanged.")


def view_count_facts(rows: list, units=None) -> list:
    """The round facts' counts of the view: the notes I wrote that it holds (17.10.2026: after 42 folds I told my
    human I had never folded) and the tool turns ``fold_last_n`` counts (``foldable_tool_units``; ``units``: the
    view's dialogue units when the caller already walked them)."""
    from ouroboros.context_compaction import _capsule_metadata

    own = sum(1 for row in rows if (_capsule_metadata(row)[1] or {}).get("authorship") == "actor")
    return [f"own notes in view {own}", f"foldable tool turns {len(foldable_tool_units(rows, units))}"]


# What a fold receipt tells its author, beside its counts: every key a fact, none an instruction.
FOLD_FACT_KEYS = ("replaced_notes", "notes_kept", "restore_checkpoint", "bodies_removed")
SAMPLE_CHARS = 60  # one removed turn in a receipt row's ``sample``; four of them stay within 240


def fold_facts_view(receipt: dict, observed, *, stored: bool) -> dict:
    """What an applied fold's receipt row tells its author about the units that left the view (``bodies_removed``):
    the removed tool turns, their calls and the other rows, as counts. With the stored receipt's address (``stored``)
    the lists stay there: the row counts them (``at_source``) and samples the removed turns, the oldest two and newest
    two as ``unit_id: name×n`` without arguments (``sample``, the first detail dropped when the row does not fit).
    Without that address the row carries the lists themselves beside the counts. Its size never grows with the number
    of removed units, and a bare count of removed bodies no longer stands alone: it never showed which reads left."""
    rows, turns, other = observed if isinstance(observed, list) else [], [], 0
    for body in receipt.get("bodies_removed") or ():
        try:
            unit_id = str(body["address"]["unit_id"])
            _, start, end, _ = unit_id.split(":")
        except (KeyError, TypeError, ValueError):
            continue
        names = turn_calls(rows, int(start))
        if names:
            turns.append((unit_id, names))
        else:
            other += int(end) - int(start) + 1
    counts = {"tool_turns": len(turns), "tool_calls": sum(len(names) for _, names in turns), "other_rows": other}
    if not stored:
        return {**{key: receipt.get(key) for key in FOLD_FACT_KEYS}, **{key: n for key, n in counts.items() if n}}
    sample = [(line if len(line) <= SAMPLE_CHARS else line[:SAMPLE_CHARS - 1] + "…")
              for line in (f"{unit_id}: {turn_shape(names)}" for unit_id, names in turns[:2] + turns[2:][-2:])]
    at_source = {"bodies_removed": len(receipt.get("bodies_removed") or ()), **counts,
                 "notes_kept": len(receipt.get("notes_kept") or ())}
    return {"replaced_notes": receipt.get("replaced_notes"), "at_source": {key: n for key, n in at_source.items() if n},
            "sample": sample}


def fold_receipt_facts(observed: list, candidate: list, receipt: dict) -> dict:
    """An applied view's facts for the receipt its author reads, and no instruction: the notes in view after it
    (``notes_kept``, ``view_notes``) and each unit of the observed view whose body left it (``bodies_removed``:
    ``{source, address}``, plus ``replay_field`` when its prior reasoning carrier was not plainly replayed),
    restorable from ``restore_checkpoint`` by the address. Notes the author replaced stay
    named by ``replaced_notes``; a body whose unit no longer matches its id and hash is not named. An unapplied
    receipt changed nothing and has none. The stored receipt keeps these lists; the receipt row in view carries only
    their counts (``at_source``) beside its address (``loop_round_limits._run_authored_context_view``)."""
    from ouroboros.context_compaction import _unit_from_slice

    if receipt.get("status") != "applied":
        return {}
    facts = {"notes_kept": view_notes(candidate)} if candidate else {}
    replaced = {note.get("unit_id") for note in (receipt.get("replaced_notes") or {}).get("notes") or ()}
    bodies = []
    for unit_id in receipt.get("selected_unit_ids") or ():
        try:
            _, start, end, _ = str(unit_id).split(":")
            unit = _unit_from_slice(observed, int(start), int(end), trace_refs_by_tool_call_id={})
        except (ValueError, IndexError):
            continue
        if unit is not None and unit.unit_id == unit_id and unit_id not in replaced:
            field = (receipt.get("replay_fields") or {}).get(unit_id)
            bodies.append({"source": _body_source(observed, unit),
                           "address": {"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256},
                           **({"replay_field": field} if field else {})})
    checkpoint = receipt.get("checkpoint_ref")
    if bodies and isinstance(checkpoint, dict):
        facts.update(restore_checkpoint={key: checkpoint[key] for key in ("kind", "root", "path", "size", "sha256")
                                         if key in checkpoint}, bodies_removed=bodies)
    return {key: value for key, value in facts.items() if value}


def _ordinary_frame(observed):
    facts = observed.get("memory_facts") or {}
    room = json.dumps(facts.get("max_room"), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {"core_sha256": observed.get("memory_core_sha256"), "forms_version": (facts.get("floor") or {}).get("forms_version"),
            "max_room_sha256": hashlib.sha256(room.encode("utf-8")).hexdigest()}


def _matches_frame(saved, frame):
    return saved and frame["core_sha256"] and all(saved["identity"].get(k) == v for k, v in frame.items())


def _last_map(observed):
    return observed.get("ordinary_memory") or observed.get("previous_ordinary_memory")


def publish_context_observation(ctx, observation, connection_ctx=None):
    """Install a completed frame, taking the last inspected map at publication time."""
    with _OBSERVATION_LOCK:
        saved = _last_map(getattr(ctx, "_last_context_observation", None) or {})
        if saved:
            key = "ordinary_memory" if _matches_frame(saved, _ordinary_frame(observation)) else "previous_ordinary_memory"
            observation[key] = saved
        ctx._last_context_observation = observation
        if connection_ctx is not None:
            connection_ctx._last_context_observation = observation


def _ordinary_memory(ctx, observed, *, continuation_page):
    """Retain one on-demand metadata source, independent of transcript pagination and later tool pairs. It opens with my
    memory by room at the gate's level, a room a line, before the map of the ordinary view."""
    from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes
    from ouroboros.context_view_facts import ROOMS_BASIS, gate_ledger, heaviest_rooms
    from ouroboros.memory_view_job import view_sha256
    from ouroboros.memory_form_facts import ordinary_composition
    from ouroboros.memory_floor import FORMS_VERSION
    from ouroboros.tool_capabilities import tool_result_limit

    plan = getattr(ctx, "context_fit_plan", None)
    snapshot = getattr(getattr(plan, "core", None), "memory_view", None)
    frame = _ordinary_frame(observed)
    with _OBSERVATION_LOCK:
        current = getattr(ctx, "_last_context_observation", None) or {}
        latest_map = _last_map(current)
        saved = latest_map if _matches_frame(latest_map, frame) else _last_map(observed)

    def publish(result):
        with _OBSERVATION_LOCK:
            latest = getattr(ctx, "_last_context_observation", None)
            observed.pop("previous_ordinary_memory", None)
            observed["ordinary_memory"] = result
            if latest is not None and latest is not observed:
                if _matches_frame(result, _ordinary_frame(latest)):
                    latest.pop("previous_ordinary_memory", None)
                    latest["ordinary_memory"] = result
                elif not latest.get("ordinary_memory") and _last_map(latest) == saved:
                    latest["previous_ordinary_memory"] = result

    def unavailable(reason):
        reply = {"status": "unavailable", "reason": reason, "observed_frame": frame}
        if saved:
            which = "retained" if _matches_frame(saved, frame) else "previous"
            reply.update({which + "_source": saved["source"], which + "_identity": saved["identity"]})
        return reply
    if snapshot is None or not observed.get("memory_core_sha256"):
        return unavailable("retained_snapshot_missing")
    if observed["memory_core_sha256"] != plan.core_sha256:
        return unavailable("different_core")
    if ((observed.get("memory_facts") or {}).get("floor") or {}).get("forms_version") != FORMS_VERSION:
        return unavailable("different_forms")
    if not getattr(ctx, "task_id", "") or not getattr(ctx, "drive_root", None):
        return unavailable("actor_source_store_missing")
    max_room = (observed.get("memory_facts") or {}).get("max_room")
    snapshot_sha = (saved["identity"]["snapshot_sha256"] if saved and
                    saved["identity"]["core_sha256"] == plan.core_sha256 else
                    view_sha256(snapshot))
    identity = {**frame, "snapshot_sha256": snapshot_sha, "map_version": 3}
    if saved and all(saved["identity"].get(key) == value for key, value in identity.items()):
        if not continuation_page:
            try:
                read_actor_source_bytes(Path(ctx.drive_root), ctx.task_id, saved["source"])
            except (OSError, ValueError):
                return unavailable("retained_metadata_source_unreadable")
        publish(saved)
        return {"status": "retained_unverified" if continuation_page else "available", **saved}
    try:
        composition = ordinary_composition(snapshot)
        totals = {name: {"json_chars": block["json_chars"], "estimated_tokens": block["estimated_tokens"],
                         "parts": len(block["parts"])} for name, block in composition["blocks"].items()}
        largest = sorted(({"block": name, "part": index, "kind": part["kind"], "form": part["form"],
                           "json_chars": part["json_chars"]}
                          for name, block in composition["blocks"].items() for index, part in enumerate(block["parts"])),
                         key=lambda part: -part["json_chars"])[:3]
        measured = {"story": totals["story"]["estimated_tokens"], "room": totals["room"]["estimated_tokens"],
                    "room_id": snapshot.spec.room_id, "levels": snapshot.spec.work_room_levels}
        recorded = {key: max_room.get(key) for key in measured} if isinstance(max_room, dict) else None
        comparison = {"status": "same_raw_measure" if recorded == measured else
                      "different_raw_measure" if recorded is not None else "unavailable",
                      "recorded": recorded, "measured": measured,
                      "allowance": max_room.get("allowance") if isinstance(max_room, dict) else None,
                      "basis": "Raw story/room and room identity only; calibrated need is not compared."}
        identity.update(role=snapshot.spec.role, room_id=snapshot.spec.room_id)
        rooms = (gate_ledger(plan.core, snapshot) or ((), (), None))[2]  # None: not measured, never an empty table
        document = {"rooms_basis": ROOMS_BASIS, "schema_version": identity["map_version"], "identity": identity,
                    "captured_max_room": max_room, "max_room_comparison": comparison, **composition}
        table, rest = ([json.dumps(row, ensure_ascii=False, separators=(",", ":")) for row in rooms or ()],
                       json.dumps(document, ensure_ascii=False, separators=(",", ":")))
        data = (('{"rooms":[\n' + ",\n".join(table) + "\n]," + rest[1:] if table else rest) + "\n").encode("utf-8")
        roots = dict.fromkeys((Path(getattr(ctx, "budget_drive_root", None) or ctx.drive_root).resolve(),
                               Path(ctx.drive_root).resolve()))
        for root in roots:
            source = store_actor_source_bytes(root, ctx.task_id, category="context_checkpoints",
                                             source_id="ordinary-memory", data=data, extension="json")
        read_actor_source_bytes(Path(ctx.drive_root), ctx.task_id, source)
        page = sum(size <= tool_result_limit("compact_context") for size in accumulate(map(len, table)))  # rows one page holds
        read = {"tool": "read_file", "arguments": {**source["read"]["arguments"], "start_line": 2, "max_lines": max(1, page)}}
        by_room = {"count": sum(row["room_id"] is not None for row in rooms), "table_lines": [2, 1 + len(table)],
                   "heaviest": heaviest_rooms(rooms), "basis": ROOMS_BASIS, "read": read} if table else {"status": "unavailable"}
        result = {"identity": identity, "rooms": by_room,
                  "blocks": totals, "largest": largest, "estimated_tokens": composition["estimated_tokens"],
                  "max_room_comparison": comparison, "source": source,
                  "basis": "ordinary; additive escaped chars, two block roundings, no floor note or savings estimate"}
        publish(result)
        return {"status": "different_source" if saved else "available", **result,
                **({"previous_source_sha256": saved["source"]["sha256"], "previous_source": saved["source"],
                    "previous_identity": saved["identity"]} if saved else {})}
    except (OSError, ValueError, KeyError, TypeError):
        log.debug("Ordinary memory metadata could not be retained", exc_info=True)
        return unavailable("metadata_source_unavailable")


def _origin_estimator(ctx, capture) -> dict:
    """Take the estimator inputs at the usable send, never from the route current at inspection."""
    physical = getattr(capture, "physical_context", None)
    provider = getattr(capture, "provider", None) or None
    effort = (getattr(capture, "effort", None) or {}).get("requested") or None
    route, basis = getattr(physical, "route_fp", ""), getattr(physical, "measurement_basis", "")
    density = getattr(physical, "measurement_density", None)
    if density is None and route:  # older capture; only the same usable Main round can supply the fit
        usage = getattr(ctx, "_accumulated_usage", None) or {}
        last = usage.get("_last_llm_call_meta") or {}
        if (last.get("usable_solve_response") and last.get("round_id") == physical.round_id
                and usage.get("_context_route_fp") == route and usage.get("_context_measurement_basis") == basis):
            density = usage.get("_context_measurement_density")
    known = (provider and effort and route and basis in {"fresh_route_usage", "fresh_model_usage", "refused_input"}
             and isinstance(density, (int, float)) and math.isfinite(density) and density > 0)
    return {"provider": provider, "requested_effort": effort, "density": density if known else None,
            "calibration_basis": basis if known else None, "api_surface": getattr(capture, "api_surface", None) or None}


def _origin_totals(observed: dict, raw_units) -> dict:
    """Page one's whole-request measure: every producer kind the size facts name, all of them, not only
    ``largest_parts``' three largest — over the same walk (``context_view_facts.producer_parts``), so the
    facts row, the size terminal and this page speak one vocabulary and one accounting. Kinds count
    unique transcript rows, not blocks: a system row split over several blocks is one row of each kind
    its blocks name, and no part is aggregated twice. Memory sits inside the system kinds and is never
    added again; only the observed send is counted, so a piece a later address reads is not part of it.
    The unit page keeps its own kinds and prices: this names what fills the view, never what a fold selects."""
    from ouroboros.context_view_facts import part_kinds, producer_parts

    estimator = {"api_surface": None, **(observed.get("origin_estimator") or {})}
    provider, effort, api_surface = (estimator.get(key) for key in ("provider", "requested_effort", "api_surface"))
    has_schema_shape = bool(provider and effort and (provider != "openai" or api_surface))
    # The observation keeps no compatible endpoint layout; a missing shape cannot carry its density into this estimate.
    if not has_schema_shape or provider == "openai-compatible":
        estimator.update(density=None, calibration_basis=None)
    density = estimator.get("density")
    parts = producer_parts(observed["messages"], observed["tool_schemas"],
                           provider=provider if has_schema_shape else "", active_effort=effort or "",
                           density=density or 1.0, system_origins=observed.get("system_origins", ()),
                           raw_units=raw_units, api_surface=api_surface or "", schema_reference=lambda _: None)
    basis = ("one whole-request fit estimate by producer over the observed canonical rows and schemas; "
             "memory in system kinds, shared framing and unattributed projection separate; "
             "canonical shares scaled if the projected body is shorter")
    if has_schema_shape:
        basis += f"; schema estimate uses provider {provider}, requested effort {effort}"
        if api_surface:
            basis += f", API {api_surface}"
        if provider == "openai" and api_surface in {"chat.completions", "chat_completions"}:
            basis += "; schema-reference availability not captured; estimate with inline annotations"
        if provider == "openai-compatible":
            basis += "; endpoint system layout unknown; generic message shape"
    else:
        basis += "; generic schema estimate (provider, requested effort or direct OpenAI API surface unknown for this observation)"
    basis += (f"; calibrated estimate ({estimator['calibration_basis']}, density {density:g})" if density is not None
              else "; raw estimate, no bound calibration")
    kinds = part_kinds(parts)
    return {"accounting": "whole_request_v1", "total": sum(tokens for _kind, (tokens, _rows, _parts) in kinds),
            "basis": basis, "estimator": estimator,
            "kinds": [[kind, tokens, len(rows)] for kind, (tokens, rows, _parts) in kinds]}


MAX_RETURN = "mode:max"  # the one view_address naming a frame: my human's Max, asked back from a Low the window took
_MAX_RETURN_RULE = (
    "The window took this view from my human's Max to Low. view_address mode:max, alone or beside a fold, asks that Max "
    "back for the recipient this view was sent to: my next request on my own route decides it once, and carries it "
    "where a start's own frame of Max, with the memory forms I chose, leaves the work's room beside the whole reply "
    "reserve on that very request and still does as it goes out. If that request goes to another recipient, or Max "
    "does not fit, the ask is spent: it stays Low and a host line says why, and I may ask again. Beside a fold it is "
    "asked only if the fold applies. Unasked, the room this view leaves stays free.")
_MAX_ASKED = (" Max asked back{}: my next request on my own route decides it once, by a start's own frame of Max there. "
              "Going to another recipient than this view's spends the ask, as a Max that does not fit does; a host line "
              "says why it is not taken.")


def bound_for(attempt) -> list:
    """The recipient a request, or the capture of its send, was bound for, as that very request resolved it: provider,
    model, the account it names (``dispatch_account``: a saved connection's revision; the local runtime's is in its
    binding, as a send that could not count its input names none) and the opaque binding of its physical target
    (``recipient``: ``llm_attempt.recipient_scope``). No key, URL or earlier window measurement is in it. Where nothing
    binds the target (no credential, no keyless route) it names none (``[]``), which matches no ask: two unknowns are
    not one recipient. On Claudexor neither a pinned profile, which may be signed in anew, nor Auto names the account
    and its window: the binding is the row of an answer a Max seeks, where the request's final messages carry it
    (``llm_substitution.sought_continuation``) to an engine known to send it to that row's account or to none
    (``binds_continuations``), beside the window it was measured in (one witnessed for an account), as the answer named
    its recipient (``answered_recipient``)."""
    physical, provider = getattr(attempt, "physical_context", None), str(getattr(attempt, "provider", "") or "")
    binding, engine = str(getattr(physical, "recipient", "") or ""), provider == "claudexor"
    named = [provider, str(getattr(attempt, "model", "") or ""),
             "" if engine or provider == "local" else str(getattr(physical, "dispatch_account", "") or ""), binding]
    if engine:
        bound = getattr(physical, "window_witness_bound", False)
        named.append(str(getattr(physical, "window_observation_fp", "") or "") if bound else "")
    return named if binding else []


def answered_recipient(attempt, answer, plan) -> list:
    """The recipient of a Claudexor send, pinned or Auto, whose usable answer is ``answer`` (its message and the route of
    the operation that produced it): the account and model that operation names whole and the answer's own continuation
    names alike, in the form the engine binds (``llm_substitution.answered_continuation``: that row binds my next
    request there), and the window this plan holds for that very account and model (``llm_substitution.plan_account``).
    What the send carried proves nothing: a first Low after a switch may have gone without any continuation. ``[]``
    where any of the three is missing or they disagree."""
    from ouroboros.context_window import observation_scope
    from ouroboros.llm_substitution import _identity, answered_continuation, plan_account
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model

    message, route = answer if isinstance(answer, tuple) and len(answer) == 2 else (None, None)
    row = answered_continuation(message, route)
    if not row:
        return []
    model = str(getattr(plan, "model", "") or "")
    try:
        source, resolved = parse_claudexor_model(model)
    except ValueError:  # a plan of another route prices nothing of this one
        return []
    target = {"connection": claudexor_engine(model, use_local=False), "source": source, "resolved_model": resolved}
    if plan_account(plan, target, str(getattr(plan, "model_role", "") or "")) != _identity(route):
        return []  # no fresh window witnessed for that very account: the pool's largest prices nothing here
    return [str(getattr(attempt, "provider", "") or ""), str(getattr(attempt, "model", "") or ""), "", row,
            observation_scope(plan)]


def max_return_refusal(plan, mode: str) -> str:
    """Why this view has no Max to ask back, "" where it has one: a Low the window took from my human's Max, in a view
    that captured its memory. My human's own Low or Nano stays theirs, a call's view follows its own window."""
    if getattr(getattr(plan, "core", None), "memory_view", None) is None:
        return "this actor has no captured memory view"
    if getattr(plan, "window_basis", ""):
        return "a call's view follows its own conversation window"
    if (preferred := str(getattr(plan, "preferred_mode", "") or "unknown")) != "max":
        return f"my human's mode is {preferred.capitalize()}"
    if mode == "low":
        return ""
    return {"max": "this view already runs in Max",
            "nano": "this view runs in Nano, for the window; the host returns it to Low itself, and that Low can ask"}.get(
                mode, "this view does not run in Low")


def _max_recipient(observed: dict, plan, mode: str) -> tuple:
    """Wish, refusal text, and whether only the recipient of an eligible observed Low is missing."""
    from ouroboros.section_floor import shown_core

    why = max_return_refusal(plan, mode)
    if why:
        return None, why, False
    core = observed.get("memory_core_sha256")
    if not core or core != shown_core(plan, mode) or observed.get("memory_mode") != mode:
        return None, "the view I saw is another memory capture or mode than this one; inspect the current view", False
    sent = observed.get("recipient")
    if not sent:
        return None, ("no send of the view I saw, in the mode it runs now, recorded the recipient it went to (on "
                      "Claudexor only an answer to it names one: the account that answered, its window known, and the "
                      "continuation that binds my next request to it)"), True
    return {"sent": list(sent)}, "", False


def max_recipient(observed: dict, plan, mode: str) -> tuple:
    """The observed Low's recipient or why it cannot receive a Max ask (``loop_routes.max_unfit``)."""
    wish, why, _ = _max_recipient(observed, plan, mode)
    return wish, why


def _ask_max(ctx, observed: dict, view_address, *, alone: bool, has_note_or_restore: bool) -> tuple:
    """Forms, wish, terminal reply, and any refusal of just the optional Max."""
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    forms = [address for address in view_address or () if address != MAX_RETURN]  # mode:max names a frame, not a form
    if len(forms) == len(view_address or ()):
        return forms, None, None, ""
    wish, why, missing_recipient = _max_recipient(observed, getattr(ctx, "context_fit_plan", None),
                                                  getattr(ctx, "active_context_mode", "") or "max")
    if missing_recipient and (forms or (not alone and has_note_or_restore)):
        return forms, None, None, why
    if why:
        return forms, None, _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text=f"{MAX_RETURN} cannot be asked here: {why}. Current context is unchanged.")), ""
    if forms or not alone:
        return forms, wish, None, ""
    queued = getattr(ctx, "_pending_compaction", None)
    if isinstance(queued, dict):
        queued["max_return"] = wish
    else:
        ctx._max_wish = wish
    reply = _MAX_ASKED.format(" with the fold queued before it, only if that fold applies"
                             if isinstance(queued, dict) else "").strip()
    return forms, wish, reply, ""


# Saved folds recognize this acknowledgement on restore (``context_source_view._saved_compact_arguments``).
_REQUESTED = ("Working view requested. The next complete tool boundary preserves exact sources and checks the full "
              "candidate before applying it; the resulting receipt reports actual changes.")


_LATER_PAGE_FIELDS = frozenset({"view_revision", "restore_checkpoint", "ordinary_memory"})  # beside units and paging


def _inspect(ctx, observed: dict, *, offset: int, not_applied=()) -> str:
    """A bounded inventory of the observed view: counts and sizes by kind, then one page of
    units from ``offset`` within the tool's producer page size (``tool_result_limit``), naming
    ``next_offset`` while units remain. The reader rebuilds a restore reference from the one
    ``restore_checkpoint`` and a unit's id and hash instead of receiving it repeated per unit.
    The fields every page would share come once, on page one (``offset`` 0); a later page carries
    its units, the paging, the view revision, the ``restore_checkpoint`` of the observation it lists (a newer
    observation has its own, so a listed unit always restores from its page) and the retained ordinary-memory
    map (``_ordinary_memory``'s continuation read). A page holds at least one unit, so paging always advances:
    only page one's shared fields can leave no room for it, and then page one says so first (``limitation``),
    naming the fields only it carries by size, largest first, beside what the rest of the page takes.
    ``not_applied`` names the note and selectors this call carried: inspection lists the view and applies none."""
    from ouroboros.context_compaction import (_capsule_metadata, _first_line, context_units, note_written,
                                              owner_protected_unit_ids, unit_kind)
    from ouroboros.context_images import attached_captions
    from ouroboros.context_review_menu import bounded_review_menu
    from ouroboros.context_renewal import native_visible_source_rows
    from ouroboros.review_history_view import attachment_transfer_options, review_note_options
    from ouroboros.tool_capabilities import tool_result_limit

    messages = observed["messages"]
    units = context_units(messages, scope="dialogue")
    protected = owner_protected_unit_ids(messages, units)
    checkpoint = observed.get("checkpoint_ref")
    if not checkpoint and getattr(ctx, "task_id", "") and getattr(ctx, "drive_root", None):
        from ouroboros.artifacts import store_actor_source_bytes

        try:
            roots = dict.fromkeys((Path(getattr(ctx, "budget_drive_root", None) or ctx.drive_root).resolve(),
                                   Path(ctx.drive_root).resolve()))
            raw = json.dumps({"messages": messages,
                "observed_view_revision": observed["revision"], "selection_fingerprint": observed["revision"],
                "selected_unit_ids": [unit.unit_id for unit in units]}, ensure_ascii=False).encode("utf-8")
            for root in roots:
                checkpoint = store_actor_source_bytes(root, ctx.task_id, category="context_checkpoints",
                    source_id="view", data=raw, extension="json")
            observed["checkpoint_ref"] = checkpoint
        except (OSError, ValueError):
            checkpoint = None
            log.debug("Inspected context source could not be retained", exc_info=True)
    # Every restore ref remains self-contained. The reader needs the stable
    # content-addressed path/size/hash, not a repeated read_file invocation.
    # Keep the full reader hint on the pinned observation, outside this reply.
    restore_checkpoint = ({key: checkpoint[key] for key in ("kind", "root", "path", "size", "sha256")}
                          if checkpoint else None)
    start, limit = max(0, int(offset or 0)), tool_result_limit("compact_context")
    # The review menus and the totals are page one's price, built once per observed view and pinned on it:
    # a later page carries only its units and the fields every page shares, so it builds no menu and counts
    # no totals. Every selector stays addressable from the pinned map; the fold re-checks its choices against
    # the live ledger anyway (``resolve_observed_review_notes``, ``_available_review_notes``).
    transfers = decisions = origin = menu = None
    if not start:
        transfers = observed.get("review_attachment_transfers")
        if transfers is None:
            transfers = attachment_transfer_options(ctx) if getattr(ctx, "task_id", "") else {}
            observed["review_attachment_transfers"] = copy.deepcopy(transfers)
        decisions = observed.get("review_decisions")
        if decisions is None:
            decisions = review_note_options(ctx) if getattr(ctx, "task_id", "") else {}
            observed["review_decisions"] = copy.deepcopy(decisions)
        # Old caches inferred system authorship from headings; the first read recomputes them without a witness.
        origin = observed.get("origin_totals") if "system_origins" in observed else None
        if origin is None or origin.get("accounting") != "whole_request_v1":
            observed.setdefault("system_origins", [])
            origin = observed["origin_totals"] = _origin_totals(observed, units)
        menu = bounded_review_menu(ctx, decisions, limit)
    exposed = ({(ref.get("unit_id"), ref.get("raw_sha256")): ref.get("replay_field") for ref in observed["exposed_units"]}
               if "exposed_units" in observed else None)
    rows, counts, tokens = [], Counter(), Counter()
    standing, unit_at = standing_rows(messages), {unit.start: unit.unit_id for unit in units}
    for unit in units:
        kind = unit_kind(messages, unit)
        counts[kind] += 1
        tokens[kind] += unit.context_size_tokens
        stands = unit.start in standing and all(i in standing for i in range(unit.start, unit.end + 1))
        row = {"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256, "kind": kind,
               "tokens": unit.context_size_tokens, "eligible": unit.unit_id not in protected and not stands,
               **({"stands": "start of the request" if standing[unit.start] is None
                   else f"own rows of note {unit_at.get(standing[unit.start])}"} if stands else {})}
        if kind == "capsule":
            meta = _capsule_metadata(messages[unit.start])[1]
            row.update(authorship=meta.get("authorship") or "unrecorded", first_line=_first_line(messages[unit.start]),
                       **({} if meta.get("retention") == "source_view" else {
                           "written": note_written(meta), "note_id": note_name(meta, unit.unit_id)}))
        elif kind == "tool":  # one model turn: how many calls it made, of which tools (fold_last_n counts turns)
            names = turn_calls(messages, unit.start)
            row.update(calls=len(names), tools=turn_shape(names))
        elif captions := attached_captions(messages[unit.start]):  # a row of its own: naming its turn does not keep it
            row["pictures"] = captions
        if exposed is not None:
            row["exposed"] = (unit.unit_id, unit.raw_sha256) in exposed
            if field := exposed.get((unit.unit_id, unit.raw_sha256)):  # a prior reasoning carrier not plainly replayed
                row["replay_field"] = field
        rows.append(row)
    notes = [row for row in rows if row["kind"] == "capsule" and "written" in row]
    from ouroboros.memory_floor import view_inventory
    from ouroboros.section_floor import own_view, shown_core
    plan, mode = getattr(ctx, "context_fit_plan", None), getattr(ctx, "active_context_mode", "") or "max"
    memory_available = bool(observed.get("memory_core_sha256")) and observed["memory_core_sha256"] == shown_core(plan, mode)
    # A start sent again after a sleep shows an earlier capture; a chosen form is drawn from this process's own.
    drawn_from = own_view(plan) if memory_available else None
    memory_rows = view_inventory(drawn_from, mode, memory_facts=observed.get("memory_facts") if drawn_from is plan else None)
    rows.extend(memory_rows)
    counts['memory'] += 0
    tokens['memory'] += 0
    for row in memory_rows:
        counts[row['kind']] += 1
        tokens[row['kind']] += row['tokens']
    measurement = observed.get('fit_measurement')
    if measurement is None and not start:
        from ouroboros.loop_model_call import _measure_main_context_view
        measurement = _measure_main_context_view(plan, messages, observed['tool_schemas'],
            mode, getattr(ctx, 'active_effort', ''), 'inspect')
    body = {"view_revision": observed["revision"], "restore_checkpoint": restore_checkpoint,
            "ordinary_memory": _ordinary_memory(ctx, observed, continuation_page=True)} if start else {
        **({"review_decisions": menu} if menu else {}),
        "fit_measurement": measurement,
        "work_room": observed.get('work_room'),
        "resident_memory": (observed.get('memory_facts') or {}).get('blocks', {}),
        "selected_memory_mode": observed.get("memory_mode") if observed.get("memory_core_sha256") else None,
        "ordinary_memory": _ordinary_memory(ctx, observed, continuation_page=start > 0),
        **({"review_attachment_transfer": transfers} if transfers else {}),
        **({"max_return": {"view_address": MAX_RETURN, "rule": _MAX_RETURN_RULE}} if max_recipient(observed, plan, mode)[0] else {}),
        "view_revision": observed["revision"],
        "restore_checkpoint": restore_checkpoint,
        "memory_view_status": "unavailable" if not memory_available else "observed_snapshot" if drawn_from is plan else (
            "captured_at_return: the memory in view was captured before this work's sleep; the forms listed here are of "
            "the capture made at its return, and choosing one puts that capture in view"),
        "memory_re_read_price": "Changing a memory form rewrites the system prefix; later cached input may need re-reading.",
        "inventory": {"units": len(rows), "eligible": sum(row["eligible"] for row in rows),
                      "tokens": sum(tokens.values()),
                      "by_kind": {kind: {"units": counts[kind], "tokens": tokens[kind]} for kind in sorted(counts)}},
        # Every note standing in the view in one place, whichever page its unit row lands on (a host source view
        # is no note), and where the observed send's cache read ended among the listed units: facts, no advice.
        "notes": {"count": len(notes), "tokens": sum(row["tokens"] for row in notes),
                  "listed": [{key: row[key] for key in ("note_id", "tokens", "written")} for row in notes]},
        "cached_prefix": cached_prefix(observed, units),
        "origin_totals": origin,
        "schema_names": [s["function"]["name"] for s in observed["tool_schemas"]],
        "rule": ("This revision names the observed messages; schemas are listed separately. Units are complete tool "
                 "units, earlier records, your own completed replies (kind assistant), completed prose rows and pictures a "
                 "tool attached, apart from its turn (both kind user; "
                 "eligibility distinguishes governing owner words); a unit with eligible=false carries protected dialogue "
                 "and stays whole, or stands (stands says why) until an explicit keep_unit_ids list omits it or its note is replaced. units is one page in transcript order (offset, total; next_offset while more remain: "
                 "call inspect again with that offset; a later page repeats only view_revision, restore_checkpoint and "
                 "ordinary_memory beside its units and the paging). native_visible_sources can appear within the same paging: "
                  "row positions and retained redacted search projections or gaps, not units, exposure proofs or replay. "
                  "For read_mode=paged follow read_file's source-character cursor. For fixed_cursor request the whole JSON once; "
                  "if delivery cuts it, that reader cannot advance. origin_totals is page one's whole-request "
                 "measure by the size facts' producer kinds — review decisions, the assignment and the schemas "
                 "included — never a unit list; the review menus are the observation's pinned capture, built on page "
                 "one. A large menu lists counts and sample addresses. "
                 "Select complete unit IDs to keep and write a local working_note; "
                 "a restore_unit_refs entry is {checkpoint_ref: restore_checkpoint, unit_id, raw_sha256}. Earlier notes "
                 "stay unless replace_note_ids names them (notes lists every note in view by note_id, tokens and when "
                 "it was written; capsule rows add authorship and first_line). cached_prefix is the provider's count of "
                 "the observed send's input and cache read and, by host estimate, the first listed unit that read did "
                 "not hold whole; unknown where this view holds no such counts, its place also where the cached count "
                 "is not known to be a part of the input count, or the two to describe one request. Restored "
                 "sources and host emergency records follow keep_unit_ids; keep_last_n keeps all unnamed capsules. "
                 "view_address selects listed memory forms from this snapshot; a note's restore_view_address restores it whole. Core, governing words, the assignment "
                 "and newer owner/tool messages stay whole."),
    }

    told = {"not_applied": ", ".join(not_applied) + ": inspection lists the view and applies nothing; send them again "
            "with inspect=false."} if not_applied else {}

    rows.extend(native_visible_source_rows(ctx, messages))

    def render(page: list, next_offset, over="") -> str:
        sources = [item for item in page if item["kind"] == "native_visible_source"]
        units = [item for item in page if item["kind"] != "native_visible_source"]
        return json.dumps({**({"limitation": over} if over else {}), **told, **body, "offset": start,
                           "total": len(rows), "units": units,
                           **({"native_visible_sources": sources} if sources else {}),
                           **({"next_offset": next_offset} if next_offset is not None else {})},
                          ensure_ascii=False, separators=(",", ":"))

    page = []
    for index in range(start, len(rows)):
        candidate = [*page, rows[index]]
        if page and len(render(candidate, index + 1)) > limit:
            break
        page = candidate
    end = start + len(page)
    following = end if end < len(rows) else None
    whole = render(page, following)
    if len(whole) <= limit:
        return whole
    # A page over the limit holds one unit (none past the end): the fields every page carries and that unit, and on
    # page one the fields only it carries, each named with its size, largest first, until they cover the overflow.
    why = "the fields every page carries and its one unit" if page else "the fields every page carries"
    once = {key: len(json.dumps({key: value}, ensure_ascii=False, separators=(",", ":"))) - 2
            for key, value in body.items() if key not in _LATER_PAGE_FIELDS}
    if once:
        named, covered = [], 0
        for key, size in sorted(once.items(), key=lambda item: (-item[1], item[0])):
            if covered >= len(whole) - limit:
                break
            named.append(f"{key} {size:,}")
            covered += size
        rest = f", and {len(once) - len(named)} more" if len(named) < len(once) else ""
        why = (f"the fields only page one carries take {sum(once.values()):,} of it ({', '.join(named)}{rest}); the "
               f"rest, {why}, takes {len(whole) - sum(once.values()):,}.")
    else:
        why += " are longer than a page."
    return render(page, following, f"This page runs over this tool's {limit:,}-character page ({len(whole):,}): {why}"
                  + (" Continue at next_offset." if following is not None else
                     " It holds every remaining unit; there is no next page."))


_UNSET = object()


def _compact_context(ctx, keep_last_n: object = _UNSET, *, inspect: bool = False, offset: int = 0,
                     expected_view_revision: str = "", working_note: str | None = None,
                     keep_unit_ids: List[str] | None = None, replace_note_ids: List[str] | None = None,
                     restore_unit_refs: List[dict] | None = None,
                     schema_names: List[str] | None = None, review_transfers: List[dict] | None = None,
                     review_notes: List[dict] | None = None, view_address: List[str] | None = None,
                     fold_last_n: int | None = None, **kwargs) -> str:
    """Inspect or queue a replacement through the existing context materializer.

    The authored view (inspect / working_note / restore) addresses the dialogue scope:
    complete tool units, capsules, the actor's own completed replies and host prose rows,
    all under the same positional, hash-bound unit ids. Rows carrying the owner's typed
    words are listed but never eligible. Earlier notes leave only when ``replace_note_ids``
    names them; host source views and emergency records follow ``keep_unit_ids``.
    ``keep_last_n`` keeps every unnamed capsule; ``fold_last_n`` folds from its N-th most recent tool
    unit (model turn) onward, needs a non-blank note and is refused above the turns there are. Without
    an explicit non-empty ``keep_unit_ids`` list the rows that stand (``standing_rows``) stay; a
    replaced note releases the rows it owns and no other note's. No call the model sent is rewritten.
    Standalone restoration keeps current units/schemas and authors no note. A count-only request (no
    note, no restore) is refused: no helper writes the note.
    """
    from ouroboros.context_compaction import context_units, unit_kind
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    if inspect:
        observed = _producing_view(ctx)
        if not isinstance(observed, dict):
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE",
                text="Context view unavailable: this actor has no recorded model-send observation yet."))
        ctx._inspected_context_view = observed
        carried = (("working_note", working_note), ("keep_last_n", None if keep_last_n is _UNSET else keep_last_n),
                   ("keep_unit_ids", keep_unit_ids), ("replace_note_ids", replace_note_ids),
                   ("restore_unit_refs", restore_unit_refs), ("schema_names", schema_names),
                   ("review_transfers", review_transfers), ("review_notes", review_notes),
                   ("view_address", view_address), ("fold_last_n", fold_last_n),
                   ("expected_view_revision", expected_view_revision or None))  # it lists the producing send's view
        return _inspect(ctx, observed, offset=offset, not_applied=[name for name, value in carried if value is not None])
    if keep_last_n is None:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "keep_last_n is a whole number from 0 to 20 (0 folds all eligible non-standing tool units). "
            "Current context is unchanged.")))
    if keep_last_n is _UNSET:
        keep_last_n = None
    if working_note is None and restore_unit_refs:
        if (any(value is not None for value in (keep_last_n, keep_unit_ids, replace_note_ids, schema_names, fold_last_n))
                or review_transfers or review_notes):
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                text="Standalone restore_unit_refs keeps current units, schemas and review accounts. "
                     "Omit other selectors, or supply working_note to combine restoration with an authored view."))
        working_note = ""
    has_note_or_restore = working_note is not None  # before mode:max can supply its own empty placeholder
    if working_note is None and view_address:
        working_note = ""
    if working_note is None or fold_last_n is not None and not (isinstance(working_note, str) and working_note.strip()):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=_NOTE_REQUIRED))
    # This invocation is a response to the actor's recorded physical send.
    # The host already owns that causal binding; echoing its hash is only
    # needed when the actor explicitly selects an earlier inspected view.
    observed = getattr(ctx, "_inspected_context_view", None) if expected_view_revision else _producing_view(ctx)
    if expected_view_revision and (not isinstance(observed, dict) or observed.get("revision") != expected_view_revision):
        last = getattr(ctx, "_last_context_observation", None)
        if isinstance(last, dict) and last.get("revision") == expected_view_revision:
            observed = last
    if not isinstance(observed, dict) or expected_view_revision and observed.get("revision") != expected_view_revision:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text="Context view mismatch: call compact_context(inspect=true) and use its view_revision (a receipt's view:... id "
                 "names a note, for replace_note_ids). Current context is unchanged."))
    if (not isinstance(working_note, str)
            or any(values is not None and (not isinstance(values, list)
                   or not all(isinstance(v, str) and v for v in values))
                   for values in (keep_unit_ids, replace_note_ids, schema_names, view_address))
            or review_notes is not None and not isinstance(review_notes, list)
            or review_transfers is not None and not isinstance(review_transfers, list)
            or restore_unit_refs is not None and (not isinstance(restore_unit_refs, list)
                or not all(isinstance(ref, dict) for ref in restore_unit_refs))):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text="Invalid context view request: use a prose working_note, arrays of exact unit/schema names and checkpoint reference objects."))
    forms, wish, reply, max_declined = _ask_max(ctx, observed, view_address, has_note_or_restore=has_note_or_restore,
        alone=not (working_note.strip() or restore_unit_refs or review_transfers or review_notes) and all(
            value is None for value in (keep_last_n, keep_unit_ids, replace_note_ids, schema_names, fold_last_n)))
    if reply is not None:
        return reply
    from ouroboros.review_history_view import resolve_observed_review_notes
    review_notes = resolve_observed_review_notes(review_notes or [], observed)
    named = list(replace_note_ids or ())
    if named or any(unit_id.startswith("view:") for unit_id in keep_unit_ids or ()):
        # Each note by inspect's unit id and by the name it keeps (``note_name``); a copy restored beside it is a source
        # view, whatever its record holds: the name stays the note's.
        own = {unit.unit_id: _note_meta(observed["messages"][unit.start]) or {}
               for unit in context_units(observed["messages"], scope="dialogue")
               if unit_kind(observed["messages"], unit) == "capsule"}
        notes = {**{note_name(meta, unit_id): unit_id for unit_id, meta in own.items() if meta.get("retention") != "source_view"},
                 **{key: key for key in own}}
        unknown = [unit_id for unit_id in named if unit_id not in notes]
        named = list(dict.fromkeys(notes.get(unit_id, unit_id) for unit_id in named))
        keep_unit_ids = None if keep_unit_ids is None else [notes.get(unit_id, unit_id) for unit_id in keep_unit_ids]
        conflict = sorted(set(named) & set(keep_unit_ids or ()))
        if conflict or unknown:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
                f"keep_unit_ids and replace_note_ids both name {conflict}: a note is either kept or replaced."
                if conflict else f"replace_note_ids names earlier notes of the observed view (inspect kind capsule); "
                f"these are not: {unknown}.") + " Current context is unchanged."))
    if keep_last_n is not None and keep_unit_ids is not None and fold_last_n is None:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "keep_last_n and keep_unit_ids both say what stays raw (keep_unit_ids=[] names no step); use one. "
            "Current context is unchanged.")))
    if fold_last_n is not None and (isinstance(fold_last_n, bool) or not isinstance(fold_last_n, int)
                                    or fold_last_n < 1 or keep_unit_ids is not None or keep_last_n is not None):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "fold_last_n is a whole number of at least 1." if keep_unit_ids is None and keep_last_n is None else
            f"fold_last_n and {'keep_unit_ids' if keep_unit_ids is not None else 'keep_last_n'} both select: "
            "fold_last_n folds the newest tool units, the others name what stays raw; use one.")
            + " Current context is unchanged."))
    if keep_last_n is not None and (isinstance(keep_last_n, bool) or not isinstance(keep_last_n, int)
                                    or keep_last_n < 0 or keep_last_n > 20):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "keep_last_n is a whole number from 0 to 20 (0 folds all eligible non-standing tool units). "
            "Current context is unchanged.")))
    rows, literal = observed["messages"], bool(keep_unit_ids)  # an explicit non-empty list is the mind's whole choice
    units = context_units(rows, scope="dialogue")
    whole, named_at = standing_rows(rows), {unit.start for unit in units if unit.unit_id in named}
    standing = {i: owner for i, owner in whole.items() if owner not in named_at}  # a replaced note releases its own
    stand = _standing_unit_ids(units, standing, named)
    required = ()
    if fold_last_n is not None:
        # The newest N completed tool units (model turns) that do not stand fold, with everything from the first of
        # them onward (prose and host rows between and after them; owner words and notes stay as always). More than
        # there are is refused with what there is (``fold_count_refusal``), never clamped.
        tool_units = foldable_tool_units(rows, units, stand)
        if not tool_units:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
                "fold_last_n found no completed tool unit to fold in the observed view. Current context is unchanged.")))
        if fold_last_n > len(tool_units):
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                text=fold_count_refusal(rows, tool_units, fold_last_n, observed.get("exposed_units"))))
        selected = tool_units[-fold_last_n:]
        required = tuple(unit.unit_id for unit in selected)
        anchor = selected[0].start
        keep_unit_ids = [unit.unit_id for unit in units if unit.unit_id not in named and unit.start < anchor]
    elif keep_unit_ids is None and keep_last_n is not None:
        # keep_last_n counts completed tool units; everything from the N-th most recent
        # tool unit onward (prose rows between and after them included) stays raw. Earlier
        # capsules (notes and host sources) stay wherever they sit unless named.
        # keep_last_n == 0 keeps no recent tool units raw (anchor = len(rows)).
        if keep_last_n == 0:
            anchor = len(rows)
        else:
            tool_units = [unit for unit in units if unit_kind(rows, unit) == "tool"]
            anchor = tool_units[-keep_last_n].start if len(tool_units) >= keep_last_n else 0
        keep_unit_ids = [unit.unit_id for unit in units if unit.unit_id not in named
                         and (unit.start >= anchor or unit_kind(rows, unit) == "capsule")]
    elif keep_unit_ids is None and named:
        # Omitted selectors keep everything, except the own rows of a note this one replaces.
        released = set(whole) - set(standing)
        keep_unit_ids = [unit.unit_id for unit in units if unit.unit_id not in named
                         and not any(i in released for i in range(unit.start, unit.end + 1))]
        keep_unit_ids = None if len(keep_unit_ids) + len(named) == len(units) else keep_unit_ids
    if keep_unit_ids is not None and not literal:
        keep_unit_ids = [*keep_unit_ids, *(unit_id for unit_id in stand if unit_id not in keep_unit_ids)]
    if forms:  # after every refusal above, so a refused request leaves the memory forms as they were too
        from ouroboros.memory_floor import select_view
        from ouroboros.section_floor import shown_core
        try:
            plan, mode = getattr(ctx, "context_fit_plan", None), getattr(ctx, "active_context_mode", "") or "max"
            if plan is None or observed.get("memory_core_sha256") != shown_core(plan, mode):
                raise ValueError("memory snapshot changed; inspect the current view")
            select_view(plan, mode, forms, owner_note=bool(working_note.strip()))
        except ValueError as exc:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=str(exc)))
    from ouroboros.utils import utc_now_iso

    queued = getattr(ctx, "_pending_compaction", None)
    # A standalone ask can join the first fold. Once attached, it belongs to that fold, not its replacement.
    if wish is None and not max_declined:
        wish = getattr(ctx, "_max_wish", None)
    ctx._max_wish = None
    ctx._pending_compaction = {
        "observed": observed,  # half a surrogate pair a model escaped in its note: a view that holds it cannot encode
        "working_note": working_note.encode("utf-8", "backslashreplace").decode("utf-8"),
        "review_transfers": list(review_transfers or []),
        "review_notes": list(review_notes or []),
        "view_address": tuple(forms),
        "expected_view_revision": observed["revision"],
        "keep_unit_ids": None if keep_unit_ids is None else tuple(keep_unit_ids),
        "replace_note_ids": tuple(named),
        "required_exposed_unit_ids": required,
        "restore_unit_refs": tuple(restore_unit_refs or ()),
        "schema_names": None if schema_names is None else tuple(schema_names),
        # When the mind wrote its note: the boundary that applies it may come later (a pause keeps it queued).
        "written_at": utc_now_iso(timespec="seconds"),
        **({"max_return": wish} if wish is not None else {}),  # stands only if this fold applies (``settle_max_ask``)
    }
    if max_declined:
        return f"{_REQUESTED} {MAX_RETURN} declined: {max_declined}."
    if wish is not None:
        return _REQUESTED + _MAX_ASKED.format(" with it, only if it applies")
    if isinstance(queued, dict) and queued.get("max_return") is not None:
        return _REQUESTED + " This replaces the queued fold without its Max ask."
    if (keep_unit_ids is None and not named and not forms and not restore_unit_refs
            and schema_names is None and not review_notes and not review_transfers and working_note):
        return (f"{_REQUESTED} Note-only call: no selector (keep_last_n, fold_last_n, or keep_unit_ids) was given, "
                "so no older tool units will be folded. Pass keep_last_n=N (e.g. keep_last_n=4) to fold older units.")
    return _REQUESTED


def get_tools() -> List[ToolEntry]:
    return [
        ToolEntry(
            name="compact_context",
            schema={
                "name": "compact_context",
                "description": (
                    "Puts a note of mine in place of finished steps to make room: compact_context(working_note=..., "
                    "keep_last_n=N) keeps my newest N tool turns and folds what can fold before them. Without "
                    "keep_last_n, fold_last_n or keep_unit_ids no step folds and the note just stays. No helper "
                    "summarizes for me. The assignment, my human's words with what they cite and messages I sent them "
                    "stay whole; so do my earlier notes until replace_note_ids names them. Raw evidence remains "
                    "retrievable: it is saved first. My next request is read without cache from the earliest change "
                    "on and loses my signed reasoning after it."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "working_note": {"type": "string", "description": (
                            "My account of what leaves the view, kept there as my own note; no card or chat shows it "
                            "as my words. A future reader, my later self, has it without its sources: situation and "
                            "purpose, who decided what and its status within those sources, scope, changes, "
                            "corrections, open work, inference and gaps labelled; I invent no detail. Within its "
                            "scope a later grant or cancellation replaces the earlier word, an old ban included; "
                            "unaffected branches stay as they were; a proposal is no approval.")},
                        "keep_last_n": {"type": "integer", "description": (
                            "My newest N tool turns stay, 0 to 20; 0 folds all that can fold. A turn is one reply of "
                            "mine with all its calls and results. Notes and restored sources stay.")},
                        "fold_last_n": {"type": "integer", "minimum": 1, "description": (
                            "The reverse: my newest N foldable tool turns fold with all after the first; the older "
                            "part and its cache stay, replaced notes aside. Not with keep_last_n or keep_unit_ids.")},
                        "keep_unit_ids": {"type": "array", "items": {"type": "string"}, "description": (
                            "Besides my notes only these parts stay, by unit_id from inspect; every other that can "
                            "fold does, restored sources too.")},
                        "replace_note_ids": {"type": "array", "items": {"type": "string"}, "description": (
                            "Earlier notes (their fold calls may go too) or restored sources this note now covers and "
                            "replaces, keeping their addresses; by receipt id (view:...) or inspect unit_id.")},
                        "restore_unit_refs": {"type": "array", "items": {"type": "object", "properties": {
                            "checkpoint_ref": {"type": "object"}, "unit_id": {"type": "string"}, "raw_sha256": {"type": "string"}},
                            "required": ["checkpoint_ref", "unit_id", "raw_sha256"]}, "description": (
                            "Folded parts to show again as text; nothing runs again. checkpoint_ref: "
                            "restore_checkpoint from an earlier inspect, or in the file receipt_source names. "
                            "Alone it needs no note.")},
                        "inspect": {"type": "boolean", "description": (
                            "Only list my view: its parts with unit_id, size and whether they can fold, my notes, my "
                            "memory by room and its forms.")},
                        "offset": {"type": "integer", "minimum": 0, "description": (
                            "With inspect: the first row to list.")},
                        "expected_view_revision": {"type": "string", "description": (
                            "The view_revision this choice is about; omitted: this call's own view.")},
                        "view_address": {"type": "array", "items": {"type": "string"}, "description": (
                            "Forms of my resident memory that inspect lists: a part in its short form, a note whole "
                            "again, or mode:max, my human's Max after the window chose Low.")},
                        "schema_names": {"type": "array", "items": {"type": "string"}, "description": (
                            "Nano: tools whose schemas stay beside the standing ones; grants nothing.")},
                        "review_notes": {"type": "array", "items": {"type": "object", "properties": {
                            "bound_decision": {"anyOf": [{"type": "object"}, {"type": "string"}]},
                            "bound_decisions": {"type": "array", "items": {"anyOf": [{"type": "object"}, {"type": "string"}]}},
                            "remark": {"type": "string"}, "reason": {"type": "string"}},
                            "required": ["remark", "reason"], "additionalProperties": False}, "description": (
                            "With working_note: short accounts of review decisions inspect lists, by its rule.")},
                        "review_transfers": {"type": "array", "items": {"type": "object", "properties": {
                            "source": {"type": "object"}, "operative_spec_sha256": {"type": "string"},
                            "decision_ids": {"type": "array", "items": {"type": "string"}}},
                            "required": ["source", "operative_spec_sha256", "decision_ids"]}, "description": (
                            "With working_note: an earlier plan's attachments, by the rule inspect gives.")},
                    },
                    "required": [],
                },
            },
            handler=_compact_context,
            timeout_sec=15,
        ),
    ]
