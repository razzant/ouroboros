"""Source-addressed first-show delivery of tool results.

One completed call batch is projected as ONE candidate against the measured
context frame its caller supplies (``fit_candidate(messages, schemas)`` returns
the existing Main measurement fields: ``estimated_input_tokens``,
``response_reserve_tokens``, ``target_total_tokens``, ``capacity_total_tokens``,
``measurement_basis``, ``measurement_density``). Typed facts and source addresses
are priced before the bodies share one physical allowance derived from the
measurement, never from a tool's name or a path. A body the frame cannot hold
is shown head+tail with exact character ranges over the same text basis
``read_file`` pages (universal newlines), so the omitted middle is one bounded
read away without rerunning the tool. A whole delivery is byte-identical to
what the tool produced.

Two policies share the machinery:

``accepted_prefix``
    The consolidator's existing contract: the callback's ``accepted`` verdict
    drives a prefix search and the view is ``[Tool result source view]``.

``measured_frame``
    Unasked bodies share the measured eighth. Chosen bodies arrive as asked,
    even beside a crowded transcript: Main's pre-send recovery narrows memory
    and host material first. Only a chosen body exceeding usable input by itself
    may be cut here. A resulting non-fitting candidate is named for recovery,
    never mistaken for an accepted provider request. Once the batch settles, an
    unasked page of a successful file read (its producer's typed ``read_view``)
    that the eighth cut may take the room a known window still holds beside
    every settled form and the rows the caller's next send adds (priced by the
    measurement's ``send_tail``). Any other unasked body of a crowded batch leaves those rows their room too, where a cut
    can make it. A caller or route that prices none keeps the eighth. A host-store read, a read of an exact source still
    awaited or an inline terminal keeps the batch on its original share and envelopes: a larger minimum could credit that
    answer or source as read before a send. Other cut file pages warn up front.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import pathlib
from functools import partial
from typing import Any, Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from ouroboros.tool_capabilities import PAGEABLE_TOOL_RESULTS, requested_call_view
from ouroboros.tool_call_log import batch_member_not_started

log = logging.getLogger(__name__)

FitCandidate = Callable[[list, list], Mapping[str, Any]]

RESULT_VIEW_BASIS = "unicode_text_universal_newlines"
RESULT_VIEW_MARKER = "RESULT_VIEW_JSON="
FULL_SOURCE_MARKER = "FULL_RESULT_SOURCE_JSON="
FULL_SOURCE_UNAVAILABLE = "FULL_RESULT_SOURCE_UNAVAILABLE=true"
SOURCE_UNAVAILABLE_NOTE = "Do not treat this partial result as complete; exact source persistence failed."
RECOVER_PAGEABLE = "Read the exact source above, or request another range using this tool's declared parameters."
RECOVER_OTHER = "Do not rerun this tool to recover omitted output. Read the exact source above."
# The first line of a cut file page, above its producer's header (which still names every line the read covered).
PAGE_CUT_NOTICE = ("[Partial view: not all of this read is shown here; character positions below refer to its exact "
                   "saved copy, not to the file")
PAGE_CUT_UNSAVED = "[Partial view: not all of this read is shown here, and no exact copy of it was saved.]"

# Re-measurements of the complete candidate after the first allocation. Each one
# shrinks the bodies over their bound by the measured overshoot; the last resort
# is their minimum view (status ``minimum_view_unfit`` when the window is still over).
_MAX_REMEASURES = 4


def reader_text(text: Any) -> str:
    """The text basis every range here addresses: what ``read_file`` pages."""
    return str(text).replace("\r\n", "\n").replace("\r", "\n")


def persist_result_source(
    drive_root: pathlib.Path | str, task_id: str, source_id: str, text: Any,
) -> Dict[str, Any]:
    """Write-once exact source for one result, verified by an exact read-back.

    ``{}`` when the source cannot be persisted or read back: the caller then
    discloses the gap and claims no readability.
    """
    from ouroboros.artifacts import persist_exact_text_source

    _, ref, issue = persist_exact_text_source(
        pathlib.Path(drive_root), str(task_id), source_id=str(source_id), text=str(text),
    )
    if issue or not ref:
        log.warning("Tool result source not persisted for %s: %s", source_id, (issue or {}).get("reason"))
        return {}
    return ref


def compact_verification(fact: Any) -> Dict[str, Any]:
    """A check's recorded criterion verdict, compact: pass/fail, kind, match mode, the
    evaluated match or typed reason it is unconfirmed, and the claim it supports (#1585)."""
    if not isinstance(fact, Mapping):
        return {}
    return {**{key: fact[key] for key in ("status", "contract_kind", "expected_match", "matched", "comparison_cause",
                                         "criterion_id", "criterion_source") if key in fact},
            **({"check_unconfirmed": True} if fact.get("check_unconfirmed") is True else {})}


def typed_result_facts(row: Mapping[str, Any], *, whole: bool = False) -> Dict[str, Any]:
    """Status, code, process facts and any check verdict the producer published; nothing read from the text. The
    producer's lead fact (``chronicle_lead.LEAD_FACT``) is kept only for a ``whole`` delivery of its reply."""
    from ouroboros.chronicle_lead import LEAD_FACT
    from ouroboros.tools.process_facts import PROCESS_FACT_KEYS

    meta = row.get("result_meta") if isinstance(row.get("result_meta"), Mapping) else {}
    typed = row.get("tool_result")
    facts: Dict[str, Any] = {"is_error": row.get("is_error") if isinstance(row.get("is_error"), bool) else None}
    if batch_member_not_started(row):
        facts["is_error"] = False
    status = getattr(typed, "status", None) or meta.get("tool_result_status") or meta.get("status")
    code = getattr(typed, "code", None) or meta.get("tool_result_code")
    if status:
        facts["status"] = str(status)
    if code:
        facts["code"] = str(code)
    facts.update({key: meta[key] for key in ("control_reason", "invocation_not_started") if key in meta})
    facts.update({key: meta[key] for key in PROCESS_FACT_KEYS if key in meta})
    if verification := compact_verification(meta.get("verification")):
        facts["verification"] = verification
    if whole and LEAD_FACT in (getattr(typed, "meta", None) or {}):
        facts[LEAD_FACT] = typed.meta[LEAD_FACT]
    return facts


class DeliveryNote(NamedTuple):
    """The host's note for one call: ``retained`` keeps the call's clean producer text beside it (a mark the mind
    tied to an action), ``contact`` rides alone (the own-body read line: the file read is its own exact source).
    ``awaited`` is told to nobody: this read may be credited once delivered (``_may_grow``)."""
    retained: str = ""
    contact: str = ""
    awaited: bool = False


def delivery_notes(ctx: Any, results: Sequence[Mapping[str, Any]]) -> list:
    """The host's note for each call of a batch (``DeliveryNote``, empty where it has none): what trails the mind's
    view of the result and never enters the producer's text. A mark the mind tied to an action, met (or that tool's
    schema opened) first in the task (``mark_anchors``); and for a read of a source file of Ouroboros's own body,
    one line naming its owning manual (``body_candidate.read_contact``, BIBLE P1), decided by where the read
    physically resolved (its ``read_view``), so a foreign project's file of the same name gets none. That line
    keeps no state: it follows every such read again. The batch also settles whether this work's closed roads were delivered
    (``body_candidate.settle_entry``), and marks a read of an exact source a hold or a wake still waits to be read
    whole (``delegate_output.reads_awaited_source``); a host store's own root needs no such mark."""
    from ouroboros.body_candidate import read_contact, settle_entry
    from ouroboros.delegate_output import reads_awaited_source
    from ouroboros.mark_anchors import anchored_note

    if ctx is not None:  # the closed roads count as said once only when a returned result carries them
        settle_entry(ctx, (str(row.get("result") or "") for row in results if not batch_member_not_started(row)))
    notes = []
    for row in results:
        if batch_member_not_started(row):
            notes.append(DeliveryNote())
            continue  # a placeholder must not consume a one-time mark on the action
        view, call = (getattr(row.get("tool_result"), "meta", None) or {}).get("read_view") or {}, row.get("tool_call_id")
        notes.append(DeliveryNote(anchored_note(ctx, row["fn_name"], row.get("tool_args") or {}, call), read_contact(
            ctx, view["target"]) if ctx is not None and row["fn_name"] == "read_file" and view.get("target") else "",
            view.get("opened_root") not in _HOST_STORE_ROOTS and reads_awaited_source(ctx, view)))
    return notes


def prepare_producer_sources(results: Sequence[Mapping[str, Any]], drive_root: Any, task_id: str,
                             notes: Sequence[Any] = ()) -> list:
    """Retain clean producer text before measuring its model-visible locator.

    A row the host notes only at delivery (``notes``, aligned with ``results``: a ``DeliveryNote`` or a plain
    retained note) keeps the note as ``delivery_note``; a retained note also keeps the row's own result as that
    clean text. An own-body read line alone persists no second copy of what was read. A read marked ``awaited``
    is stamped ``awaited_source``.
    """
    rows = [dict(row) for row in results]
    for index, row in enumerate(rows):
        producer_text = getattr(row.get("tool_result"), "producer_text", None)
        note = notes[index] if index < len(notes) else ""
        retained, contact, awaited = DeliveryNote(note) if isinstance(note, str) else note
        if shown := "\n\n".join(part for part in (retained, contact) if part):
            row["delivery_note"] = shown
        if awaited:
            row["awaited_source"] = True
        if producer_text is not None or retained:
            clean = row["result"] if producer_text is None else producer_text
            row["producer_source_ref"] = (persist_result_source(drive_root, task_id,
                str(row["tool_call_id"]) + ".producer", clean) if drive_root is not None else {})
    return rows


def with_delivery_note(row: Mapping[str, Any], text: str) -> str:
    """What the mind is shown: ``text`` with the row's delivery note trailing it. Measurement
    and the transcript use this; the host readers of a result keep ``text``."""
    note = row.get("delivery_note")
    return f"{text}\n\n{note}" if note else text


def with_producer_source(row: Mapping[str, Any], text: str) -> str:
    """The same complete delivery text for measurement and transcript publication."""
    typed = row.get("tool_result")
    if getattr(typed, "producer_text", None) is None:
        return text
    if text != str(row["result"]):  # a cut view: the host notes it lost trail it, one its kept tail still shows does not
        text += "".join(f"\n\n{note}" for note in typed.host_annotations if note not in text)
    ref = row.get("producer_source_ref") or {}
    return text + (
        "\nPRODUCER_RESULT_SOURCE_JSON=" + json.dumps(ref, ensure_ascii=False)
        + "\nUnannotated tool data for programmatic reading; host notes and outcome still apply."
        if ref else
        "\nPRODUCER_RESULT_SOURCE_UNAVAILABLE=true"
        "\nHost notes remain in the result; no clean producer file was retained.")


def _span_text(ranges: Sequence[Sequence[int]]) -> str:
    return " and ".join(f"{start}\u2013{end}" for start, end in ranges) or "nothing"


def render_result_view(
    text: str, *, head_chars: int, tail_chars: int, tool_name: str = "",
    source_ref: Optional[Mapping[str, Any]] = None, facts: Optional[Mapping[str, Any]] = None,
    delivery: Optional[Mapping[str, Any]] = None,
    reader_available: Any = True, page: Optional[bool] = None,
    basis: Optional[Tuple[str, int]] = None,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """Head+tail view of ``text`` with exact ranges, or ``text`` itself.

    Returns ``(delivered, view)``. ``view`` is ``None`` for a whole delivery:
    when the requested head and tail cover the text, or when the view would not
    be smaller than the text (the anti-growth floor). Otherwise ``delivered`` is
    the head, one line naming the omitted range, the tail, then -- outside the
    omitted body -- the typed facts and exact ranges as ``RESULT_VIEW_JSON=``,
    the source address as ``FULL_RESULT_SOURCE_JSON=`` (or the disclosed
    ``FULL_RESULT_SOURCE_UNAVAILABLE=true``) and the recovery sentence. A cut
    ``page`` (a file read; when the caller has no typed result, a ``read_file``
    one) opens with one line saying so, above its producer's header. A callable
    ``reader_available`` decides the two reads independently. ``basis`` reuses the digest and line count
    of this normalized text across sizing trials.
    """
    total = len(text)
    head = max(0, min(int(head_chars or 0), total))
    tail = max(0, min(int(tail_chars or 0), total - head))
    if head + tail >= total:
        return text, None
    omitted = [head, total - tail]
    shown = [[lo, hi] for lo, hi in ([0, head], [total - tail, total]) if lo < hi]
    ref = dict(source_ref) if isinstance(source_ref, Mapping) and source_ref else {}
    cut = start = None
    if ref and callable(reader_available):
        cut, start = reader_available(text, ref, omitted)
        if start:
            ref["read"] = {**ref["read"], "arguments": start}
    elif ref and reader_available:
        cut = omitted_read(text, ref, omitted, lines=basis[1] if basis else None)
        start = ref.get("read")
    if not start:
        ref.pop("read", None)
    view: Dict[str, Any] = {
        "complete_chars": total,
        "complete_sha256": basis[0] if basis else hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "shown_ranges": shown,
        "omitted_ranges": [omitted],
        "range_basis": RESULT_VIEW_BASIS,
        "facts": dict(facts or {}),
    }
    if delivery is not None:
        # Host allocation facts never become producer stdout or producer status.
        view["delivery"] = {**delivery, "source_status": "ready" if ref else "source_unavailable"}
    if cut:
        view["read_omitted"] = {"tool": "read_file", **cut}
    marker = (
        f"\n... (truncated from {total} chars: shown {_span_text(shown)}, "
        f"omitted {omitted[0]}\u2013{omitted[1]}; exact source and facts below)\n"
    )
    lines = [RESULT_VIEW_MARKER + json.dumps(view, ensure_ascii=False, sort_keys=True, separators=(",", ":"))]
    if ref:
        lines.append(FULL_SOURCE_MARKER + json.dumps(ref, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
        if cut or start:
            lines.append(RECOVER_PAGEABLE if tool_name in PAGEABLE_TOOL_RESULTS else RECOVER_OTHER)
        elif callable(reader_available):
            lines.append("The exact source is retained, but no read of this copy could be verified for this task.")
        else:
            lines.append("The exact source is retained, but no reader is loaded in this connection. "
                         + ("Another range is available using this tool's declared parameters."
                            if tool_name in PAGEABLE_TOOL_RESULTS else "Do not rerun this tool to recover omitted output."))
    else:
        lines.extend([FULL_SOURCE_UNAVAILABLE, SOURCE_UNAVAILABLE_NOTE])
    if page is None:  # without the typed result, the file reader's own name stands in
        page = tool_name == "read_file"
    # Part of the view, so the anti-growth floor below and every measurement count it.
    notice = ("" if not page else PAGE_CUT_UNSAVED + "\n" if not ref else PAGE_CUT_NOTICE
              + ("; read_omitted in RESULT_VIEW_JSON reads the omitted part.]\n" if cut else ".]\n"))
    delivered = notice + text[:head] + marker + text[total - tail:] + "\n" + "\n".join(lines)
    if len(delivered) >= total:
        return text, None
    view.update(text_chars=len(delivered), delivered_range=[0, head])
    return delivered, view


def split_allowance(allowance: int, request: Optional[Tuple[Optional[int], Optional[int]]], total: int) -> Tuple[int, int]:
    """Head and tail chars for one result from its allowance and the call's request.

    A head/tail request keeps its proportions when it must shrink; any other
    allocation is split half and half. ``allowance >= total`` means whole.
    """
    allowance = max(0, min(int(allowance), total))
    if allowance >= total:
        return total, 0
    if request and request[0] is not None and request[1] is not None and (request[0] + request[1]) > 0:
        head_want, tail_want = int(request[0]), int(request[1])
        if head_want + tail_want <= allowance:
            return head_want, tail_want
        head = int(round(allowance * head_want / (head_want + tail_want)))
        return head, allowance - head
    head = int(math.ceil(allowance / 2))
    return head, allowance - head


def _water_fill(wants: Dict[int, int], budget: int) -> Dict[int, int]:
    """Equal shares, the smaller wants satisfied first; nothing exceeds its want."""
    out: Dict[int, int] = {}
    pending = sorted(wants.items(), key=lambda item: item[1])
    remaining = max(0, int(budget))
    for position, (index, want) in enumerate(pending):
        share = remaining // (len(pending) - position)
        out[index] = max(0, min(int(want), share))
        remaining -= out[index]
    return out


def _positive(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if int(value) > 0 else None


def _tokens(measurement: Mapping[str, Any]) -> int:
    """The input a batch is sized against: a directly required handbook is the next admission's to charge (owner
    1.11.2026), so every unasked share, target and window room is the one the same view without it gets."""
    return max(0, int(measurement.get("estimated_input_tokens") or 0) - int(measurement.get("required_book_tokens") or 0))


def _body_delta(before: Mapping[str, Any], after: Mapping[str, Any], *,
                density: Optional[float] = None) -> int:
    """Price the body at the kept candidate's rate; a changed witness is not a change to the shared prefix."""
    density = density or after.get("measurement_density")
    before_rate, after_rate = before.get("measurement_density"), after.get("measurement_density")
    if (density and before_rate and (density != before_rate or density != after_rate)
            and before.get("raw_input_tokens") and after.get("raw_input_tokens")):
        return math.ceil(after["raw_input_tokens"] * density) - math.ceil(before["raw_input_tokens"] * density)
    return _tokens(after) - _tokens(before)


def _send_tail(measurement: Dict[str, Any]) -> Optional[int]:
    """The rows the caller's next send adds after this measured candidate (Main: its seal, facts, changed works and clock
    rows), priced once per candidate by the measurement's ``send_tail``; None where the caller or its route prices none."""
    if "send_tail_tokens" not in measurement:
        price = measurement.get("send_tail")
        quote = price() if callable(price) else None
        if quote is None:
            measurement["send_tail_tokens"] = None
            return None
        tail, measurement["send_density"] = quote
        measurement["send_tail_tokens"] = max(0, int(tail))
    return measurement["send_tail_tokens"]


def _marginal(before: Mapping[str, Any], after: Mapping[str, Any]) -> float:
    """What ``after`` adds to ``before``, its added raw input priced at the denser of their two rates: where the
    density steps down as a candidate grows, added text never looks cheaper than it costs."""
    raw = float(after.get("raw_input_tokens") or 0) - float(before.get("raw_input_tokens") or 0)
    rate = max(float(before.get("measurement_density") or 0), float(after.get("measurement_density") or 0))
    return max(float(_tokens(after) - _tokens(before)), raw * rate, 1.0)


def frame_bounds(measurement: Mapping[str, Any]) -> Tuple[Optional[int], int, int]:
    """``(B, R, eighth)`` of one measurement: the smaller known positive of the
    owner target and the route capacity, the reply reserve, and the one
    structural eighth ``ceil(B / RECLAIM_LOW_WATER_DIVISOR)`` (0 when B is unknown)."""
    from ouroboros.context_fit import reclaim_low_water_margin

    target = _positive(measurement.get("target_total_tokens"))
    capacity = _positive(measurement.get("capacity_total_tokens"))
    known = [value for value in (target, capacity) if value]
    reserve = max(0, int(measurement.get("response_reserve_tokens") or 0))
    return (min(known) if known else None), reserve, reclaim_low_water_margin(target, capacity)


def _standin_source_ref(call_id: Any, text: str, *, legacy_batch: bool = False) -> Dict[str, Any]:
    """Price a locator without writing. A host-store batch keeps its old quote, never its trial address."""
    from ouroboros.artifacts import actor_source_reference

    ref = actor_source_reference(category="tool_results", source_id=call_id, data=text.encode("utf-8"), extension="txt")
    if legacy_batch:
        path = f"{ref['path'].rsplit('/', 1)[0]}/{call_id}-{ref['sha256']}.txt"
        ref["path"] = ref["read"]["arguments"]["path"] = path
    return ref


def _typed_page(row: Mapping[str, Any], fact: Mapping[str, Any]) -> bool:
    """A successful file page by its producer's typed ``read_view`` (``core_file_tools._stamp_read_view``); never by
    its text, path or tool name. An admitted ``call_tool`` read is executed as ``read_file`` itself
    (``tool_discovery.resolve_gateway_call``), so its row carries that typed result."""
    meta = getattr(row.get("tool_result"), "meta", None)
    view = meta.get("read_view") if isinstance(meta, Mapping) else None
    return fact.get("status") == "ok" and fact.get("is_error") is not True and isinstance(view, Mapping) and bool(view)


# The roots through which a host reader credits a staged delegated answer as seen once delivered, before any send
# (``delegate_output._acknowledge_staged_output``). A read through one keeps the original batch calculation.
_HOST_STORE_ROOTS = frozenset({"runtime_data", "task_drive", "artifact_store"})


def _may_grow(row: Mapping[str, Any]) -> bool:
    """Whether an unasked typed page may grow past its share: not a read opened through a host store
    (``_HOST_STORE_ROOTS``), nor one of an exact source a hold or a wake still waits to be read whole, whatever root
    opened it (``awaited_source``): ``delegate_output`` may credit either before a send. Any other file is credited
    nowhere, a copy that keeps such a source's name, folders and bytes included."""
    view = (getattr(row.get("tool_result"), "meta", None) or {}).get("read_view") or {}
    return str(view.get("opened_root") or "") not in _HOST_STORE_ROOTS and not row.get("awaited_source")


def _largest_allowance(total: int, fits: Callable[[int], bool]) -> int:
    """The largest allowance in ``0..total`` whose rendered view ``fits`` (a binary search over renders, no
    measurement)."""
    low, high = 0, total
    while low < high:
        middle = (low + high + 1) // 2
        low, high = (middle, high) if fits(middle) else (low, middle - 1)
    return low


def omitted_read(text: str, ref: Mapping[str, Any], omitted: Sequence[int], *, lines: Optional[int] = None) -> Dict[str, Any]:
    """The one ``read_file`` call that returns a cut's omitted span from its saved copy."""
    return {"root": str(ref.get("root") or "artifact_store"), "path": ref.get("path"), "start_line": 1,
            "max_lines": max(1, lines if lines is not None else len(text.splitlines())),
            "start_char": omitted[0], "max_chars": omitted[1] - omitted[0]}


def source_reader(ctx: Any) -> Any:
    """How this actor's own ``read_file`` reads a retained result source back: False where its contract disables
    the tool (``registry_guards._disabled_tools``) or its reader cannot be told, True where no Presence ceiling
    binds it, else ``offered(text, ref, omitted)`` (``_offered_reads``), decided per cut on the
    real saved copy: a cut view names a read only to an actor whose dispatch makes it."""
    try:
        from ouroboros.presence_authority import presence_ceiling_from_context
        from ouroboros.tools.registry_guards import _disabled_tools

        if "read_file" in _disabled_tools(ctx):
            return False
        if presence_ceiling_from_context(ctx) is None:
            return True
    except Exception:
        log.debug("actor's reader unreadable; it is told of none", exc_info=True)
        return False
    return lambda text, ref, omitted: _offered_reads(ctx, text, ref, omitted)


def _offered_reads(ctx: Any, text: str, ref: Mapping[str, Any],
                   omitted: Sequence[int]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Under a Presence ceiling, ``(read_omitted, the source's own read)`` as this task's dispatch runs them on the
    saved copy (``process_facts._offered_read``). Suppress each call that misses its span or its file, independently:
    the omitted part whole; the copy from its start."""
    from ouroboros.artifacts import task_artifact_dir_path, task_id_for_artifacts
    from ouroboros.tools.process_facts import _offered_read

    rows = text.splitlines(keepends=True)
    try:
        target = task_artifact_dir_path(pathlib.Path(ctx.drive_root), task_id_for_artifacts(ctx), create=False) / str(ref["path"])
        # Name the very proposal checked. Dispatch supplies its bindings, including execution-only arguments;
        # copying them into the proposal can change its next binding and the size of the source envelope.
        cut, whole = omitted_read(text, ref, omitted, lines=len(rows)), dict(ref["read"]["arguments"])
        _, _, refused, _ = _offered_read(ctx, cut, target, rows, omitted[1], begin=omitted[0])
        _, _, other, _ = _offered_read(ctx, whole, target, rows, 1, begin=0)
    except Exception:
        log.debug("a retained source's read could not be established; none is named", exc_info=True)
        return None, None
    return (None if refused else cut), (None if other else whole)


def _grow_pages(pages: Mapping[int, Tuple[int, int]], settled: Mapping[str, Any], usable: int,
                attempt: Callable[[Mapping[int, int]], Tuple[Dict[str, Any], int]],
                ) -> Optional[Tuple[Dict[int, int], Dict[str, Any]]]:
    """Grow the cut pages of a settled batch (``pages``: each one's settled and whole rendered length) into the input
    a known window still holds (``usable``) beside every settled form and the rows the caller's next send adds,
    priced on the candidate kept (``_send_tail``). ``attempt(lengths)`` measures the settled batch with each page
    rendered at most that long (whole at its whole length, else a real cut) and counts what that adds. Whole when
    that fits; else a secant from the settled point through the smallest measured overshoot at the denser marginal
    rate (``_marginal``), each aim strictly below that overshoot so no trial repeats, kept only as measured.
    Returns each page's length and the kept measurement, or None to keep the settled batch: no price, no room,
    nothing added, or nothing fits in ``_MAX_REMEASURES``."""
    lengths = {i: whole for i, (_shown, whole) in pages.items()}
    (tried, added), priced, tries = attempt(lengths), True, 0
    tail = _send_tail(tried)
    while tail is not None and added > 0:
        bound = usable - tail
        if _tokens(tried) <= bound:
            if priced:
                return lengths, tried
            tail, priced = _send_tail(tried), True  # the rows are priced on the very candidate kept
            continue
        budget = min(int((bound - _tokens(settled)) * added / _marginal(settled, tried)), added - 1)
        if tries >= _MAX_REMEASURES or budget <= 0:
            return None
        shares = _water_fill({i: whole - shown for i, (shown, whole) in pages.items()}, budget)
        lengths = {i: shown + shares[i] for i, (shown, _whole) in pages.items()}
        (tried, added), priced, tries = attempt(lengths), False, tries + 1
    return None


def _correct_allocation(widths, quote, *, mixed=False):
    """Keep a measured view, giving back only bodies named by the binding constraint."""
    for attempt in range(_MAX_REMEASURES + 2):
        selected, over, spent, shrinking = quote(widths)
        shown = sum(widths[i] for i in shrinking)
        if over <= 0 or shown <= 0 or attempt > _MAX_REMEASURES:
            return selected
        cut = min(shown, int(over * shown / max(spent, 1)) + 1)
        keep = 0.0 if attempt == _MAX_REMEASURES else max(0.0, 1.0 - 1.1 * cut / shown)
        if mixed and attempt == _MAX_REMEASURES - 1:
            # Near a step in density, proportional cuts can converge just above the bound. Try a smaller
            # nonempty view before falling all the way to the locator. Preserve the host-store calculation.
            keep = min(keep, 0.5)
        for i in shrinking:
            widths[i] = int(widths[i] * keep)


def _neighbor_cost(ordinary, contents, floors, fit, empty, measure):
    """Charge ordinary output beside the kept pages at the next send's rate, even if no page needed growth."""
    if all(contents[i] == floors[i] for i in ordinary) or _send_tail(fit) is None:
        return None
    without = [floors[i] if i in ordinary else text for i, text in enumerate(contents)]
    before = empty if without == floors else measure(without)
    return max(0, _body_delta(before, fit, density=fit["send_density"]))


def _price_grown_batch(contents, pages, neighbors, allowance, shape, measure):
    """Hold the page trial fixed; reprice and, if necessary, shrink the ordinary bodies beside it."""
    def candidate(views):
        return [views[i][0] if i in views else text for i, text in enumerate(contents)]

    if not neighbors:
        return pages, measure(candidate(pages)), 0
    empty = measure(candidate({**pages, **{i: shape(i, 0) for i in neighbors}}))

    def quote(widths):
        shown = {**pages, **{i: shape(i, chars) for i, chars in widths.items()}}
        fit = measure(candidate(shown))
        _send_tail(fit)  # host rows may select a different comparable input
        spent = max(0, _body_delta(empty, fit, density=fit.get("send_density")))
        return (shown, fit, spent), spent - allowance, spent, neighbors

    return _correct_allocation(dict(neighbors), quote, mixed=True)


def _probe_page_growth(pages, contents, settled, usable, shape, price):
    """Return the selected allowances, views and prices together; no trial publishes a cut."""
    selected = None

    def attempt(lengths):
        nonlocal selected
        # Near the anti-growth floor a cut can turn whole. Size real cuts by their rendered length.
        picked = {i: most if most >= pages[i][1] else _largest_allowance(
            pages[i][1], lambda chars: len(shape(i, chars)[0]) <= most) for i, most in lengths.items()}
        projected = {i: shape(i, chars) for i, chars in picked.items()}
        shown, fit, cost = price(projected)
        selected = picked, shown, fit, cost
        return fit, sum(len(view[0]) - len(contents[i]) for i, view in projected.items())

    return selected if _grow_pages(pages, settled, usable, attempt) is not None else None


def project_tool_result_batch(
    results: List[Dict[str, Any]], messages: List[Dict[str, Any]], tool_schemas: list,
    *, drive_root: pathlib.Path, task_id: str, fit_candidate: FitCandidate,
    policy: str = "accepted_prefix", as_message: Optional[Callable[[Mapping[str, Any], str], Dict[str, Any]]] = None,
    reader_available: Any = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Construct a fitting multi-result view, retaining exact sources before cuts.

    The caller supplies one completed call batch (rows with ``tool_call_id`` and
    ``result``; ``fn_name``, ``tool_args``, ``tool_result``, ``result_meta`` and
    ``is_error`` inform the measured policy) and its actual prospective send
    measurement. No result is appended to the live transcript here; source
    persistence, projection and callback failures never imply a full read.
    Returns copies of the rows (the row dict and its ``result_meta`` are the
    only things this projection writes; a typed ``tool_result`` is shared, not
    copied) with ``result`` replaced by the delivered text and, for a partial
    row, ``result_partial``, ``result_source_ref``, ``result_source_status`` and
    ``result_source_view``; plus a receipt whose ``status`` is ``complete``,
    ``projected``, ``minimum_view_unfit`` or (the measured policy only)
    ``capacity_unknown``. ``as_message`` renders the message the caller will actually append (a
    host notice rather than a tool response), so the measured candidate is that request itself.
    ``reader_available`` (``source_reader``): whether, or for each cut how, the actor reads a retained
    source back; a measured view names only that read.
    """
    rows = [{**row, **({"result_meta": dict(row["result_meta"])} if isinstance(row.get("result_meta"), dict) else {})}
            for row in results]
    full = [str(row["result"]) for row in rows]
    render = as_message or (lambda row, text: {"role": "tool", "tool_call_id": row["tool_call_id"], "content": text})

    pending = sum(not batch_member_not_started(row) for row in rows)

    def measure(contents: Sequence[str]) -> Dict[str, Any]:
        # A fresh list over the live message dicts: the callback measures and
        # must not mutate (``measure_main_fit`` only serializes its inputs).
        candidate = [*messages, *(render(row, text) for row, text in zip(rows, contents))]
        fit = dict(fit_candidate(candidate, list(tool_schemas or [])))
        if callable(price := fit.get("send_tail")):
            fit["send_tail"] = partial(price, pending)  # calls not yet appended to the trace, not placeholders
        return fit

    if policy == "measured_frame":
        return _measured_frame(rows, full, measure, drive_root=drive_root, task_id=task_id,
                               reader_available=reader_available)
    if policy != "accepted_prefix":
        raise ValueError(f"unknown tool result delivery policy: {policy!r}")
    return _accepted_prefix(rows, full, measure, drive_root=drive_root, task_id=task_id)


def _mark_partial(row: Dict[str, Any], source: Dict[str, Any], view: Dict[str, Any]) -> None:
    status = "ready" if source else "source_unavailable"
    row.update(result_partial=True, result_source_ref=source, result_source_status=status,
               result_source_view={"source_ref": source, "source_status": status, **view})
    if isinstance(row.get("result_meta"), dict) and "knowledge_source_complete" in row["result_meta"]:
        row["result_meta"]["knowledge_source_complete"] = False


def _accepted_prefix(
    rows: List[Dict[str, Any]], full: List[str], measure: Callable[[Sequence[str]], Dict[str, Any]],
    *, drive_root: pathlib.Path, task_id: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """The consolidator's contract: the callback's ``accepted`` verdict drives a prefix search."""
    initial = measure(full)
    if initial.get("accepted") is True:
        return rows, {"status": "complete", "fit": initial}
    sources = [persist_result_source(drive_root, task_id, row["tool_call_id"], text) for row, text in zip(rows, full)]
    shown = [0] * len(rows)

    def render(index: int) -> str:
        text, source, count = full[index], sources[index], shown[index]
        info = {"source_ref": source, "source_status": "ready" if source else "source_unavailable",
                "complete_chars": len(text), "complete_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "requested_range": [0, len(text)], "delivered_range": [0, count], "text_chars": count,
                "text_sha256": hashlib.sha256(text[:count].encode("utf-8")).hexdigest()}
        rows[index]["result"] = text[:count] + "\n[Tool result source view]\n" + json.dumps(info, ensure_ascii=False, separators=(",", ":"))
        _mark_partial(rows[index], source, info)
        rows[index]["result_partial"] = count < len(text)
        return rows[index]["result"]

    # Reserve every call's result envelope and source locator before allocating
    # body text. A later result can never disappear because an earlier one grew.
    contents = [render(index) for index in range(len(rows))]
    minimum = measure(contents)
    if minimum.get("accepted") is not True:
        return rows, {"status": "minimum_view_unfit", "fit": minimum}
    for index, text in enumerate(full):
        low, high = 0, len(text)
        while low < high:
            shown[index] = (low + high + 1) // 2
            contents[index] = render(index)
            if measure(contents).get("accepted") is True:
                low = shown[index]
            else:
                high = shown[index] - 1
        shown[index] = low
        contents[index] = render(index)
    final = measure(contents)
    return rows, {"status": "projected" if final.get("accepted") is True else "minimum_view_unfit", "fit": final}


def _chosen_body_costs(measure: Callable[[Sequence[str]], Dict[str, Any]], envelopes: Sequence[str],
                       chosen_contents: Sequence[str], indices: Iterable[int]) -> Dict[int, int]:
    """Price each chosen body beside the same batch with only that body empty."""
    costs = {}
    for i in indices:
        empty = list(envelopes)
        empty[i] = ""
        baseline = measure(empty)
        one = list(empty)
        one[i] = chosen_contents[i]
        costs[i] = max(0, _tokens(measure(one)) - _tokens(baseline))
    return costs


def _measured_frame(
    rows: List[Dict[str, Any]], full: List[str], measure: Callable[[Sequence[str]], Dict[str, Any]],
    *, drive_root: pathlib.Path, task_id: str, reader_available: Any = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Main's first show: one measured batch allowance, requested forms first; then a page the eighth cut may grow
    into the room the settled batch leaves (``_grow_pages``). A per-cut reader (``source_reader``) is decided on the
    real saved copy; a stand-in address sizes with its reads named, never fewer."""

    from ouroboros.delegate_output import inline_terminal_payload

    count = len(rows)
    texts = [reader_text(text) for text in full]
    names = [str(row.get("fn_name") or row.get("tool") or "") for row in rows]
    facts = [typed_result_facts(row) for row in rows]
    # A Safety return arrives whole, as a chosen form: its copy of my human's sources is what the mind compares the
    # call with before any repeat (``safety_records.returned_sources``); only the physical window can cut it.
    requests = [(None, None) if fact.get("code") == "SAFETY_RETURNED" else requested_call_view(name, row.get("tool_args"))
                for name, row, fact in zip(names, rows, facts)]
    reads = {i for i in range(count) if _typed_page(rows[i], facts[i])}
    legacy_batch = (any(not _may_grow(rows[i]) for i in reads)
                    or any(inline_terminal_payload(text) for i, text in enumerate(full) if i not in reads))
    assumed = legacy_batch or callable(reader_available) or reader_available
    pages = set() if legacy_batch else reads
    delta = (lambda before, after: _tokens(after) - _tokens(before)) if legacy_batch else _body_delta

    whole = measure(full)
    boundary, reserve, eighth = frame_bounds(whole)
    target = _positive(whole.get("target_total_tokens"))
    target_input = _positive(whole.get("target_input_tokens"))
    capacity = _positive(whole.get("capacity_total_tokens"))
    limiters = [set() for _ in rows]
    # An unasked page that may grow past its share (``_may_grow``), in a known window whose caller prices its next
    # send: on its stand-in address until the batch settles, so a page shown whole saves no copy.
    can_quote = capacity is not None and callable(whole.get("send_tail"))
    deferred = {i for i in pages if requests[i] is None} if can_quote else set()

    unasked = sum(request is None for request in requests)

    def diagnostic(index: int) -> Dict[str, Any]:
        return {"selection": "automatic" if requests[index] is None else "explicit",
                "limiters": sorted(limiters[index]), "target_tokens": target, "capacity_tokens": capacity,
                "reserve_tokens": reserve, "batch_share_tokens": eighth, "unasked_results": unasked}

    sources: Dict[int, Dict[str, Any]] = {}
    bases = None

    def cut(index, head, tail, source, reader):
        return render_result_view(texts[index], head_chars=head, tail_chars=tail, tool_name=names[index],
                                  source_ref=source, facts=facts[index], delivery=diagnostic(index),
                                  page=index in pages, reader_available=reader, basis=bases[index] if bases is not None else None)

    def retain(index, head, tail, reader):
        if index not in sources:
            # Even with both reads refused, the canonical locator costs more than the failure suffix and any
            # savings on ready status or the page notice. A whole trial stays whole at this width only.
            if cut(index, head, tail, None, reader)[1] is None:
                return full[index], None
            sources[index] = persist_result_source(drive_root, task_id, rows[index]["tool_call_id"], full[index])
        return cut(index, head, tail, sources[index], reader)

    for i, request in enumerate(requests):
        if capacity is None:
            limiters[i].add("capacity_unknown")
        if request is not None and request != (None, None) and sum(request) < len(texts[i]):
            limiters[i].add("explicit_view")
    receipt: Dict[str, Any] = {"fit": whole, "measurements": 1, "boundary_tokens": boundary, "capacity_tokens": capacity,
                               "reserve_tokens": reserve, "results": count, "partial": []}
    if boundary is None:
        # Unknown capacity does not cancel the form the caller explicitly chose.
        # Preserve unrequested/full outputs, and retain exact sources for named views.
        for index, request in enumerate(requests):
            if request is None or request == (None, None):
                continue
            head, tail = split_allowance(sum(request), request, len(texts[index]))
            delivered, view = retain(index, head, tail, reader_available)
            if view is not None:
                rows[index]["result"] = delivered
                _mark_partial(rows[index], sources[index], {**view, "requested": True})
                receipt["partial"].append({"tool_call_id": rows[index]["tool_call_id"],
                    "shown_ranges": view["shown_ranges"], "source_status": rows[index]["result_source_status"]})
        final = measure([row["result"] for row in rows]) if receipt["partial"] else whole
        return rows, {**receipt, "status": "capacity_unknown", "fit": final,
                      "measurements": 2 if receipt["partial"] else 1}

    def form(index: int, chars: int) -> str:  # a body at ``chars``, on its stand-in address
        head, tail = split_allowance(chars, requests[index], len(texts[index]))
        if head + tail >= len(texts[index]):
            return full[index]
        return cut(index, head, tail, standins[index], assumed)[0]

    # Sized as the exact copy ``persist_result_source`` saves of ``full``: a deferred page measures on it until settled.
    standins = [_standin_source_ref(row["tool_call_id"], text, legacy_batch=legacy_batch)
                for row, text in zip(rows, texts if legacy_batch else full)]
    bases = [(ref["sha256"] if legacy_batch or raw == text else hashlib.sha256(text.encode()).hexdigest(),
              len(text.splitlines())) for ref, raw, text in zip(standins, full, texts)]
    # Even a sibling's first-line notice must not increase the minimum used for a staged answer's full credit.
    envelopes = [cut(i, 0, 0, standins[i], assumed)[0] for i in range(count)]
    minimum = measure(envelopes)
    p_min, p_whole = _tokens(minimum), _tokens(whole)
    # Low ignores its input target for fresh outputs; Nano keeps its total-budget target.
    low_input_only = target_input is not None
    room = None if capacity is None else capacity - reserve - p_min  # what requested forms may use
    free = ((min(target_input, capacity - reserve) if capacity is not None else target_input) - p_min
            if low_input_only else boundary - reserve - p_min)
    unsolicited_allowance = ((eighth if room is None else max(0, min(room, eighth)))
                             if low_input_only else max(0, min(free, eighth)))
    body_chars = [max(0, len(text) - len(envelopes[index])) for index, text in enumerate(texts)]
    # What each call asked to see: the whole produced form, or a head+tail view.
    wants = {i: (len(texts[i]) if requests[i] == (None, None) else min(len(texts[i]), requests[i][0] + requests[i][1]))
             for i in range(count) if requests[i] is not None}
    receipt.update(measurements=2, minimum_tokens=p_min, whole_tokens=p_whole, free_tokens=free,
                   requested_room_tokens=room, unsolicited_allowance_tokens=unsolicited_allowance)
    def measure_batch(candidate):
        if candidate == full:
            return whole
        receipt["measurements"] += 1
        return measure(candidate)

    ordinary = {i for i in range(count) if requests[i] is None and i not in pages} if can_quote and pages else set()
    # Where no page may grow, the next send's rows count against the window alone, and only for a batch that takes more
    # than half of its room: a price measures the whole request again and reads several stores.
    taken = delta(minimum, whole) if wants else min(delta(minimum, whole), unsolicited_allowance)
    crowded = (can_quote and not pages and taken > room - taken
               and any(body_chars[i] for i in range(count) if requests[i] is None))
    # Even when no body is removable, the previous messages and the chosen forms still have a send cost.
    price_batch = bool(deferred or ordinary) or crowded
    whole_fits = (room is None or p_whole + reserve <= capacity) and all(wants[i] >= len(texts[i]) for i in wants)
    complete = "complete" if room is not None else "capacity_unknown"
    # A cheap log beside a file says nothing about the cost of the whole send. Both shortcuts share this quote.
    whole_tail = _send_tail(whole) if whole_fits and price_batch else None
    if whole_tail is not None:
        whole_fits = p_whole + reserve + whole_tail <= capacity
        if whole_fits and deferred and not ordinary:
            return rows, {**receipt, "status": complete, "send_tail_tokens": whole_tail}
    if (whole_fits and delta(minimum, whole) <= unsolicited_allowance
            and (low_input_only or p_whole + reserve <= boundary)):
        whole_fits = (_neighbor_cost(ordinary, full, envelopes, whole, minimum, measure_batch) or 0) <= unsolicited_allowance
        if whole_fits:
            return rows, {**receipt, "status": complete}
    # Every chosen form whole beside the minimum unasked envelopes, as ONE request: the
    # measured cost of what the calls chose on THIS transcript, and so of the unasked rest.
    chosen_contents = [form(i, wants[i]) if i in wants else envelopes[i] for i in range(count)]
    chosen = minimum if not wants else whole if chosen_contents == full else measure(chosen_contents)
    p_chosen = _tokens(chosen)
    body_costs = _chosen_body_costs(measure, envelopes, chosen_contents, wants)
    protected = {i for i in wants if capacity is None or body_costs[i] <= capacity - reserve}
    for i in wants.keys() - protected:
        facts[i] = {**facts[i], "cut_reason": "chosen_body_exceeds_usable_input"}
    receipt.update(measurements=receipt["measurements"] + (chosen is not minimum and chosen is not whole) + 2 * len(wants),
                   chosen_tokens=p_chosen, chosen_body_tokens={rows[i]["tool_call_id"]: cost for i, cost in body_costs.items()})
    chosen_chars = sum(max(0, len(chosen_contents[i]) - len(envelopes[i])) for i in wants)
    requested_rate = max(p_chosen - p_min, 1) / max(chosen_chars, 1)
    # Initial estimate of unasked cost: price omitted requested text at its shown
    # rate. Different escaping in that omitted text can skew this estimate; the
    # corrective pass below uses the measured request without unasked bodies.
    shown_rate = (requested_rate if legacy_batch else
                  max(delta(minimum, whole) - delta(chosen, whole), 1) / max(chosen_chars, 1))
    unsolicited_tokens = max(0.0, delta(chosen, whole) - shown_rate * sum(
        len(full[i]) - len(chosen_contents[i]) for i in wants if chosen_contents[i] is not full[i]))
    unsolicited_rate = max(unsolicited_tokens, 1) / max(sum(body_chars[i] for i in range(count) if i not in wants), 1)
    if (whole_fits and unsolicited_tokens <= unsolicited_allowance
            and (low_input_only or not unsolicited_tokens or p_whole + reserve <= boundary)
            and (_neighbor_cost(ordinary, full, envelopes, whole, minimum, measure_batch) or 0) <= unsolicited_allowance):
        return rows, {**receipt, "status": complete}

    # #6596: when even this batch emptied of every unasked body leaves the caller's next send no room, that send is
    # refused whatever is shown here and the pre-send narrowing runs and frees the room. Cutting the unasked bodies
    # to the window that stands now would only lose their text, so they keep it and the receipt names the recovery.
    doom_tail = _send_tail(chosen) if can_quote and price_batch else None
    doomed = doom_tail is not None and p_chosen + reserve + doom_tail > capacity
    allocation = [wants.get(i, 0) if i in protected else 0 for i in range(count)]
    if room is None or p_chosen - p_min <= room:  # unknown window, or every chosen form fits it whole
        allocation = [wants.get(index, 0) for index in range(count)]
        requested_tokens = float(p_chosen - p_min)
    else:  # the window shares out among the chosen forms at their own measured rate
        for index, chars in _water_fill({i: want for i, want in wants.items() if i not in protected},
                int(max(0, room - sum(body_costs[i] for i in protected)) / requested_rate)).items():
            allocation[index] = chars
        requested_tokens = float(room) if low_input_only else sum(allocation[i] for i in wants) * requested_rate
    if doomed:
        for index in range(count):  # the narrowing that follows frees the room, so the text is not cut away now
            if requests[index] is None:
                allocation[index] = len(texts[index])
    else:
        left = ((float("inf") if room is None else room) if low_input_only
                else min(free, float("inf") if room is None else room)) - requested_tokens
        pool = int(max(0.0, min(left, float(unsolicited_allowance))) / unsolicited_rate)
        for index, chars in _water_fill({i: body_chars[i] for i in range(count) if requests[i] is None}, pool).items():
            allocation[index] = chars
    # Explain the bound that actually allocated this batch (Nano keeps target_pressure; Low uses eighth/physical only).
    unasked_bounds = {"unsolicited_share": float(eighth)}
    if target is not None and not low_input_only:
        unasked_bounds["target_pressure"] = target - reserve - p_min - requested_tokens
    if capacity is not None:
        unasked_bounds["physical_pressure"] = capacity - reserve - p_min - requested_tokens
    binding = min(unasked_bounds.values())
    for i, request in enumerate(requests):
        if request is None:
            limiters[i].update(name for name, value in unasked_bounds.items() if value == binding)
        elif allocation[i] < wants[i]:
            limiters[i].add("physical_pressure")

    reader_for_fit = True if legacy_batch else reader_available

    def shape(index: int, allowance: Optional[int] = None):
        head, tail = split_allowance(allocation[index] if allowance is None else allowance,
                                     requests[index], len(texts[index]))
        if head + tail >= len(texts[index]):
            return full[index], None
        if index in deferred:
            delivered, view = cut(index, head, tail, standins[index], assumed)
        else:
            delivered, view = retain(index, head, tail, reader_for_fit)
        return (full[index], None) if view is None else (delivered, view)

    def settle(*, rollback=False):
        """Apply the original share, target and physical bounds to the current renderings."""
        def quote(widths):
            shown = {i: shape(i, widths[i]) for i in range(count)}
            contents = [v[0] for v in shown.values()]
            fit = measure_batch(contents)
            floors = [shape(i, 0)[0] if requests[i] is None else contents[i] for i in range(count)]
            empty = fit if contents == floors else measure_batch(floors)
            body = max(0, delta(empty, fit))
            total = _tokens(fit) + reserve
            physical = total - capacity if capacity is not None else 0
            over = physical if low_input_only or not body else total - boundary
            if (rollback or price_batch and over <= 0 and body <= unsolicited_allowance
                    and not any(shown[i][1] for i in deferred)) and (tail := _send_tail(fit)) is not None:
                if physical + tail > 0 and _tokens(empty) + reserve + (_send_tail(empty) or 0) > capacity:
                    tail = 0  # even emptied, this batch leaves those rows no room: a cut would only lose its text
                physical += tail
                body = max(0, _body_delta(empty, fit, density=fit["send_density"])) if pages else body
                if not rollback:
                    cost = _neighbor_cost(ordinary, contents, floors, fit, empty, measure_batch) or 0
                    if cost > unsolicited_allowance:
                        return (shown, fit, body), cost - unsolicited_allowance, cost, ordinary
            over = max(over, physical, body - unsolicited_allowance)  # a rejected page shares the eighth again
            shrink_chosen = capacity is not None and _tokens(empty) + reserve > capacity
            shrinking = [i for i in range(count) if (shrink_chosen and i not in protected) or requests[i] is None]
            if doomed:  # their room is the narrowing's to free, not a cut's: they are not shrunk here
                shrinking = [i for i in shrinking if requests[i] is not None]
            if over > 0 and any(widths[i] for i in shrinking):
                for i in shrinking:
                    if physical > 0:
                        limiters[i].add("physical_pressure")
                    if requests[i] is None and body > unsolicited_allowance:
                        limiters[i].update(name for name, value in unasked_bounds.items() if value == binding)
                    if requests[i] is None and not low_input_only and body and total > boundary:
                        limiters[i].add("target_pressure" if target == boundary else "physical_pressure")
            spent = _tokens(fit) - p_min if shrink_chosen else body
            return (shown, fit, body), over, spent, shrinking

        selected = _correct_allocation(allocation, quote, mixed=bool(ordinary))
        if (capacity is not None and _tokens(selected[1]) + reserve > capacity
                and not any("minimum_view_unfit" in causes for causes in limiters)
                and _tokens(measure_batch([shape(i, 0)[0] for i in range(count)])) + reserve > capacity):
            for causes in limiters:
                causes.add("minimum_view_unfit")
            return _correct_allocation(allocation, quote)
        return selected

    settled, final, cost = settle()
    if legacy_batch and reader_available is not True:
        # Preserve the historical widths for the entire batch first. Removing unavailable reads can make a
        # view smaller, never entitle a staged answer to more text (or an earlier acknowledgement).
        reader_for_fit = reader_available
        if any(view and shape(i)[0] != text for i, (text, view) in settled.items()):
            settled, final, cost = settle()
    grow = {i: limiters[i] for i in sorted(deferred) if settled[i][1] is not None}
    grown = None
    if grow:
        contents = [v[0] for v in settled.values()]
        price = partial(_price_grown_batch, contents, neighbors={i: allocation[i] for i in ordinary},
                        allowance=unsolicited_allowance, shape=shape, measure=measure_batch)

        if _tokens(final) + reserve <= capacity and all(allocation[i] >= wants[i] for i in wants):
            for i in grow:
                limiters[i] = {"physical_pressure"}
            grown = _probe_page_growth({i: (len(contents[i]), len(full[i])) for i in grow},
                                       contents, final, capacity - reserve, shape, price)
        deferred.clear()
        if grown is not None:
            picked, shown, actual, grown_cost = grown
            saved = {i: shape(i, chars) for i, chars in picked.items()}
            if any(value[0] != shown[i][0] for i, value in saved.items()):
                shown, actual, grown_cost = price(saved)
            else:
                shown.update(saved)
            tail = _send_tail(actual)
            if tail is not None and _tokens(actual) + reserve + tail <= capacity:
                receipt.update(send_tail_tokens=tail, page_growth_tokens=max(0, _body_delta(final, actual)))
                settled.update(shown)
                final, cost = actual, grown_cost
            else:
                grown = None
        if grown is None:
            for i, bounds in grow.items():
                limiters[i] = bounds
            settled, final, cost = settle(rollback=True)
    receipt["unsolicited_body_tokens"] = cost
    for i, (text, view) in settled.items():
        rows[i]["result"] = text
        if view is not None:
            _mark_partial(rows[i], sources[i], {**view, "requested": requests[i] is not None})
            if i in wants and allocation[i] < wants[i]:
                rows[i]["result_source_view"]["cut_reason"] = "chosen_body_exceeds_usable_input"
    return _delivery_receipt(rows, names, texts, receipt, final, target, target_input, grown is not None)


def _delivery_receipt(rows, names, texts, receipt, final, target, target_input, grew):
    """Report the measured request as delivered, including the actual cuts after source retention."""
    capacity, reserve = receipt["capacity_tokens"], receipt["reserve_tokens"]
    tail = final.get("send_tail_tokens")
    recovery = capacity is not None and _tokens(final) + reserve + (tail or 0) > capacity
    status = ("capacity_unknown" if capacity is None else "minimum_view_unfit" if recovery else
              "complete" if grew and not any(row.get("result_partial") for row in rows) else "projected")
    receipt["recovery_required"] = recovery
    receipt["target_excess_tokens"] = (
        max(0, _tokens(final) - target_input) if target_input is not None
        else max(0, _tokens(final) + reserve - target) if target else None
    )
    receipt["partial"] = [{"tool_call_id": row["tool_call_id"], "tool": names[i],
                           "shown_ranges": row["result_source_view"]["shown_ranges"],
                           "complete_chars": len(texts[i]), "source_status": row["result_source_status"]}
                          for i, row in enumerate(rows) if row.get("result_partial")]
    return rows, {**receipt, "status": status, "fit": final}
