"""Bound the review-decision preview and offer its exact JSON to an admitted file reader."""

from __future__ import annotations

import json
import logging
from collections import Counter

log = logging.getLogger(__name__)
_CATEGORY = "context_checkpoints"
_SOURCE_ID = "review-menu"
_EXTENSION = "json"
_ADDRESS_FIELDS = ("decision_ref", "decision_kind", "finding_id", "seat_id", "objection_id",
                   "representation", "reason", "history_role", "groupable")
# JSON leaves these splitlines() separators raw. Keep the file reader on one line.
_LINE_ESCAPES = str.maketrans({"\x85": r"\u0085", "\u2028": r"\u2028", "\u2029": r"\u2029"})


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _counts(entries: list) -> dict:
    """Standing belongs to each decision's producer; an author's note never changes it."""
    counts: dict = {"total": len(entries)}
    for field in ("decision_kind", "reason", "representation"):
        counts[f"by_{field}"] = dict(Counter(str(e[field]) for e in entries if e.get(field) is not None))
    counts["by_history_role"] = dict(Counter(
        "unknown" if e.get("history_role") is None else str(e["history_role"]) for e in entries))
    return counts


def review_menu_preview(decisions: dict, budget: int, *, source: dict | None, source_status: str) -> dict:
    entries = decisions.get("entries") or []
    menu = {"source_status": source_status, "counts": _counts(entries),
            "remaining_entries": len(entries), "entries": []}
    if source is not None:
        menu["source"] = source
        if source_status == "retained_fixed_cursor":
            how = ("source.read requests the whole JSON once. Its start_char is fixed at 0: if delivery omits "
                   "text, this reader cannot advance to it. Use a decision_ref already shown in a "
                   "[Current review decisions] row for review_notes.")
        else:
            how = ("Read source.read on the same line. Follow next start_char after a fully shown page. "
                   "If delivery cuts a page, resume at the first missing source character; use a smaller "
                   "max_chars if selectable. Join only the ranges actually shown.")
    else:
        why = "The full menu could not be stored." if source_status == "unavailable" else "No complete file reader is available for this menu."
        how = (f"{why} remaining_entries counts the entries omitted here. For review_notes with your working_note, "
               "use a decision_ref shown in a [Current review decisions] row as bound_decision. Earlier plan groups "
               "may omit their member refs. Native review does not apply review_notes.")
    menu["rule"] = f"{decisions.get('rule') or ''} Entries here are addresses only. {how}".strip()
    if fields := decisions.get("preserved_fields"):
        where = "listed in the source" if source is not None else "omitted here"
        menu["rule"] += f" The preserved field names are {where} ({len(fields)} in total)."
    room = budget - len(_json(menu))
    for entry in entries:
        preview = {field: entry[field] for field in _ADDRESS_FIELDS if field in entry}
        room -= len(_json(preview)) + 1
        if room < 0:
            break
        menu["entries"].append(preview)
        menu["remaining_entries"] -= 1
    return menu


def _file_source(ctx, raw: bytes, ref: dict, budget: int, chars: int) -> tuple[dict | None, str]:
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.delegate_readonly_inputs import selected_one_line_reader

    reader, _ = selected_one_line_reader(ctx, ref, page_chars=budget, complete_chars=chars)
    if reader is None:
        return None, "reader_unavailable"
    try:
        source = store_actor_source_bytes(ctx.drive_root, ctx.task_id, category=_CATEGORY,
                                          source_id=_SOURCE_ID, data=raw, extension=_EXTENSION)
    except (OSError, ValueError, TypeError):
        log.debug("Inspected review menu could not be retained", exc_info=True)
        return None, "unavailable"
    source["read"]["arguments"] = {"start_char": 0, **reader}
    return source, "retained_fixed_cursor" if "start_char" in reader else "retained"


def bounded_review_menu(ctx, decisions: dict, limit: int) -> dict:
    from ouroboros.artifacts import actor_source_reference

    budget = limit // 3  # leave most of page one for the other fields and the transcript page
    whole = _json(decisions)
    if len(whole) <= budget:
        return decisions
    text = whole.translate(_LINE_ESCAPES)
    raw = text.encode("utf-8")
    ref = actor_source_reference(category=_CATEGORY, source_id=_SOURCE_ID, data=raw, extension=_EXTENSION)
    source, status = _file_source(ctx, raw, ref, budget, len(text))
    return review_menu_preview(decisions, budget, source=source, source_status=status)
