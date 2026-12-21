"""A frozen schedule admission is Continue's source, never invented owner words."""
from __future__ import annotations

import copy


def admission_basis(result, task_id):
    receipt = result.get("schedule_admission")
    if not isinstance(receipt, dict):
        return None
    task = receipt.get("task") or {}
    if not isinstance(task, dict):
        return None
    meta = task.get("metadata") or {}
    if not isinstance(meta, dict):
        return None
    occurrence = meta.get("schedule_occurrence") or {}
    if not isinstance(occurrence, dict):
        return None
    if (task.get("id") != task_id or not receipt.get("token") or not receipt.get("schedule_id")
            or occurrence.get("token") != receipt["token"]
            or occurrence.get("schedule_id") != receipt["schedule_id"] or not task.get("text")):
        return None
    basis = meta.get("schedule_basis") or {}
    if not isinstance(basis, dict):
        return None
    return {"source": "schedule_admission", "schedule_id": receipt["schedule_id"],
            "occurrence_token": receipt["token"], "objective": str(task["text"]),
            "context": copy.deepcopy(task.get("context", "")),
            "author": copy.deepcopy(basis.get("author") or meta.get("objective_author") or "unknown (legacy admission)"),
            "origin": copy.deepcopy(basis.get("origin") or meta.get("followup_origin") or receipt.get("followup_origin") or {})}


def keep_schedule_text(kept, item):
    """One ``SCHEDULE_TEXT`` row per schedule, field and words, under the supplier the host recorded for it."""
    from ouroboros.owner_words import SCHEDULE_ITEM_IDS, SCHEDULE_TEXT

    row = {"source": SCHEDULE_TEXT, "content": item["content"],
           **{key: str(item[key]) for key in SCHEDULE_ITEM_IDS if item.get(key)}}
    if not any((old.get("schedule_id"), old.get("field"), old["content"])
               == (row.get("schedule_id"), row.get("field"), row["content"]) for old in kept):
        kept.append(row)


def continuation_schedule(result, task_id, chained, gaps):
    """Read the schedule basis, its frozen task and recipient, and the assignment with its materialized conditions.

    A successor keeps the assignment in ``owner_corpus``. A chained basis does not attest a fresh admission.
    """
    from ouroboros.owner_words import scheduled_text_items, task_schedule_items
    from ouroboros.schedule_contract import schedule_recipient

    frozen_basis = admission_basis(result, task_id)
    frozen = result["schedule_admission"]["task"] if frozen_basis else {}
    schedule = chained.get("schedule") or frozen_basis
    if schedule is not None and not valid_basis(schedule):
        gaps.append("schedule_source_malformed")
        schedule = None
    place = schedule_recipient(frozen) if frozen else chained.get("schedule_place")
    text = []
    if valid_basis(frozen_basis):
        metadata = frozen.get("metadata") or {}
        fields = scheduled_text_items(metadata, frozen.get("task_contract") or metadata.get("task_contract"))
        for item in (*fields, *task_schedule_items(frozen)):
            keep_schedule_text(text, item)
    return schedule, frozen, text, place


def admitted_recipient(drive_root, task_id):
    """The recipient ``task_id``'s accepted admission froze, read from its host-written receipt as Continue derives it
    (``continuation_schedule``); ``None`` where no readable receipt of that very occurrence proves one."""
    from ouroboros.schedule_contract import schedule_recipient
    from ouroboros.task_results import load_task_result

    try:
        result = load_task_result(drive_root, task_id, strict=True)
    except Exception:
        return None  # an unreadable receipt proves no recipient
    return (schedule_recipient(result["schedule_admission"]["task"])
            if isinstance(result, dict) and admission_basis(result, task_id) else None)


def keep_admitted_recipient(rows, metadata, install, drive_root=None, task_id=""):
    """What a schedule gave its run keeps the recipient that admission was made for when the run carries it into another
    definition: the schedule text it holds, and each source the admission scoped, unless the run read those words itself.
    A Continue holds both frozen facts by value, wherever the work moved. A run admitted before occurrences froze that
    recipient reads it, only then, from its own receipt (``admitted_recipient``); what nothing proves is kept for no
    recipient (``None``). A run no schedule started has none of these facts and keeps its rows as they are."""
    from ouroboros.owner_words import SCHEDULE_TEXT, _mapping
    from ouroboros.schedule_contract import (
        SCHEDULE_PLACE, SCOPED_EXCERPT_REFS, SOURCE_INSTALL, SOURCE_RECIPIENT, scoped_excerpt_refs)

    own = _mapping(metadata)
    chained = _mapping(_mapping(own.get("continuation")).get("owner_sources"))
    held = own if own.keys() & {SCHEDULE_PLACE, SCOPED_EXCERPT_REFS} or not chained else chained
    refs = held.get(SCOPED_EXCERPT_REFS)
    scoped = {ref for ref in (refs if isinstance(refs, list) else []) if isinstance(ref, str)}

    def given(row):
        if not isinstance(row, dict):
            return False
        if row.get("source") == SCHEDULE_TEXT:
            return SOURCE_INSTALL in row
        return SOURCE_INSTALL not in row and bool(scoped & scoped_excerpt_refs(row))

    marks, place = [given(row) for row in rows], held.get(SCHEDULE_PLACE)
    if any(marks) and not (isinstance(place, list) and len(place) == 2):
        if not (scoped or isinstance(own.get("schedule_occurrence"), dict) or isinstance(chained.get("schedule"), dict)):
            return rows
        place = admitted_recipient(drive_root, task_id) if held is own and drive_root is not None else None
    return [{**row, SOURCE_INSTALL: install, SOURCE_RECIPIENT: place} if mark else row for row, mark in zip(rows, marks)]


def scoped_owner_corpus(frozen, chained, started):
    """Keep one accepted copy of each scoped source even when the worker captured no startup corpus."""
    from ouroboros.schedule_contract import SCOPED_EXCERPT_REFS, scoped_excerpt_refs

    meta = (frozen.get("metadata") or {}) if frozen else chained
    refs = meta.get(SCOPED_EXCERPT_REFS, [])
    if not isinstance(refs, list) or any(not isinstance(ref, str) or not ref for ref in refs):
        return started, None
    if frozen and refs:
        accepted = meta.get("owner_corpus")
        if not isinstance(accepted, list):
            return started, None
        identities = set(refs)
        started = [*(row for row in accepted if identities & scoped_excerpt_refs(row)),
                   *(row for row in started if not identities & scoped_excerpt_refs(row))]
    return started, refs


def recorded_origin(result):
    """The origin id the host retained for the schedule admission this record's work runs on, else "".

    Its own receipt, or the basis a Continue keeps by value when the record's host admission names it: metadata alone
    can be any caller's words. Reads nothing beyond the record it is given."""
    from ouroboros.dialogue_provenance import presence_continue_record

    basis = admission_basis(result, result.get("task_id"))
    if basis is None and presence_continue_record(result):
        kept = result
        for key in ("metadata", "continuation", "owner_sources"):
            kept = kept.get(key) if isinstance(kept.get(key), dict) else {}
        basis = kept.get("schedule")
    return str((basis.get("origin") or {}).get("task_id") or "") if valid_basis(basis) else ""


def valid_basis(basis):
    return (isinstance(basis, dict) and basis.get("source") == "schedule_admission"
            and all(isinstance(basis.get(key), str) and basis[key].strip()
                    for key in ("schedule_id", "occurrence_token", "objective"))
            and isinstance(basis.get("origin", {}), dict))
