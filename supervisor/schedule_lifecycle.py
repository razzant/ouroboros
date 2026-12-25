"""Audited schedule mutations, reached through ``supervisor.queue``.

``queue_schedules`` owns the store and transaction; writes use the current row
under that lock. A consumed one-shot stays history until a new instant is set, a
recurring row retired at its end until that end changes.
"""

from __future__ import annotations

import logging
import copy
from datetime import datetime, timezone
import pathlib
import uuid
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from typing import Any, Dict, Optional

from ouroboros.schedule_contract import (
    ADDRESSED_REPLY, CORPUS_TEXT, NOTE_DESTINATION, PLACE_FACTS, PREVIOUS_OBJECTIVE, SCHEDULE_PLACE, SCOPED_EXCERPT_REFS,
    SHARED_SOURCE, SOURCE_INSTALL, SOURCE_RECIPIENT, _citation_source_matches, _source_aliases, addressed_reply_descriptions,
    assignment_destination, assignment_excerpt, assignment_history_addresses, assignment_history_refs, assignment_snapshot_key,
    assignment_source_in_scope, assignment_value_key, earlier_source_items, keep_corpus_text, recorded_press,
    scoped_excerpt_refs, uncited_sources, with_schedule_answer, without_schedule_facts, words_came_with_text,
    PLACE_CAPTURE_SHA,
)
from ouroboros.utils import utc_now_iso
from supervisor import queue_schedules as _store
from supervisor.schedule_time import (_is_consumed_once, edit_time, edited_next_run, end_stands, finished, over_words,
                                      pause_schedule, restore_schedule, settle_switch, settle_trigger)
from supervisor.schedule_view import lifecycle_receipt_row, withdrawal_restorable
from supervisor.schedule_watch import finish_exhausted, is_watch, press_digest, revive as revive_watch
from supervisor.queue_schedules import (
    SCHEDULE_ACTIONS, ScheduleLockTimeout, ScheduleRefused, ScheduleStoreUnreadable, _RUNTIME_OWNED_FIELDS,
    _schedule_next_run, _write_scheduled_tasks, load_schedule_store, schedule_table_transaction,
)

log = logging.getLogger(__name__)

_ADOPTION_SAVED = "The separate legacy skill schedule conversion was saved."
_ADOPTION_AUDIT_GAP = "the separate legacy conversion's audit outcome was not confirmed"
OWNER_ASSIGN_ACTION = "make_owner"
_ASSIGNMENT_FIELDS = ("writer_kind", "writer_origin", "assignment_writer_recorded", "prior_owner_corpus", CORPUS_TEXT,
                      NOTE_DESTINATION, PLACE_CAPTURE_SHA)


def assignment_revision(record: dict) -> str:
    """The exact definition offered for taking over, not scheduler progress or a receipt."""
    from ouroboros.consciousness_authority import schedule_author
    from supervisor.schedule_occurrence import fingerprint

    if (schedule_author(record) == "owner" or finished(record) or record.get("delete_requested_at")
            or str(record.get("manual_override") or "").strip().lower() == "deleted"):
        return ""
    return fingerprint(record, extra_fields=("id", "kind", "notification", "source", "skill",
                                             "continuation_of", "assignment_writer_recorded"))


def needs_skill_adoption(record: Dict[str, Any]) -> bool:
    return "manual_override" in record or "skill_content_hash" in record


def adopt_legacy_skill_row(record: Dict[str, Any]) -> bool:
    """Keep a former manifest row as an ordinary promise, without changing its work."""
    if not needs_skill_adoption(record):
        return False
    from supervisor.schedule_occurrence import remember_claim_basis

    remember_claim_basis(record)
    override = str(record.pop("manual_override", "") or "").strip().lower()
    record.pop("skill_content_hash", None)
    if override in {"disabled", "deleted"}:
        record["enabled"] = False
    if override == "deleted":
        record.setdefault("delete_requested_at", utc_now_iso())
        record["delete_requested_by"] = "host:skill_schedule_adoption"
        record["delete_reason"] = "deleted while skills managed schedules"
    return True


def _adoption_audit(root, before):
    return dict(drive_root=root, operation_id=uuid.uuid4().hex[:12],
                actor="host:skill_schedule_adoption", task_id="", action="adopt",
                schedule_id=str(before.get("id") or ""), reason="skills no longer manage schedules")


def _audit_intent_failure(before: dict | None, audit: dict) -> ScheduleRefused | None:
    """Require a confirmed intent before saving and carry the ID of any attempted append."""
    outcome: dict = {}
    if _store._audit_schedule_mutation(phase="intent", result="intended", before=before, outcome=outcome, **audit):
        return None
    receipt = {"audit": "unconfirmed", "operation_id": audit["operation_id"]} if outcome.get("write_attempted") else None
    return ScheduleRefused("audit_unavailable", "The requested schedule change was not saved; "
                           "its audit intent was not confirmed.", audit_receipt=receipt)


def _adopt_stored_row(root, data, record) -> dict | None:
    """Adopt under the caller's transaction; return the conversion's receipt fields, or ``None``."""
    if not needs_skill_adoption(record):
        return None
    before, audit = copy.deepcopy(record), _adoption_audit(root, record)
    if refusal := _audit_intent_failure(before, audit):
        raise refusal
    try:
        adopt_legacy_skill_row(record)
        _write_scheduled_tasks(data, root)
    except Exception:
        record.clear()
        record.update(before)
        raise
    recorded = _store._audit_schedule_mutation(phase="outcome", result="adopted", before=before, after=record, **audit)
    if not recorded:
        log.error("schedule %s adopted but its audit outcome is incomplete", record.get("id"))
    return {"adopted": True, "adoption_operation_id": audit["operation_id"],
            "adoption_audit": "recorded" if recorded else "incomplete"}


def _merge_onto_current(existing: dict, incoming: dict, host_watch: Optional[dict], *, now: datetime) -> dict:
    """Merge only authored fields under lock: even a stale full save keeps current provenance and run history."""
    from supervisor.schedule_occurrence import remember_claim_basis

    remember_claim_basis(existing)
    merged = {**existing, **incoming}
    for key in (*_RUNTIME_OWNED_FIELDS, *_ASSIGNMENT_FIELDS, "completed_at", "next_run_at"):
        if key in existing:
            merged[key] = existing[key]
        else:
            merged.pop(key, None)
    settle_trigger(existing, merged, incoming, host_watch)
    trigger_changed = any(existing.get(key) != merged.get(key) for key in ("trigger", "watch"))
    stands = end_stands(existing, merged, now=now)
    consumed = _is_consumed_once(merged)  # a changed end has already reopened its row
    if trigger_changed and not stands and (not (consumed and is_watch(merged)) or revive_watch(existing, merged)):
        merged.pop("completed_at", None)
    elif (consumed or stands) and incoming.get("enabled"):
        raise ScheduleRefused("consumed_not_rearmed", over_words(merged) or (
            "this one-shot schedule already fired; re-arming it requires a new "
            "trigger.run_at (a fresh run_at clears completed_at)"))
    settle_switch(existing, merged, incoming)
    merged["next_run_at"] = edited_next_run(existing, merged, now=now)
    finish_exhausted(merged)
    return merged


def _require_template_effort(template: Dict[str, Any]) -> None:
    """A template's explicit starting effort for each fired root: top-level, and a tier.

    Absent keeps the fired task's configured default. Every schedule writer (the
    owner's gateway and CLI, ``schedule_followup``) reaches this one check, so an
    invalid value is refused instead of silently starting at the default.
    """
    if "reasoning_effort" in (template.get("metadata") or {}):
        raise ScheduleRefused("invalid_template", "reasoning_effort is a top-level task template field, not metadata")
    if "reasoning_effort" in template:
        from ouroboros.settings_scales import requested_effort

        try:
            template["reasoning_effort"] = requested_effort(template["reasoning_effort"])
        except ValueError as exc:
            raise ScheduleRefused("invalid_template", str(exc)) from exc


def _collapse_description_copies(record):
    """Keep the instruction once; distinct authored descriptions remain intact."""
    template = record.get("task") or {}
    text = (record.get("notification") or {}).get("text") if record.get("kind") == "notify" else template.get("text")
    if isinstance(text, str):
        if record.get("description") == text:
            record.pop("description", None)
        if template.get("description") == text:
            template.pop("description", None)


# ``owner_corpus`` is internal: the editing run's carried words (``tools.followup._update_schedule``), considered only
# when the objective/context actually changes. ``watch`` is the host's bound read (``tools.followup_trigger``).
_PATCH_FIELDS = frozenset({"name", "objective", "context", "trigger", "timezone", "reasoning_effort", "owner_corpus",
                           "watch", "keep_awake", "until"})
# Who supplied each text field of a task template, and when: the host's record, beside the text it describes.
TEXT_AUTHOR_KEYS = (("objective", "objective_author"), ("context", "context_author"))


def _stamp_text_authors(current: Optional[Dict[str, Any]], incoming: Dict[str, Any],
                        supplier: Optional[Dict[str, Any]], *, cleared_context: bool = False) -> None:
    """Record, per text field, who supplied it: separate from the row's work kind and lifecycle writer.

    A field whose text this write leaves byte-identical keeps the CURRENT row's record of its supplier,
    or its absence (an exact repost, a time edit, an edit of the other field); a changed field takes
    ``supplier`` with the write's time; a field with no text has no supplier. ``supplier`` None (a
    writer that cannot say) leaves a changed field's supplier unrecorded: unknown, never the owner.
    A note carries no task text and is left as it is.
    """
    if incoming.get("kind") == "notify":
        return
    metadata = incoming.setdefault("task", {}).setdefault("metadata", {})
    known = ((current or {}).get("task") or {}).get("metadata") or {}
    for field, key in TEXT_AUTHOR_KEYS:
        text = _patch_value(incoming, field)
        # A removed contract-only fallback can have identical public values on both sides.
        if current is not None and (field != "context" or not cleared_context) and text == _patch_value(current, field):
            if key in known:
                metadata[key] = copy.deepcopy(known[key])
            else:
                metadata.pop(key, None)
        elif isinstance(text, str) and text.strip() and supplier is not None:
            metadata[key] = {**copy.deepcopy(supplier), "at": utc_now_iso()}
        else:
            metadata.pop(key, None)


def _patch_value(record, key):
    if key == "objective":
        return ((record.get("notification") or {}).get("text") if record.get("kind") == "notify"
                else (record.get("task") or {}).get("text"))
    if key == "owner_corpus":
        return ((record.get("task") or {}).get("metadata") or {}).get("owner_corpus")
    if key == "context":
        value = (record.get("task") or {}).get(key)
        return "" if value is None else value
    if key == "reasoning_effort":
        return (record.get("task") or {}).get(key)
    return record.get(key, "" if key == "until" else None)


def _patched_definition(current, patch):
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.schedule_contract import cron_error, timezone_error
    from supervisor.followup_policy import (
        followup_definition, normalize_template, preserve_followup_origin, refresh_assignment_text,
    )

    incoming = copy.deepcopy(current)
    note = incoming.get("kind") == "notify"
    for key, value in patch.items():
        if key in ("owner_corpus", "watch"):
            continue  # joined below, once the new assignment and trigger are known
        if key != "trigger" and not isinstance(value, bool if key == "keep_awake" else str):
            raise ScheduleRefused("invalid_template", f"{key} must be a {'boolean' if key == 'keep_awake' else 'string'}")
        if key == "objective":
            if not value.strip():
                raise ScheduleRefused("invalid_template", "objective must not be empty")
            if note:
                incoming["notification"] = {**(incoming.get("notification") or {}), "text": value}
                if value != _patch_value(current, key):
                    incoming["notification"]["set_at"] = utc_now_iso()
            else:
                incoming.setdefault("task", {})["text"] = value
        elif key in {"context", "reasoning_effort"}:
            if note:
                raise ScheduleRefused("invalid_patch", f"{key} applies only to task schedules")
            incoming.setdefault("task", {})[key] = value
        else:
            incoming[key] = copy.deepcopy(value)
    trigger = incoming.get("trigger")
    if not isinstance(trigger, dict):
        raise ScheduleRefused("invalid_template", "trigger must be an object")
    kind = trigger.get("type")
    expected = {"type", "run_at"} if kind == "once" else {"type", "expr"}
    settle_trigger(current, incoming, patch, **(patch.get("watch") or {}))
    if kind != "watch" and (kind not in {"once", "cron"} or set(trigger) != expected):
        raise ScheduleRefused("invalid_template", "trigger must be a complete once/run_at or cron/expr object")
    if error := timezone_error(incoming.get("timezone", "")):
        raise ScheduleRefused("invalid_template", error)
    if kind == "once":
        instant = parse_deadline_ts(str(trigger.get("run_at") or ""))
        if instant is None:
            raise ScheduleRefused("invalid_template", "trigger.run_at must be a parseable ISO 8601 instant")
        if "trigger" in patch:
            incoming["trigger"] = {"type": "once", "run_at": instant.isoformat()}
    elif kind == "cron" and (error := cron_error(trigger.get("expr"))):
        raise ScheduleRefused("invalid_template", error)
    preserve_followup_origin(current, incoming)
    template = normalize_template(incoming)
    _require_template_effort(template)
    if not note:
        incoming["task"] = template
        if incoming.get("kind") != "note" and followup_definition(current):
            refresh_assignment_text(incoming)
    changed = sorted(key for key in {*patch, "until"} if key != "owner_corpus"  # a new trigger kind drops the end
                     and _patch_value(current, key) != _patch_value(incoming, key))
    if {"trigger", "timezone", "watch", "until"} & set(changed):
        now = edit_time()
        if end_stands(current, incoming, now=now):
            if "trigger" in changed:
                raise ScheduleRefused("consumed_not_rearmed", over_words(incoming))
        elif _is_consumed_once(current) and "trigger" in patch and (
                revive_watch(current, incoming) if kind == "watch" else
                kind == "cron" or instant != parse_deadline_ts(str((current.get("trigger") or {}).get("run_at") or ""))):
            incoming.pop("completed_at", None)
        settle_switch(current, incoming, patch)
        incoming["next_run_at"] = edited_next_run(current, incoming, now=now)
        finish_exhausted(incoming)
    return incoming, changed


def _assignment_changed(current, incoming):
    return any(_patch_value(current, field) != _patch_value(incoming, field)
               for field, _ in TEXT_AUTHOR_KEYS)


def schedule_source_facts(ctx, rows):
    """Keep positive provenance of a schedule's words, using one index of this work's already-held sources."""
    from ouroboros.install_identity import recorded_id
    from ouroboros.owner_held_state import owner_row_identity
    from ouroboros.owner_words import PLACE_CONFIRMED, SCHEDULE_TEXT, _dated_directives, _mapping, schedule_items
    from ouroboros.review_evidence_sections import _owner_content_projection
    from ouroboros.schedule_continuation import keep_admitted_recipient
    from ouroboros.tool_access import canonical_data_root

    if not (getattr(ctx, "drive_root", None) and any(isinstance(row, dict) for row in rows)):
        return rows
    root = canonical_data_root(ctx)
    if not (install := recorded_id(root)):
        return rows
    held = getattr(ctx, "_held_owner_messages", None)
    physical = {}
    for row in held.values() if isinstance(held, dict) else ():
        if isinstance(row, dict):
            physical.setdefault(owner_row_identity(row)["row_sha256"], []).append(row)
    # A cite names confirmed place words ``place_owner``. Only the event the host stamped into this turn before it ran
    # is this installation's own reading; a relayed copy, or one replayed from the run's frozen words (``owner_corpus``:
    # a fired schedule, a Continue), gives the cite no facts.
    metadata = _mapping(getattr(ctx, "task_metadata", None))
    turn = (_mapping(metadata.get("focus")).get("room_chat_id"),
            _mapping(_mapping(metadata.get("presence")).get("event")).get("source_event_id"))
    event = "chat {} / {}".format(*turn) if None not in turn and "" not in turn else None
    frozen = metadata.get("owner_corpus") if isinstance(metadata.get("owner_corpus"), list) else []
    if any(_mapping(row).get("msg_id") == event for row in frozen):
        event = None
    places = [({**item, "source": "place_owner"}, "", "", event is not None and item.get("msg_id") == event)
              for item in getattr(ctx, "_owner_directives", None) or []
              if isinstance(item, dict) and item.get("source") == PLACE_CONFIRMED]
    index = {}
    for item, _ts, ref, door in (*_dated_directives(ctx), *places):
        witness = {**item, "content": _owner_content_projection(item.get("content"))}
        aliases = _source_aliases(witness)
        if ref and not witness.get("msg_id"):
            aliases |= _source_aliases({**witness, "msg_id": ref})
        twins = physical.get(item.get("row_sha256"), [])
        own = not item.get("relay_source_root") and (
            all(row.get("_owner_source_root") == str(root) for row in twins) if twins else door)
        witness["schedule_facts"] = (_schedule_witness_facts(ctx, item, twins[0] if len(twins) == 1 else {}, install)
                                     if own else {})
        for key in aliases:
            index.setdefault(key, []).append(witness)
    items = schedule_items(ctx)  # this run's own schedule text: read here, under its schedule id and supplier
    rows = [{**row, SOURCE_INSTALL: install} if isinstance(row, dict) and row.get("source") == SCHEDULE_TEXT
            and row in items else _with_schedule_facts(row, index) if isinstance(row, dict) else row for row in rows]
    root_id = str(metadata.get("root_task_id") or getattr(ctx, "task_id", "") or "")  # as ``scheduled_origin`` names it
    return keep_admitted_recipient(rows, metadata, install, root, root_id)


def _schedule_witness_facts(ctx, item, twin, install):
    from ouroboros.owner_held_state import REPLY_RECEIPT, is_addressed
    from ouroboros.owner_relay import owner_row_address

    facts = {SOURCE_INSTALL: install}
    carried = twin.get("carried")
    if (is_addressed(carried) and carried.get("work_reply") is True
            and isinstance(receipt := carried.get(REPLY_RECEIPT), dict)
            and receipt.get("holder") == str(getattr(ctx, "task_id", "") or "")
            and item.get("msg_id") == (source := owner_row_address(twin))):
        facts[ADDRESSED_REPLY] = {"destination": receipt.get("destination"), "source": source,
                                 "row_sha256": item["row_sha256"]}
        facts.update(addressed_reply_descriptions(item, twin))
    return facts


def _with_schedule_facts(row, index):
    # A partial address must unambiguously name one message, and never override a contradicting complete identity.
    witnesses = list({id(item): item for key in _source_aliases(row) for item in index.get(key, ())
                      if row.get("source") == item.get("source") and row.get("content") == item.get("content")
                      and _citation_source_matches(row, item) is not False}.values())
    if not witnesses:
        return row
    anchor = max(witnesses, key=lambda item: bool(item.get("row_sha256")))
    if not all(item["schedule_facts"].get(SOURCE_INSTALL) and _citation_source_matches(anchor, item) is True
               for item in witnesses):
        return row
    for item in witnesses:
        row = _copy_schedule_witness(row, {**item, **item["schedule_facts"]})
    return row


def _copy_schedule_witness(original, other):
    """Stamp a new schedule input from this work's witness, never from a stored assignment."""
    if not other.get(SOURCE_INSTALL) or original.get(SOURCE_INSTALL) not in (None, "", other[SOURCE_INSTALL]):
        return original
    keys = ("row_sha256", "chat_id", "client_message_id", "ts", "source_task_id", "quiz_id", *PLACE_FACTS)
    if any(original.get(key) and other.get(key) and str(original[key]) != str(other[key]) for key in keys):
        return original
    facts = (*keys, ADDRESSED_REPLY, SOURCE_INSTALL, "attachments", "reply_to")
    return with_schedule_answer({**original, **{key: other[key] for key in facts
                                               if other.get(key) and not original.get(key)}}, other)


def _shared_source_index(basis, prior, history, destination, earlier, previous_objective, uncited):
    """Check every retired assignment source, including earlier excerpts and recorded choices."""
    from ouroboros.chronicle_quotes import separate_quote_spans
    from ouroboros.owner_words import CITED, OWNER_PRESS, OWNER_WORD_SOURCES

    shared = None
    for index, old in enumerate(prior):
        if not isinstance(old, dict) or (old.get("basis") != CITED
                                        and old.get("source") not in OWNER_WORD_SOURCES | {"place_owner", OWNER_PRESS}):
            continue
        anchor = old.get(SHARED_SOURCE, index)
        if type(anchor) is not int or not 0 <= anchor <= index or not isinstance(prior[anchor], dict):
            raise ScheduleRefused("owner_basis_unidentified", "The earlier source could not be identified.")
        original = prior[anchor]
        same = _citation_source_matches(basis, original)
        if same is False and anchor != index:
            same = _citation_source_matches(basis, old)
        if same is False:
            continue
        if same is None:
            raise ScheduleRefused("owner_basis_unidentified", "Could not identify the cited owner message.")
        previous = (old.get("cited") if old.get("basis") == CITED else
                    old.get(PREVIOUS_OBJECTIVE, previous_objective if earlier <= index < uncited else None))
        if OWNER_PRESS in (old.get("source"), basis.get("source")):
            raise ScheduleRefused("owner_basis_not_separate", "The earlier recorded choice does not authorize this replacement.")
        # Another source gave every objective since (its citation, the Schedules door): this uncited message is a separate
        # instruction, with no earlier span inside it to keep apart. Its recorded audience is still checked below.
        separate_message = (previous is None and index >= uncited and old.get("basis") != CITED
                            and old.get("source") != "place_owner")
        if basis.get("content") != original.get("content") or not (separate_message or separate_quote_spans(
                previous, basis.get("cited"), original.get("content"))):
            detail = ("The earlier uncited assignment cannot be distinguished from this request in the same message. "
                      "Create a separate schedule for the new request or ask the owner for a new instruction."
                      if old.get("basis") != CITED else "Cite the separate replacement request in the message.")
            raise ScheduleRefused("owner_basis_not_separate", detail)
        if not all(i in history and assignment_history_refs(prior[i], history[i], destination, basis.get(SOURCE_INSTALL))
                   for i in {anchor, index}):
            raise ScheduleRefused("owner_basis_destination_unverified", "Could not verify the original audience.")
        if previous is not None and old.get("basis") != CITED:
            # The old objective identifies a span, not a separate condition or an owner citation.
            old[PREVIOUS_OBJECTIVE] = previous
            history[index].pop("condition", None)
        shared = anchor
    return shared


def _replace_assignment_words(current, incoming, carried, basis, *, declare=False):
    """Keep earlier sources as scoped context, distinguishing surviving conditions from superseded consent."""
    from ouroboros.chronicle_quotes import quote_in
    from ouroboros.consciousness_authority import schedule_owner_corpus
    from ouroboros.owner_words import CITED, OWNER_WORD_SOURCES, PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_TEXT, merged_corpus

    previous_objective = _patch_value(current, "objective")
    prior = list(current.get("prior_owner_corpus") or [])
    earlier, history, active = len(prior), {}, []
    audience = assignment_destination(current)
    snapshots, by_text, by_digest = Counter(), defaultdict(set), defaultdict(set)

    def index_row(index, row):
        snapshots[assignment_snapshot_key(row)] += 1
        by_text[assignment_value_key(row.get("content"))].add(index)
        if digest := row.get("row_sha256"):
            by_digest[str(digest)].add(index)

    for index, row in enumerate(prior):
        if isinstance(row, dict):
            index_row(index, row)

    def matches_for(row):  # True/None needs equal text or a matching full digest; all other pairs are distinct.
        text, digest = assignment_value_key(row.get("content")), str(row.get("row_sha256") or "")
        return sorted(by_text.get(text, set()) | by_digest.get(digest, set()))

    def cites(row):
        return row.get("basis") == CITED or row.get("source") == "place_owner"

    def retain(row, destination, *, condition=False):
        if snapshots[assignment_snapshot_key(row)]:
            return  # an earlier snapshot's unknown audience does not become known on another edit
        index = len(prior)
        prior.append(copy.deepcopy(row))
        if (condition and assigned and index < uncited and isinstance(text := row.get("content"), str)
                and quote_in(assigned, text)):
            prior[index][PREVIOUS_OBJECTIVE] = assigned
        index_row(index, row)
        if not declare:
            history[index] = {"source": PRIOR_ASSIGNMENT_SOURCE, "prior_index": index, "destination": destination,
                              **({"condition": True} if condition else {})}

    stored = schedule_owner_corpus(current)
    # Uncited stored words are this text's conditions only if they came with it; its span only without a citation.
    same_text, uncited = words_came_with_text(current), uncited_sources(current)
    assigned = previous_objective if same_text else None
    for row in stored:
        if row.get("source") == PRIOR_ASSIGNMENT_SOURCE:
            if not declare:
                history[row["prior_index"]] = row
        elif declare or cites(row):
            retain(row, audience)
    for row in stored if not declare else ():
        if row.get("source") == PRIOR_ASSIGNMENT_SOURCE or cites(row):
            continue
        identities = {i: _citation_source_matches(row, prior[i]) for i in matches_for(row) if cites(prior[i])}
        if (index := next((i for i, same in identities.items() if same is True), None)) is None:
            retain(row, audience, condition=same_text and None not in identities.values()
                   and row.get("source") in OWNER_WORD_SOURCES | {SCHEDULE_TEXT})
        elif index >= earlier and all(row.get(key) == prior[index].get(key) for key in (ADDRESSED_REPLY, SOURCE_INSTALL, SOURCE_RECIPIENT)):
            # Complete the citation from its own stored companion, not from the current editor's copy.
            snapshots[assignment_snapshot_key(prior[index])] -= 1
            prior[index].update({key: copy.deepcopy(row[key]) for key in ("attachments", "reply_to")
                                 if row.get(key) and not prior[index].get(key)})
            prior[index] = with_schedule_answer(prior[index], row)
            snapshots[assignment_snapshot_key(prior[index])] += 1
    uncited = min(uncited, len(prior))
    if basis and assignment_destination(incoming) != audience:
        audience = None
    # Check the pre-edit read: one fresh choice can still renew it and replace the assignment together.
    if (mark := press_digest(basis)) is not None:
        bound = (current.get("watch") or {}).get("bound_by") or {}
        used = (current.get("watch_state") or {}).get("used_presses") or ()
        if mark in used or bound.get("press") == recorded_press(basis):
            raise ScheduleRefused("owner_basis_not_separate", "The earlier recorded choice does not authorize this replacement.")
    shared = _shared_source_index(basis, prior, history, audience, earlier, assigned, uncited) if basis else None
    for row in carried if not declare else ():
        if row.get("source") == PRIOR_ASSIGNMENT_SOURCE or (shared is not None and _citation_source_matches(row, basis) is True):
            continue
        matches = {_citation_source_matches(row, prior[i]) for i in matches_for(row)}
        if True not in matches:
            if None in matches or cites(row):
                retain(row, None)  # an unattributed edit-time copy proves no earlier recipient
            else:
                active.append(row)
    if shared is not None:
        basis = assignment_excerpt(basis, shared)
    if prior:
        incoming["prior_owner_corpus"] = prior
    metadata = incoming.setdefault("task", {}).setdefault("metadata", {})
    corpus = merged_corpus([basis] if basis is not None else [], active) + list(history.values())
    if corpus:
        metadata["owner_corpus"] = corpus
    else:
        metadata.pop("owner_corpus", None)
    if (basis is None and (metadata.get("objective_author") or {}).get("kind") != "schedule_api"
            and _patch_value(incoming, "objective") != previous_objective):
        uncited = len(prior) + len(active)  # a run's uncited objective may have come from any message held now
    keep_corpus_text(incoming, uncited)


def materialize_assignment_history(record, task, *, drive_root=None):
    """Carry applicable earlier conditions separately from the superseded assignment and its authorization.

    Read from the stored definition (``record``, the row this task was built from) for the task's recipient, so the
    occurrence reads it once more when Project resolution settles a different one (``schedule_occurrence._prepare``)."""
    from ouroboros.install_identity import recorded_id
    from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_FIELD

    metadata = task["metadata"]
    for key in (SCHEDULE_PLACE, SCOPED_EXCERPT_REFS, SCHEDULE_FIELD):  # facts of this reading alone
        metadata.pop(key, None)
    corpus = ((record.get("task") or {}).get("metadata") or {}).get("owner_corpus")
    corpus = corpus if isinstance(corpus, list) else []
    if not words_came_with_text(record) and any(
            isinstance(row, dict) and row.get("source") != PRIOR_ASSIGNMENT_SOURCE for row in corpus):
        # Words not proven to have come with this text: read as its next replacement keeps them, each in its own
        # audience, never as this text's owner words. Nothing stored changes.
        virtual = {**record, "task": {**record["task"], "metadata": dict(record["task"]["metadata"])}}
        _replace_assignment_words(record, virtual, [], None)
        record, corpus = virtual, virtual["task"]["metadata"].get("owner_corpus") or []
        metadata.pop("owner_corpus", None)  # the template's copy this task was built with
    install = recorded_id(drive_root) if corpus and drive_root is not None else ""
    if destination := assignment_destination({"task": task}):
        metadata[SCHEDULE_PLACE] = destination  # frozen: what this run carries on keeps it (``keep_admitted_recipient``)
    if destination != assignment_destination(record):
        destination = None
    addresses = assignment_history_addresses(record, corpus, destination, install)

    if corpus:
        active = [row for row in corpus if not isinstance(row, dict) or (
            row.get("source") != PRIOR_ASSIGNMENT_SOURCE and assignment_source_in_scope(row, addresses, destination, install))]
        if refs := sorted({ref for row in active if isinstance(row, dict) and row.keys() & {SHARED_SOURCE, SOURCE_RECIPIENT}
                           for ref in scoped_excerpt_refs(row)}):
            metadata[SCOPED_EXCERPT_REFS] = refs  # frozen separately from the displayed owner rows
        if active:
            metadata["owner_corpus"] = [without_schedule_facts(row) if isinstance(row, dict) else row for row in active]
        else:
            metadata.pop("owner_corpus", None)
    if items := earlier_source_items(record, corpus, addresses, destination, install, schedule_id=metadata.get("schedule_id")):
        metadata[SCHEDULE_FIELD] = items


def _declared_fact(row: dict, *, agent: bool = False) -> dict:
    """Facts of the exact row left by this locked write, before the audit projection."""
    from ouroboros.consciousness_authority import is_declared_own, schedule_author, schedule_requires_own_time

    return {**({"declared_own": True} if is_declared_own(row.get("writer_origin")) else {}),
            **({"own_work": True} if schedule_author(row) == "own" else {}),
            **({"requires_own_time": True} if agent and schedule_requires_own_time(row) else {})}


def _declaration_refusal(current: dict, changed_fields: list) -> None:
    """A ``mine`` update declares a really new assignment of independent work, without owner words; else refused."""
    from supervisor.followup_policy import relation_kind

    if not {"objective", "context"} & set(changed_fields):
        raise ScheduleRefused("mine_needs_new_assignment", "mine declares a new assignment your own: the objective "
                              "or context must change; nothing changed")
    relation = relation_kind(current)
    if relation != "independent":
        raise ScheduleRefused("mine_on_related", (
            "mine declares independent work your own; this schedule continues its origin's work on that work's "
            "money and deadline" if relation == "related" else "mine declares independent work your own; this "
            "schedule's relationship to its origin is not recorded (restore it with a relation first)")
            + "; nothing changed")


def patch_scheduled_task(schedule_id: str, patch: dict, *, reason: str, actor: str,
                         task_id: str = "", drive_root=None,
                         writer_kind: str = "consciousness", writer_metadata: Any = None,
                         agent: bool = False, declare: bool = False, owned_by: Any = None) -> dict:
    """Change only supplied authored fields in one audited table write.

    Refusals return a typed no-change result; in particular adoption is staged,
    so an invalid edit of a legacy row leaves its durable bytes untouched.
    ``agent``/``declare``: an agent tool's edit and its ``mine``, passed to the author rule
    (``stamp_schedule_writer``); ``author_changed`` compares the two recorded assignment authors.
    """
    from supervisor.schedule_occurrence import remember_claim_basis, fingerprint, _read_back, _unstarted_claim

    wanted = str(schedule_id or "").strip()
    root = pathlib.Path(drive_root or _store._queue().DRIVE_ROOT)
    try:
        if not str(reason or "").strip():
            raise ScheduleRefused("reason_required", "a reason is required to edit a schedule")
        if not isinstance(patch, dict) or set(patch) - _PATCH_FIELDS:
            raise ScheduleRefused("invalid_patch", "patch contains unsupported fields")
        with schedule_table_transaction(root):
            data = load_schedule_store(root)
            before = next((r for r in data["tasks"] if str(r.get("id") or "") == wanted), None)
            if before is None or (owned_by is not None and not owned_by(before)):
                raise ScheduleRefused("not_found", "schedule not found")
            current = copy.deepcopy(before)
            adopted = adopt_legacy_skill_row(current)
            if current.get("delete_requested_at"):
                raise ScheduleRefused("withdrawn", "this schedule is withdrawn; restore it first")
            remember_claim_basis(current)
            _collapse_description_copies(current)
            incoming, changed_fields = _patched_definition(current, patch)
            # A changed public field records its supplier, separately from assignment ownership.
            _stamp_text_authors(current, incoming, {"kind": "task", "task_id": str(task_id)} if task_id else None)
            if declare:
                _declaration_refusal(current, changed_fields)
            new_assignment = bool({"objective", "context"} & set(changed_fields))
            if new_assignment:
                basis = writer_metadata.get("owner_basis") if isinstance(writer_metadata, dict) else None
                carried = [] if declare else [row for row in patch.get("owner_corpus") or [] if isinstance(row, dict)]
                _replace_assignment_words(current, incoming, carried,
                                          basis if not declare and isinstance(basis, dict) and basis.get("basis") == "cited" else None,
                                          declare=declare)
                if _patch_value(current, "owner_corpus") != _patch_value(incoming, "owner_corpus"):
                    changed_fields = sorted([*changed_fields, "owner_corpus"])
            changed = bool(changed_fields or adopted)
            reconsidered = False
            if changed:
                from ouroboros.consciousness_authority import stamp_schedule_writer
                from ouroboros.peer_letters import letter_origin
                from supervisor.followup_policy import relation_kind

                _collapse_description_copies(incoming)
                relationship = relation_kind(incoming)
                letter_step = relationship == "related" and letter_origin(current.get("writer_origin")) is not None
                stamp_schedule_writer(incoming, writer_kind, writer_metadata, started_root=relationship == "independent",
                                      agent=agent, declare=declare, same_work=letter_step or not new_assignment)
                if fingerprint(before) != fingerprint(incoming) and not (is_watch(incoming) and _is_consumed_once(incoming)):
                    incoming.pop("hold", None)
                    occ = current.get("occurrence") or {}
                    if occ.get("phase") == "claimed":
                        try:
                            reconsidered = _unstarted_claim(occ, _read_back(str(occ.get("task_id") or ""), drive_root=root))
                        except Exception:
                            pass  # Unknown receipt: the scan still owns its reconciliation.
                incoming["updated_at"] = utc_now_iso()
            else:
                incoming = copy.deepcopy(before)
            audit = dict(drive_root=root, operation_id=uuid.uuid4().hex[:12], actor=actor,
                         task_id=task_id, action="edit", schedule_id=wanted, reason=reason,
                         changed_fields=changed_fields)
            adoption = _adoption_audit(root, before) if adopted else None
            if refusal := _audit_intent_failure(before, audit):
                raise refusal
            if adoption and (refusal := _audit_intent_failure(before, adoption)):
                _store._audit_schedule_mutation(phase="outcome", result="audit_unavailable", before=before, **audit)
                raise refusal
            if changed:
                data["tasks"] = [incoming if r is before else r for r in data["tasks"]]
                _write_scheduled_tasks(data, root)
            recorded = True
            if adoption:
                recorded = _store._audit_schedule_mutation(phase="outcome", result="adopted", before=before, after=incoming, **adoption)
            status = "updated" if changed else "unchanged"
            recorded = _store._audit_schedule_mutation(phase="outcome", result=status, before=before, after=incoming, **audit) and recorded
            from ouroboros.consciousness_authority import schedule_author
            prior_author, author = schedule_author(before), schedule_author(incoming)
            return {**incoming, "status": status, "changed_fields": changed_fields, "author_changed": prior_author != author,
                    "audit": "recorded" if recorded else "incomplete", "reconsidered_claim": reconsidered}
    except (ScheduleRefused, ScheduleStoreUnreadable) as exc:
        status = (exc.status if isinstance(exc, ScheduleRefused) else
                  "lock_timeout" if isinstance(exc, ScheduleLockTimeout) else "store_unreadable")
        return {"ok": False, "changed": False, "status": status, "schedule_id": wanted, "detail": str(exc),
                **(exc.audit_receipt if isinstance(exc, ScheduleRefused) else {"audit": "not_written"})}


def upsert_scheduled_task(record: Dict[str, Any], *, drive_root: pathlib.Path | None = None,
                          actor: str = "", task_id: str = "", reason: str = "",
                          host_followup: dict | None = None,
                          continuation_of: Optional[Dict[str, Any]] = None,
                          new_resource_intent: Optional[Dict[str, Any]] = None,
                          writer_kind: str = "consciousness", writer_metadata: Any = None,
                          text_supplier: Optional[Dict[str, Any]] = None, declare: bool = False,
                          default_task_text: str | None = None, enable_unbounded_by_default: bool = False,
                          host_watch: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Create or replace a scheduled task record.

    Returns the stored row plus an ``audit`` field: ``recorded`` when every
    audit fact of the write landed — a legacy conversion's outcome included —
    ``incomplete`` when the change is durable but a record is not; a conversion
    also leaves ``adopted``, ``adoption_operation_id`` and ``adoption_audit`` on
    the returned copy, where ``audit`` and ``ignored_fields`` (owner edits) ride
    too. Host facts (``occurrence``, ``hold``, ``continuation_of``) are never
    taken from a payload: ``continuation_of`` is set only by the host follow-up
    path, and an authored change clears a wait so the next pass retries at once
    (#1315). ``text_supplier`` is the writing door's account of who supplies
    the text (the owner's Schedules door: ``schedule_api``); without it the
    template's host-written authors stand (``tools.followup``).
    The Schedules door supplies ``new_resource_intent`` on creation and keeps its old On default on unbounded edits.
    Only the host follow-up tool may bind a private ``host_watch`` read.
    """
    root = pathlib.Path(drive_root or _store._queue().DRIVE_ROOT)
    from supervisor.schedule_occurrence import OCCURRENCE_FIELDS, fingerprint
    from supervisor.followup_policy import (
        HOST_FIELDS, control_guard, followup_definition, normalize_template, policy_view, preserve_followup_origin,
        preserve_replaced_template_facts, relation_kind, replacement_transaction,
    )

    incoming = {key: value for key, value in dict(record).items()
                if key not in (*OCCURRENCE_FIELDS, "manual_override", "skill_content_hash", PLACE_CAPTURE_SHA, "watch", "watch_state")}
    schedule_id = str(incoming.get("id") or "").strip() or uuid.uuid4().hex[:8]
    incoming["id"] = schedule_id
    replacement = (incoming.get("task") or {}) if text_supplier is not None else {}
    with replacement_transaction(root, schedule_id, replacement) as (data, tasks, existing, recovered):
        if (enable_unbounded_by_default and existing is not None and existing.get("until", "") == ""
                and "until" not in incoming and not existing.get("paused_at_retirement")):
            incoming.setdefault("enabled", True)
        adoption = _adopt_stored_row(root, data, existing) if existing is not None else None
        # Host-only keyword is never populated from a template or public payload.
        for key in (*HOST_FIELDS, "paused_at_retirement"):
            incoming.pop(key, None)
        if existing is not None:
            incoming.update({key: copy.deepcopy(existing[key]) for key in HOST_FIELDS if key in existing})
            preserve_followup_origin(existing, incoming)
        elif host_followup is not None:
            incoming.update(copy.deepcopy(host_followup))
        elif incoming.get("source") != "task_followup":
            incoming["source"] = "owner"
            incoming["followup_relation"] = {"kind": "independent", "revision": uuid.uuid4().hex}
        else:
            preserve_followup_origin(incoming, incoming)
        from ouroboros.consciousness_authority import stamp_schedule_writer
        from ouroboros.peer_letters import separate_work_refusal

        # The record seam: work a letter began writes no independent schedule (refused before stamp, audit and write).
        if relation_kind(incoming) == "independent" and (refusal := separate_work_refusal(writer_metadata,
                                                                                          "an independent schedule")):
            raise ScheduleRefused("letter_work_starts_no_separate_schedule", refusal)
        if existing is None:
            settle_trigger(None, incoming, incoming, host_watch)
            settle_switch(None, incoming, incoming)
            stamp_schedule_writer(incoming, writer_kind, writer_metadata, declare=declare,
                                  started_root=relation_kind(incoming) == "independent")
            incoming.setdefault("keep_awake", None)  # the choice was there; unsaid, the kind of the hour decides
        incoming["task"] = normalize_template(incoming)
        # An empty HTTP template defaults to text except when editing a task follow-up,
        # where only the locked row can tell a retime from a changed fallback.
        if default_task_text is not None and (existing is None or existing.get("kind") in {"note", "notify"}
                                              or not followup_definition(existing)):
            incoming["task"].setdefault("text", default_task_text)
        try:
            _require_template_effort(incoming["task"])  # refused before the audit intent: only an adoption may have changed
        except ScheduleRefused as refusal:
            raise ScheduleRefused(refusal.status, f"{refusal.message} {_ADOPTION_SAVED}" if adoption else refusal.message,
                                  audit_receipt={**refusal.audit_receipt, **(adoption or {})}) from refusal
        ignored_fields, cleared_context = [], False
        if text_supplier is not None:
            ignored_fields, cleared_context = preserve_replaced_template_facts(
                existing, incoming, recovered=recovered)
            _stamp_text_authors(existing, incoming, text_supplier, cleared_context=cleared_context)
        elif isinstance(origin := incoming.get("followup_origin"), dict) and origin.get("task_id"):
            # A host follow-up's text is its scheduling task's (the tool stamps it; an older template gains it).
            incoming["task"]["metadata"].setdefault("objective_author", {
                "kind": "task", "task_id": origin["task_id"]})
        # A resource default is independent of who supplies the text. It cannot fill a follow-up's missing proof.
        if new_resource_intent is not None and not followup_definition(existing or incoming):
            intent = (((existing.get("task") or {}).get("metadata") or {}).get("resource_intent")
                      if existing is not None else new_resource_intent)
            if intent is not None:
                incoming["task"]["metadata"].setdefault("resource_intent", copy.deepcopy(intent))
        action = "edit" if existing is not None else "create"
        audit = {
            "drive_root": root, "operation_id": uuid.uuid4().hex[:12],
            "actor": str(actor or "").strip() or "owner", "task_id": task_id,
            "action": action, "schedule_id": schedule_id,
            "reason": str(reason or "").strip() or f"schedule_{action}",
        }
        if refusal := _audit_intent_failure(existing, audit):
            raise ScheduleRefused(refusal.status, f"{refusal.message} {_ADOPTION_SAVED}" if adoption else refusal.message,
                                  audit_receipt={**refusal.audit_receipt, **(adoption or {})}) from refusal
        now = edit_time() if existing is not None else None
        if existing is not None:
            try:
                incoming = _merge_onto_current(existing, incoming, host_watch, now=now)
            except ScheduleRefused as refusal:
                # Every announced intent gets an outcome, including a refusal: a dangling intent reads as unaccounted.
                recorded = _store._audit_schedule_mutation(phase="outcome", result=refusal.status, before=existing, **audit)
                raise ScheduleRefused(refusal.status, f"{refusal.message} {_ADOPTION_SAVED}" if adoption else refusal.message,
                                      audit_receipt={**refusal.audit_receipt, "audit": "recorded" if recorded else "incomplete",
                                                      "operation_id": audit["operation_id"], **(adoption or {})}) from refusal
            if (text_supplier is not None and incoming.get("kind") != "notify"
                    and (cleared_context or _assignment_changed(existing, incoming))):
                _replace_assignment_words(existing, incoming, [], None)
        if existing is None and isinstance(continuation_of, dict):
            incoming["continuation_of"] = dict(continuation_of)
        _collapse_description_copies(incoming)
        if (existing is not None and fingerprint(existing) != fingerprint(incoming)
                and not (is_watch(incoming) and _is_consumed_once(incoming))):
            incoming.pop("hold", None)
        if existing is None:  # this writer's own citation, not one its run carried from earlier work
            keep_corpus_text(incoming, 0 if isinstance(writer_metadata, dict) and writer_metadata.get("owner_basis") else None)
        incoming.setdefault("enabled", True)
        incoming.setdefault("created_at", utc_now_iso())
        incoming["updated_at"] = utc_now_iso()
        with control_guard(root, incoming):
            view = policy_view(root, data, incoming)
            if view.get("hold"):
                incoming["followup_hold"] = view["hold"]
            incoming["followup_wait"] = view["wait"]
        incoming["next_run_at"] = incoming.get("next_run_at") or _schedule_next_run(incoming, base=now)
        data["tasks"] = [item for item in tasks if str(item.get("id") or "") != schedule_id] + [incoming]
        _write_scheduled_tasks(data, root)
        stored = _store._audit_schedule_mutation(phase="outcome", result="stored", before=existing, after=incoming, **audit)
        if not stored:
            log.error("schedule %s stored but its audit outcome is incomplete", schedule_id)
        return {**incoming, **(adoption or {}), "audit": "recorded" if stored
                and (adoption is None or adoption["adoption_audit"] == "recorded") else "incomplete",
                **({"ignored_fields": ignored_fields} if text_supplier is not None else {})}


def mutate_scheduled_task(action: str, schedule_id: str, *, reason: str,
                          actor: str, task_id: str = "",
                          drive_root: pathlib.Path | None = None,
                          expected_hold_id: str = "", relation: str = "", expected_assignment_revision: str = "",
                          writer_kind: str = "consciousness", writer_metadata: Any = None,
                          owned_by: Any = None, agent: bool = False, owner_door: bool = False,
                          history_only: bool = False) -> Dict[str, Any]:
    """Audit a locked schedule mutation, leaving admitted work alone. Only the gateway supplies ``owner_door``."""
    wanted, operation = str(schedule_id or "").strip(), str(action or "").strip().lower()
    root = pathlib.Path(drive_root or _store._queue().DRIVE_ROOT)
    outcome = _mutate_schedule_row(operation, wanted, reason=reason, actor=actor, task_id=task_id, root=root,
                                   expected_hold_id=expected_hold_id, relation=relation, writer_kind=writer_kind,
                                   writer_metadata=writer_metadata, owned_by=owned_by, agent=agent, owner_door=owner_door,
                                   expected_assignment_revision=expected_assignment_revision, history_only=history_only)
    if "schedule" in outcome:
        from ouroboros.utils import in_worker_process

        with nullcontext() if in_worker_process() else _store._queue()._queue_lock:
            outcome["running_or_queued"] = _store._schedule_running_or_queued(wanted, root)
    return outcome


def _mutate_schedule_row(operation, wanted, *, reason, actor, task_id, root, expected_hold_id, relation,
                         writer_kind, writer_metadata, owned_by, agent, owner_door, expected_assignment_revision, history_only):
    allowed = SCHEDULE_ACTIONS | {OWNER_ASSIGN_ACTION} if owner_door and not agent else SCHEDULE_ACTIONS
    if operation not in allowed:
        return {"ok": False, "changed": False, "status": "invalid_action",
                "schedule_id": wanted, "allowed": sorted(allowed), "audit": "not_written"}
    if not wanted:
        return {"ok": False, "changed": False, "status": "missing_schedule_id", "audit": "not_written"}
    if not str(reason or "").strip():
        return {"ok": False, "changed": False, "status": "reason_required",
                "schedule_id": wanted, "audit": "not_written"}
    from supervisor.followup_policy import control_guard, origin_of, policy_view, resolve_relation, restore_followup, relation_kind
    resolved = None
    if operation == "restore" and relation:
        observed = next((r for r in load_schedule_store(root)["tasks"] if r.get("id") == wanted), {})
        try:
            origin = origin_of(observed)
            resolved = (origin, resolve_relation(root, origin, relation, declared_by=task_id or actor))
        except ValueError as exc:
            return {"ok": False, "changed": False, "status": str(exc), "schedule_id": wanted,
                    "audit": "not_written"}
    adoption = None
    try:
        with schedule_table_transaction(root), ExitStack() as controls:
            data = load_schedule_store(root)
            current = next((item for item in data["tasks"] if str(item.get("id") or "") == wanted), None)
            if current is None or (owned_by is not None and not owned_by(current)):
                return {"ok": False, "changed": False, "status": "not_found",
                        "schedule_id": wanted, "audit": "not_written"}
            if operation == OWNER_ASSIGN_ACTION:
                revision = assignment_revision(current)
                if not revision or revision != expected_assignment_revision:
                    return {"ok": False, "changed": False, "status": "assignment_changed",
                            "schedule_id": wanted, "audit": "not_written",
                            "detail": "The confirmed schedule is no longer current. Review it again before taking over."}
            checked_at = datetime.now(timezone.utc) if history_only else None
            if history_only:
                eligible = operation == "restore" and finished(current, checked_at) and not relation
                if eligible and expected_hold_id:
                    eligible = (current.get("followup_hold") or {}).get("hold_id") == expected_hold_id
                elif eligible and withdrawal_restorable(current, checked_at):
                    controls.enter_context(control_guard(root, current))
                    eligible = not policy_view(root, data, current).get("hold")
                else:
                    eligible = False
                if not eligible:
                    return {"ok": False, "changed": False, "status": "restore_offer_changed", "schedule_id": wanted,
                            "detail": "This schedule changed since it was shown. Check its current actions.", "audit": "not_written"}
            adoption = _adopt_stored_row(root, data, current)
            exact = expected_hold_id or resolved or current.get("followup_hold")
            if operation == "restore" and not history_only and not exact and (not finished(current) or withdrawal_restorable(current)):
                controls.enter_context(control_guard(root, current))  # keep the policy observation through the write
                exact = policy_view(root, data, current).get("hold")
            if operation == "restore" and exact:  # refresh a new hold; only its observed ID can release it
                result = restore_followup(root, data, current, expected_hold_id=expected_hold_id,
                                          resolved=resolved, actor=actor, task_id=task_id, reason=reason,
                                          writer_kind=writer_kind, writer_metadata=writer_metadata, agent=agent)
                if adoption:
                    if not result["ok"]:
                        result.update(changed=True, detail=f"{result.get('detail') or result['status']} {_ADOPTION_SAVED}")
                    elif adoption["adoption_audit"] != "recorded":
                        result.update(ok=False, audit="incomplete", status="changed_audit_incomplete",
                                      detail="; ".join(p for p in (result.get("detail"), _ADOPTION_AUDIT_GAP) if p))
                    result.update(**adoption)
                return result
            before = dict(current)
            from supervisor.schedule_occurrence import remember_claim_basis

            remember_claim_basis(current)
            operation_id = uuid.uuid4().hex[:12]
            audit = {
                "drive_root": root, "operation_id": operation_id, "actor": actor,
                "task_id": task_id, "action": operation, "schedule_id": wanted, "reason": reason,
            }
            if refusal := _audit_intent_failure(before, audit):
                raise refusal
            detail = ""
            if operation == OWNER_ASSIGN_ACTION:
                status = "updated"
            elif operation == "disable":
                pause_schedule(current)
                status = "updated"
            elif operation == "delete":
                current.update(enabled=False, delete_requested_at=utc_now_iso(),
                               delete_requested_by=str(actor), delete_reason=str(reason)[:500])
                status = "withdrawn"
                detail = "removed after the retention window once its work has settled"
            elif finished(current) and not current.get("delete_requested_at"):
                status = "consumed_not_rearmed"
                detail = over_words(current) or "a one-shot that already fired is history; schedule a new run_at instead"
                detail += f". {_ADOPTION_SAVED}" if adoption else ""
            else:
                restore_schedule(current, now=checked_at)
                status = "updated"
            changed = status != "consumed_not_rearmed"
            if changed:
                _collapse_description_copies(current)
                from ouroboros.consciousness_authority import stamp_schedule_writer
                taking = operation == OWNER_ASSIGN_ACTION
                stamp_schedule_writer(current, "owner" if taking else writer_kind, None if taking else writer_metadata,
                                      started_root=relation_kind(current) == "independent", same_work=not taking,
                                      agent=agent, adopt=taking)
                current["updated_at"] = utc_now_iso()
                _write_scheduled_tasks(data, root)
            recorded = _store._audit_schedule_mutation(phase="outcome", result=status, before=before,
                                                       after=current, **audit)
            fully_recorded = recorded and (adoption is None or adoption["adoption_audit"] == "recorded")
            if changed and not fully_recorded:
                # A lost outcome record must not erase WHY the row is still not ready.
                detail = ((f"{detail}; " if detail else "") + (_ADOPTION_AUDIT_GAP if recorded
                          else "the change is durable; its audit outcome was not confirmed"))
            return {
                "ok": bool(changed and fully_recorded), "changed": changed or adoption is not None,
                "status": ("changed_audit_incomplete" if (changed and not fully_recorded) else status),
                "schedule_id": wanted, "operation_id": operation_id,
                "audit": "recorded" if fully_recorded else "incomplete",
                **({"detail": detail} if detail else {}),
                "schedule": lifecycle_receipt_row(current, agent=agent), **_declared_fact(current, agent=agent),
                **(adoption or {}),
            }
    except ScheduleRefused as exc:
        return {"ok": False, "changed": adoption is not None, "status": exc.status, "schedule_id": wanted,
                "detail": f"{exc.message} {_ADOPTION_SAVED}" if adoption else exc.message,
                **exc.audit_receipt, **(adoption or {})}
    except ScheduleStoreUnreadable as exc:
        status = "lock_timeout" if isinstance(exc, ScheduleLockTimeout) else "store_unreadable"
        return {"ok": False, "changed": False, "status": status,
                "schedule_id": wanted, "detail": str(exc), "audit": "not_written"}
