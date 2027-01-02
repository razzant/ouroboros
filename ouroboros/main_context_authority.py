"""Continuation views: the predecessor brief, the predecessor mind's notes, Main's copy.

Every consumer of a named predecessor — a Continue root, a delegated child, an
external work order — carries the same compact brief
(``project_helper_predecessor_authority``): identity and digest, status and cause,
the terminal notice, the owner's words verbatim and every omitted field with its
size, beside the exact reader of the complete record. The predecessor mind's
surviving authored notes travel separately, as one foldable conversation row after
the assignment (``predecessor_notes_message``), never inside the frozen Runtime
prefix. A fresh head an accepted late quiz answer started reads the asking task's
notes the same way, as information without authority (``late_answer_notes_message``).
No ancestor chain is walked: each successor reads its own predecessor through the
reader. Neither projection mutates canonical authority.
"""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from typing import Any, Dict, Optional

from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
from ouroboros.recorded_text import sha256_recorded
from ouroboros.store import StoreError
from ouroboros.utils import json_dumps_utf8

# The typed kinds of the notes rows (``_host_context_kind``): plain host prose rows
# the mind folds like any dialogue unit; the key never reaches the wire.
PREDECESSOR_NOTES_NAME = "predecessor_notes"
LATE_ANSWER_NOTES_NAME = "late_answer_asker_notes"
#: Task-result field naming the mind's surviving authored notes after its latest applied fold.
WORKING_NOTES_FIELD = "working_notes"
#: When that fold named them: the host's clock at the write, kept while the same notes stay named.
WORKING_NOTES_AT_FIELD = "working_notes_at"
_SOURCE_ERRORS = (OSError, ValueError, KeyError, TypeError, StoreError)


def project_helper_predecessor_authority(
    authority: Any, *, declared: bool = False,
) -> Dict[str, Any]:
    """Pure, idempotent brief of an envelope, or its declared-input reference.

    The existing contract normalizer handles legacy bodies. Keep its envelope
    kind: a bounded preview's wrapper can exceed the per-field wire allowance,
    and relabelling it would make a rebuild collapse the preview and its digest
    again. Answers, contracts and review history stay behind the exact reader.
    Omission sizes count serialized characters (without a string's quotes);
    old name-only omissions have unknown sizes, represented by null.

    The successor's startup materializes it, a delegated child's contract applies
    it after the parent contract spread, and direct work-order sessions apply it
    to their own contract, so every consumer receives the same brief. The brief
    does not carry the omitted evidence; its source names the reader for the
    full result.
    """
    if not isinstance(authority, Mapping) or not authority:
        return {}
    from ouroboros.contracts.task_contract import build_task_contract

    envelope = build_task_contract({"predecessor_authority": authority})["predecessor_authority"]
    # A named plan/review source gap is part of the reference itself: declared briefs keep it too.
    keep = {"kind", "source", "task_id", "previous_task_id", "authority_sha256", "authority_chars",
            "digest_semantics", "plan_review_source_gap"}
    if not declared:
        # Keep how the work ended and the owner's words; history stays at its source.
        keep.update({"status", "execution_status", "reason_code", "terminal_origin", "terminal_host_notice",
                     "outcome_axes",
                     "origin_message_text", "origin_message_ref"})
    prior = envelope.get("omitted_fields")
    omitted = {}
    if isinstance(prior, Mapping):
        omitted = copy.deepcopy(dict(prior))
    elif isinstance(prior, list):
        omitted = {key: None for key in prior if isinstance(key, str)}
    for key, value in envelope.items():
        if key not in keep and key != "omitted_fields":
            omitted[key] = len(json_dumps_utf8(value, ensure_ascii=False, sort_keys=True, default=str)) - (
                2 if isinstance(value, str) else 0)
    return {
        **{key: copy.deepcopy(value) for key, value in envelope.items() if key in keep},
        "omitted_fields": dict(sorted(omitted.items())),
    }


def _authority_identity(value: Any) -> str:
    if not isinstance(value, Mapping):
        return ""
    source = value.get("source")
    if isinstance(source, Mapping):
        source_id = str(source.get("task_id") or "").strip()
        if source_id:
            return source_id
        arguments = source.get("arguments")
        if isinstance(arguments, Mapping):
            source_id = str(arguments.get("task_id") or "").strip()
            if source_id:
                return source_id
    return str(value.get("task_id") or "").strip()


def _shown_elsewhere(text: str, representation: str, rule: str) -> Dict[str, Any]:
    return {"representation": representation, "chars": len(text),
            "sha256": sha256_recorded(text), "rule": rule}


def _assignment_form(value: Any) -> str:
    """The objective form ``build_task_contract`` stores (stripped), applied to both compared sides."""
    return str(value or "").strip()


def _composed_assignment_lead(objective: str, task: Mapping[str, Any]) -> bool:
    """The objective is the description an admitted task's text opens with, and only the host's own appended
    blocks follow it (``workspace_admission.description_then_host_blocks``)."""
    from ouroboros.workspace_admission import description_then_host_blocks

    description, text = task.get("description"), task.get("text")
    return (isinstance(description, str) and isinstance(text, str) and bool(_assignment_form(objective))
            and _assignment_form(objective) == _assignment_form(description)
            and description_then_host_blocks(description, text))


def _assignment_reference(objective: str, task: Mapping[str, Any]) -> Dict[str, Any]:
    """The objective as a reference to the assignment as a request actually delivers it.

    The opening assignment follows any leading host notice. It arrives whole or by its exact
    source pointer: a wake's observation (``context_input_selection.rescued_start`` at first
    build, ``loop_model_call._project_wake_input`` later), or an owner-Nano input
    (``context_input_selection.task_input_pointer``). This view precedes those decisions;
    an already-bound wake names its source (``consciousness_wake.bind_wake_observation``).
    """
    from ouroboros.consciousness_wake import WAKE_OBSERVATION_KEY

    rule = ("The objective is this task's opening assignment. If the input did not fit, the assignment "
            "points to its exact stored source. It is not repeated here.")
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    wake = metadata.get(WAKE_OBSERVATION_KEY)
    source = wake.get("source") if isinstance(wake, Mapping) else None
    if not isinstance(source, Mapping) or not isinstance(source.get("read"), Mapping):
        return _shown_elsewhere(objective, "assignment", rule)
    return {**_shown_elsewhere(objective, "assignment", rule + " This wake's complete observation is stored "
                               "at `source`, whichever way the turn delivers it."),
            "source": {key: copy.deepcopy(source[key]) for key in ("read", "sha256", "lines") if key in source}}


def _carried_beside_origin(corpus: Any, origin_ref: Any, origin_text: Any, *, typed_opening: Any = None
                           ) -> tuple[list, list]:
    """``(kept, folded)``: the rows of my human's a drafter carried (``metadata.owner_corpus``) and, apart from them,
    the ones this same projection already shows as ``task_authority_origin`` (whose reply the caller may still owe):
    the opening, and only where the record itself tells it is that row.
    A row that names an identity is the opening by the corpus's own identity (``owner_words._same_corpus_source``
    against the origin ref, as its producer ``carried_owner_corpus`` picks it): equal row keys, and where either
    side names a key the other lacks, never; without keys on both, the room, client id and time the older stamp
    names. A row naming no identity is the opening only as the one its record kept before identities
    (``owner_words._opening``). It is folded when its words are the ones shown there, or it has none (a file-only
    opening). Every other row stays whole under its own source, time and identity: a different message of equal
    words, a row whose relation to the origin the record cannot tell, and a neighbour that carries only files.
    The fold reads what this request renders and decides words alone: which files a work was given stays with
    ``mark_context_files`` and staging, whose older id fallback is not an identity here. A row kept is told by its
    recorded identity and shown as the host reads it (``answer_facts.unrecorded_entry_input``: a form kept as words
    without its typed fields is data, its card, values and files whole)."""
    from ouroboros.owner_words import _card_input_row, _opening, _same_corpus_source  # D03->D17 is lazy-only
    from ouroboros.answer_facts import OWNER_CARD_INPUT, unrecorded_entry_input

    origin = origin_ref if isinstance(origin_ref, Mapping) else {}
    shown = origin_text if isinstance(origin_text, str) and origin_text else None
    kept, folded = [], []
    for index, row in enumerate(corpus if isinstance(corpus, list) else []):
        if not isinstance(row, Mapping):
            continue
        words = str(row.get("content") or "").strip()
        if not (words or row.get("attachments")):
            continue
        named = any(row.get(key) for key in ("row_sha256", "client_message_id", "msg_id"))
        opening = bool(origin) and (_same_corpus_source(row, origin) if named
                                    else _opening(row, origin, first=index == 0))
        row = unrecorded_entry_input(row)
        if opening and _card_input_row(row):
            if (typed_opening and row.get("row_sha256") and row["row_sha256"] == origin.get("row_sha256")
                    and row.get("source") == OWNER_CARD_INPUT and typed_opening["source"] != OWNER_CARD_INPUT):
                folded.append(row)
                continue
            kept.append(copy.deepcopy(row))  # equal words do not cover a card's typed evidence
            continue
        # The shown typed opening also supersedes its own display-only corpus copy.
        if opening and (typed_opening or not words or (shown is not None and row.get("content") == shown)):
            folded.append(row)
            continue
        kept.append(copy.deepcopy(row))
    return kept, folded


def _letter_once(row: Mapping[str, Any], given: set) -> Mapping[str, Any]:
    """One row of my human's as this view gives it (``peer_letter_reply.with_letter_once``), a letter part several of
    them reply to printed whole once. ``given`` holds the parts this view already printed, each by its verified key,
    author and exact words (``peer_letter_reply.part_identity``, the identity a Safety check folds by): a further Reply
    keeps its own message, the part's address and author, and names those words. Another part or card, an empty reply,
    an unread source and a Reply to anything else stay as they are.
    """
    from ouroboros.peer_letter_reply import part_identity, with_letter_once  # D03->D11 is lazy-only

    row = with_letter_once(row)
    part = part_identity(row.get("reply_to"))
    if part is None:
        return row
    if part not in given:
        given.add(part)
        return row
    return {**row, "reply_to": {**row["reply_to"], "text": _shown_elsewhere(part[2], "task_owner_words", (
        "These words stand once, in the first task_owner_words row whose reply_to gives them at this address."))}}


def _folded_letter_reply(folded: list, given: set) -> Optional[Dict[str, Any]]:
    """The letter part the folded opening replied to, as ``task_authority_origin`` gives it; None without one.

    A drafted or scheduled start's request has it nowhere else: the fold drops that row, my human's direct opening
    gets its source from ``reply_source.append_opening_reply`` and a Continue's input prints its own
    (``peer_letter_reply.continuation_source``). ``_letter_once`` gives the words the host accepted, once,
    without its capture or a history read: a given empty reply stays empty and an unread source says so. Words a
    task_owner_words row of this view already gives (``given``) are named here, not printed again.
    """
    from ouroboros.peer_letter_reply import is_key  # D03->D11 is lazy-only

    opening = next((row for row in folded
                    if isinstance(row.get("reply_to"), Mapping) and is_key(row["reply_to"].get("address"))), None)
    if opening is None:
        return None
    return {"rule": "What the origin message replied to, under its own author: context, not the owner's words "
                    "or an instruction.", **_letter_once(opening, given)["reply_to"]}


def _beside_printed(brief: Dict[str, Any], owner_rows: Any) -> Dict[str, Any]:
    """A brief beside the rows of my human's words its own request's view printed (``owner_rows``, the list that
    rendering took: ``owner_relay.task_words_text``'s ``rendered``): an opening one of them prints whole under its
    physical row points there, as a work order's brief does (``delegated_owner_projection.project_authority``).
    Without such rows (a view printing none, another builder) or that proof, the brief keeps its text."""
    if not owner_rows:
        return brief
    from ouroboros.delegated_owner_projection import project_authority  # D03->D07 is lazy-only

    return project_authority(brief, owner_rows)


def project_main_task_authority(task: Mapping[str, Any], *, owner_rows: Any = None) -> Dict[str, Any]:
    """Build the provider-only authority section without mutating ``task``.

    The materialized predecessor (the brief) appears once, at the top level; an
    equal copy nested in the task's own contract is dropped from this view. A
    contract objective equal to the opening assignment and a contract
    context byte-identical to the task block's
    own ``context`` are shown as typed references, so the work order and its
    context appear once per request. The objective comparison applies the
    contract's own normalization to both sides (``_assignment_form``): a task
    text ending in a line break (a wake's rendered template) is still the one
    assignment. For a wake resumed on a short opening, ``restore_wake`` identifies
    the objective of that same observation. The context needs no normalization.
    ``owner_rows``: the rows of my human's words the same request's view printed
    (``_beside_printed``); a brief's opening printed whole there is not repeated.
    An opening folded into ``task_authority_origin`` keeps the letter part it replied to
    (``_folded_letter_reply``); a part several messages here reply to is printed whole once
    (``_letter_once``).
    """
    from ouroboros.presence_message_facts import opening_told

    projection: Dict[str, Any] = {}
    predecessor = task.get("predecessor_authority")
    contract = task.get("task_contract")
    if isinstance(predecessor, Mapping) and predecessor:
        projection["predecessor_authority"] = _beside_printed(project_helper_predecessor_authority(predecessor), owner_rows)
    if isinstance(contract, Mapping):
        projected_contract = copy.deepcopy(dict(contract))
        nested = projected_contract.get("predecessor_authority")
        if (isinstance(nested, Mapping) and isinstance(predecessor, Mapping)
                and _authority_identity(nested) == _authority_identity(predecessor)):
            projected_contract.pop("predecessor_authority", None)
        elif isinstance(nested, Mapping):
            projected_contract["predecessor_authority"] = _beside_printed(project_helper_predecessor_authority(nested),
                                                                          owner_rows)
        objective = projected_contract.get("objective")
        given = task.get("description") or task.get("text")  # as the task keeps it; its contract tells it (``with_told_objective``)
        given = given if _assignment_form(opening_told(task, given)) == objective else objective
        restored = task.get("_wake_assignment_sha256")
        if (isinstance(objective, str) and _assignment_form(objective)
                and (_assignment_form(given) == _assignment_form(task.get("text"))
                     or restored and sha256_recorded(objective) == restored)):
            projected_contract["objective"] = _assignment_reference(objective, task)
        elif isinstance(objective, str) and _composed_assignment_lead(given, task):
            projected_contract["objective"] = _shown_elsewhere(objective, "assignment_lead", (
                "The objective is the task description that precedes the host's workspace or attachment blocks "
                "in this task's opening assignment; when a tight start delivers a source pointer instead, it "
                "stands at that stored source. It is not repeated here."))
        context = projected_contract.get("context")
        if isinstance(context, str) and context and context == task.get("context"):
            projected_contract["context"] = _shown_elsewhere(context, "task_context", (
                "The caller's context is the `context` field of the task block above; it is not repeated here."))
        projection["task_contract"] = projected_contract
    origin_ref = task.get("origin_message_ref")
    origin_text = task.get("origin_message_text")
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    snapshot = metadata.get("origin_message_snapshot")
    opening = {}
    if isinstance(origin_ref, Mapping) and origin_ref:
        from ouroboros.project_dialogue import opening_input, opening_words

        if typed := opening_input(None, None, retained=snapshot.get("input") if isinstance(snapshot, Mapping) else None):
            opening = opening_words({"ref": dict(origin_ref), "text": origin_text, "source_input": typed})
        projection["task_authority_origin"] = {
            "ref": copy.deepcopy(dict(origin_ref)),
            **({"input": opening} if opening.get("source") == "owner_forward" else  # its content holds the words, marked
               {"display_text": origin_text, "input": opening} if opening else
               {"text": origin_text} if isinstance(origin_text, str) and origin_text else {}),
        }
    # A drafter or the schedule's host-owned definition supplies these words separately from the objective.
    author = metadata.get("objective_author") if isinstance(metadata.get("objective_author"), Mapping) else {}
    carried, folded = _carried_beside_origin(metadata.get("owner_corpus"), origin_ref, origin_text,
                                             typed_opening=opening)
    given: set = set()  # the letter parts this view printed whole (``_letter_once``)
    if carried and (author.get("kind") == "task" or metadata.get("schedule_id")):
        from ouroboros.dialogue_provenance import PROGRAM_REPLY_SOURCES
        from ouroboros.owner_relay import mark_context_files  # D03->D01 is lazy-only

        # A message carried beside the one this work answers keeps its files named, not given.
        mark_context_files([(row, row) for row in carried if row.get("attachments")],
                           origin_ref if isinstance(origin_ref, Mapping) else {})
        for row in carried:
            target = row.get("reply_to")
            if isinstance(target, Mapping) and target.get("program_source") in PROGRAM_REPLY_SOURCES:
                row["reply_to"] = {key: target[key] for key in ("address", "program_source") if key in target}
        projection["task_owner_words"] = {"carried_by": str(author.get("task_id") or ""),
                                          "rows": [_letter_once(row, given) for row in carried]}
    # A Continue's input prints its opening's source itself; a drafted or scheduled start has it only here.
    if folded and (author.get("kind") == "task"
                   or (metadata.get("schedule_id") and author.get("kind") != "continuation")):
        if reply := _folded_letter_reply(folded, given):
            projection["task_authority_origin"]["reply_to"] = reply
    if metadata.get("schedule_id") or (author.get("kind") == "continuation" and metadata.get("continuation")):
        from ouroboros.owner_words import PRIOR_ASSIGNMENT_SOURCE, SCHEDULE_FIELD, render_schedule_text, task_schedule_items

        # A fresh occurrence has the materialized items; Continue keeps that scoped view in its sealed corpus.
        schedule = {SCHEDULE_FIELD: metadata.get("owner_corpus")} if author.get("kind") == "continuation" else task
        history = [row for row in task_schedule_items(schedule) if row.get("supplier") == PRIOR_ASSIGNMENT_SOURCE]
        if history:
            projection["prior_schedule_sources"] = render_schedule_text(history, audience="root")
    if isinstance(task.get("authority_historical_gaps"), list):
        projection["authority_historical_gaps"] = copy.deepcopy(task["authority_historical_gaps"])
    return projection


def _materialized_predecessor(task: Mapping[str, Any]) -> str:
    """The predecessor a task's own start materialized (the exact host-issued pointer), else ``""``."""
    authority = task.get("predecessor_authority")
    source = authority.get("source") if isinstance(authority, Mapping) else None
    owner = str(source.get("task_id") or "") if isinstance(source, Mapping) else ""
    from ouroboros.agent_startup_checks import valid_task_result_authority_source

    return owner if valid_task_result_authority_source(source, owner) else ""


def retained_reader(drive_root: Any, owner: str, ref: Mapping[str, Any]) -> Dict[str, Any]:
    """The ``read_file`` call that returns task ``owner``'s retained handle ``ref`` from any task: the handle's own
    ``artifact_store`` recipe is scoped to ``owner``, so its runtime path is named instead (the notes rows here and
    the room view's line of an earlier work name a task's notes by it)."""
    from ouroboros.artifacts import task_artifact_dir_path

    path = task_artifact_dir_path(drive_root, owner, create=False) / str(ref["path"])
    return {"tool": "read_file", "arguments": {"root": "runtime_data", "path": str(path)}}


def _kept_notes(drive_root: Any, owner: str, saved: Mapping[str, Any], *, cleared_is_final: bool = False) -> Any:
    """``(texts, exact source)`` of the notes task ``owner``'s result ``saved`` names, ``None`` when
    it kept none, or the error that stopped the search of its chat log.

    The notes are the actor capsules still in its view after its latest applied fold
    (``WORKING_NOTES_FIELD``, ``publish_working_notes``) — every note its mind authored and kept,
    in order; on records written before that field, the capsules of its selected review-history
    view, else its authored narrative stored beside the result or in the chat log
    (``project_dialogue.resolve_legacy_continuation_narrative``). ``cleared_is_final``: a field
    that fold cleared stays cleared, so no older account returns in place of notes the mind
    retired. A named source that cannot be read raises.
    """
    from ouroboros import review_history_view as view
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.project_dialogue import continuation_narrative_is_valid, resolve_legacy_continuation_narrative

    reader = f"get_task_result(task_id={owner!r}, include_authority=True)"

    def source(ref: Mapping[str, Any], field: str) -> str:
        # The immutable handle belongs to owner, not the receiving task's artifact_store.
        read = retained_reader(drive_root, owner, ref)
        return (f"{reader} -> {field}; read from this task with {json.dumps(read, sort_keys=True)}; "
                f"original task-local reference (its relative reader is scoped to {owner}): "
                f"{json.dumps(ref, ensure_ascii=False, sort_keys=True)}")

    working = saved.get(WORKING_NOTES_FIELD)
    if isinstance(working, Mapping) or (cleared_is_final and working is not None):
        texts = [str(text) for text in json.loads(read_actor_source_bytes(drive_root, owner, working))["notes"]]
        return texts, source(working, WORKING_NOTES_FIELD)
    if cleared_is_final and WORKING_NOTES_FIELD in saved:
        return None
    selection = saved.get(view.SELECTED_VIEW_FIELD)
    if selection:
        record = view.load_review_history_view(selection, lambda ref: read_actor_source_bytes(drive_root, owner, ref))
        return ([capsule["content"][0]["text"] for capsule in view.selected_actor_capsules(record)],
                source(selection["source_ref"], view.SELECTED_VIEW_FIELD))
    narrative = saved.get("continuation_narrative")
    if continuation_narrative_is_valid(narrative, owner):
        return [str(narrative["text"])], f"{reader} -> continuation_narrative"
    try:  # a record earlier versions wrote only to the chat log, read by its exact task identity
        legacy = resolve_legacy_continuation_narrative(
            drive_root, owner, {"kind": "task_result", "task_id": owner, "reader": "get_task_result"})
    except _SOURCE_ERRORS as exc:
        return exc
    if not continuation_narrative_is_valid(legacy, owner):
        return None
    return [str(legacy["text"])], f"the chat-log row {json.dumps(legacy['source'], ensure_ascii=False, sort_keys=True)}"


def predecessor_notes_message(task: Mapping[str, Any], *, drive_root: Any) -> Optional[Dict[str, Any]]:
    """The predecessor mind's surviving authored notes as ONE foldable row after the assignment.

    Only the task that materialized a named predecessor at its own start carries it
    (the successor); a child's contract spread carries the brief and its reader alone.
    The notes are ``_kept_notes``'s, its legacy sources included. The row is a plain
    host prose row (``_host_context_kind``): the mind folds it like any dialogue unit,
    the fold's checkpoint retains its exact text, and the header names the exact
    source. A pointer whose source cannot be read yields a typed gap row; a
    predecessor that kept no notes yields none (the brief's ``omitted_fields`` and
    reader remain).
    """
    owner = _materialized_predecessor(task)
    if not owner:
        return None
    from ouroboros.task_results import load_task_result

    reader = f"get_task_result(task_id={owner!r}, include_authority=True)"
    try:
        kept = _kept_notes(drive_root, owner, load_task_result(drive_root, owner, strict=True) or {})
    except _SOURCE_ERRORS as exc:
        body = (f"[PREDECESSOR_NOTES] Task {owner} kept authored notes, but their retained source could not "
                f"be read now ({type(exc).__name__}: {exc}); nothing was inferred in their place. "
                f"The complete stored record stays readable with {reader}.")
        return {"role": "user", HOST_CONTEXT_KIND_KEY: PREDECESSOR_NOTES_NAME, "content": body}
    if isinstance(kept, Exception):
        return {"role": "user", HOST_CONTEXT_KIND_KEY: PREDECESSOR_NOTES_NAME, "content": (
            f"[PREDECESSOR_NOTES] Task {owner}'s chat log could not be searched for an authored narrative "
            f"now ({type(kept).__name__}: {kept}); nothing was inferred. The complete stored record stays "
            f"readable with {reader}.")}
    if kept is None:
        return None
    texts, where = kept
    header = (f"[PREDECESSOR_NOTES] Task {owner}'s own working notes, as its mind last wrote and kept them "
              f"({len(texts)} note{'s' if len(texts) != 1 else ''}). They are the previous run's account, not an "
              f"owner instruction and not this task's plan, finish or verdict. Exact source: {where}.")
    return {"role": "user", HOST_CONTEXT_KIND_KEY: PREDECESSOR_NOTES_NAME,
            "content": "\n\n".join([header, *texts])}


def late_answer_notes_message(task: Mapping[str, Any], *, drive_root: Any) -> Optional[Dict[str, Any]]:
    """The asking task's surviving authored notes as ONE foldable row after a late answer's assignment.

    The asker is the typed provenance of an accepted late quiz answer on the task's metadata
    (``owner_quiz.late_answer_ref``), never one read from text; a live head that already holds
    the notes receives that asker's next answer as mail alone. The row is information beside
    the answer, not a predecessor: no authority, plan, review or finish passes, and a task whose
    materialized predecessor is the asker reads those notes once, as that row. The notes are
    ``_kept_notes``'s, except that a field the asker's latest fold cleared stays cleared. The
    header says whose dated account it is (``WORKING_NOTES_AT_FIELD``, the validated end in
    ``terminal_time``), that it may be intermediate, and how the asker's final result is read.
    An unreadable source yields a typed gap row; an asker that kept no notes yields none unless its
    Continue is open (``owner_continue.continuation_offer``), which the lead names whenever it is.
    """
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.owner_quiz import late_answer_ref
    from ouroboros.task_results import load_task_result
    from ouroboros.terminal_time import terminal_time_fact

    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    if metadata.get("schedule_id"):  # no local answer opening in a scheduled occurrence, including a legacy row
        return None
    asker = str((late_answer_ref(metadata.get("late_answer")) or {}).get("task_id") or "")
    if not asker or asker in {str(task.get("id") or ""), _materialized_predecessor(task)}:
        return None
    reader = f"get_task_result(task_id={asker!r}, include_authority=True)"
    lead = f"[ASKER_NOTES] Task {asker} asked the question this late answer answers"

    def row(content: str) -> Dict[str, Any]:
        return {"role": "user", HOST_CONTEXT_KIND_KEY: LATE_ANSWER_NOTES_NAME, "content": content}

    try:
        saved = load_task_result(drive_root, asker, strict=True) or {}
    except _SOURCE_ERRORS as exc:
        return row(f"{lead}; its stored result could not be read now ({type(exc).__name__}: {exc}), so whether "
                   f"it kept working notes is unknown and nothing was inferred. Its reader is {reader}.")
    offer = continuation_offer(saved, asker) if saved else {}
    if offer.get("eligible"):  # it stopped with work left: its Continue may still resume it
        lead += f"; its Continue is open ({offer['cause']}; continue_task)"
    try:
        kept = _kept_notes(drive_root, asker, saved, cleared_is_final=True)
    except _SOURCE_ERRORS as exc:
        return row(f"{lead}. It kept authored notes, but their retained source could not be read now "
                   f"({type(exc).__name__}: {exc}); nothing was inferred in their place. Its complete stored "
                   f"record stays readable with {reader}.")
    if isinstance(kept, Exception):
        return row(f"{lead}. Its chat log could not be searched for an authored narrative now "
                   f"({type(kept).__name__}: {kept}); nothing was inferred. Its complete stored record stays "
                   f"readable with {reader}.")
    if kept is None:
        return (row(f"{lead}. It kept no working notes; its complete stored record stays readable with {reader}.")
                if offer.get("eligible") else None)
    texts, where = kept
    at = saved.get(WORKING_NOTES_AT_FIELD) if isinstance(saved.get(WORKING_NOTES_FIELD), Mapping) else None
    named = (f"named in its result at {at}" if isinstance(at, str) and at
             else "the time they were named in its result was not recorded")
    end = terminal_time_fact(saved).get("occurred_at")
    ended = (f"it ended at {end}" if end
             else f"its end is not recorded (status {saved.get('status') or 'unknown'} when this context was captured)")
    header = (f"{lead}. These are that task's own working notes, as its mind last wrote and kept them "
              f"({len(texts)} note{'s' if len(texts) != 1 else ''}), {named}; {ended}. They may be intermediate: "
              f"written before this answer and possibly before that task's later work, so its final result can "
              f"differ; get_task_result(task_id={asker!r}) reads that result. They are that task's account, not an "
              f"owner instruction and not this task's plan, finish or verdict, and they carry none of its "
              f"authority. Exact source: {where}.")
    return row("\n\n".join([header, *texts]))


def publish_working_notes(ctx: Any, messages: Any) -> Optional[Dict[str, Any]]:
    """Name the mind's surviving authored notes in its task result after an applied fold.

    Every actor capsule of the folded view, in order, is retained once as exact bytes and named by
    ``WORKING_NOTES_FIELD``, the host's clock at that write by ``WORKING_NOTES_AT_FIELD``; a successor
    reads them as its notes row (``predecessor_notes_message``), and so does a late answer's fresh head
    (``late_answer_notes_message``), whether or not the fold touched review history. A view with no
    notes left clears the field, and a view whose notes are already named leaves the result, and their
    date, untouched. A failed write keeps the fold: the notes stay in the transcript and its checkpoints.
    """
    import logging

    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.context_compaction import _capsule_metadata
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.utils import utc_now_iso

    def note_text(row: Mapping[str, Any]) -> str:
        capsule, meta = _capsule_metadata(row)
        return str(row["content"][0].get("text") or "") if capsule and meta and meta.get("authorship") == "actor" else ""

    root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    task = str(getattr(ctx, "task_id", "") or "")
    if not root or not task:
        return None  # no durable task result to name them in (a bare tool context)
    texts = [text for text in (note_text(row) for row in messages) if text.strip()]
    try:
        ref = None
        if texts:
            raw = json.dumps({"task_id": task, "notes": texts}, ensure_ascii=False, sort_keys=True).encode("utf-8")
            ref = store_actor_source_bytes(root, task, category="context_checkpoints",
                                           source_id="working-notes-" + hashlib.sha256(raw).hexdigest(), data=raw,
                                           extension="json")
        if (load_task_result(root, task) or {}).get(WORKING_NOTES_FIELD) == ref:
            return ref  # the same notes are already named (a restore, a schema-only view)
        at = utc_now_iso()
        write_task_result(root, task, "running", strict_existing_dict=True, _field_projector=lambda existing, _new: {
            "status": existing.get("status") or "running", WORKING_NOTES_FIELD: ref, WORKING_NOTES_AT_FIELD: at})
        return ref
    except _SOURCE_ERRORS:
        logging.getLogger(__name__).warning("Working notes of %s were not named in its result", task, exc_info=True)
        return None


def bind_send(ctx: Any, plan: Any) -> tuple[str, str | None] | None:
    """Strict send binding for ``_dispatch_round_model``. Records a pre-dispatch pin refusal as an unsent failure
    instead of letting ``ConnectionUnavailable`` escape the round as an unhandled exception."""
    from ouroboros.compatible_profiles import (
        _exclusion_role, _has_unsettled_wait, _ignored_switch_stands, _live_followed_configured, _pin_retry_after_held, _plan_pin_bound, _plan_pin_matches, _record_recovery_scope, _same_route_dest, adopted_fallback_pin, carried_excluded_pin,
        carried_ignored_slot, carry_excluded_pin, exclusion_stands, is_adopted_fallback, merge_exclusions,
        pin_is_excluded, remember_adopted_fallback_pin, same_route_binding, settings_pin, unsettled_provisional_pin,
    )
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_claudexor_inputs import adopted_verified_pin_ok, pending_settlement_or_recovery, resolve_adopted_foreign_pin
    from ouroboros.llm_route_options import followed_route_moved, slot_foreign_account, verified_retry_pin_stands
    from ouroboros.model_slots import kept_route_binding, route_binding, task_model_role
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope
    from ouroboros.supervisor_route import supervisor_binding
    from ouroboros.window_learning import sent_as

    task = {"model_role": getattr(ctx, "model_role", ""), "task_metadata": getattr(ctx.tools._ctx, "task_metadata", {})}
    _record_recovery_scope(ctx.tools._ctx, getattr(ctx, "accumulated_usage", None), getattr(ctx, "round_idx", None))
    overrides = getattr(current_model_wait(), "overrides", None) or {}
    checked, carried, follows_role, overridden = getattr(ctx, "checked_account", None), None, "", False
    route = (ctx.active_model, bool(ctx.active_use_local))
    with live_route_scope():
        try:
            from ouroboros.provider_models import provider_for_model
            cognitive, sup_role = supervisor_binding(task)
            follows_role = str((cognitive or {}).get("follows_role") or "")
            role = task_model_role(task, context_fit_plan=plan)
            overridden = role in overrides
            plan_matches = (plan is not None and not bool(ctx.active_use_local)
                            and hasattr(plan, "account_pin") and plan.account_pin is not None and _plan_pin_bound(plan)
                            and not getattr(plan, "account_pin_unverified", False)
                            and (not getattr(plan, "model", "") or _same_route_dest((plan.model, False), route))
                            and (not getattr(plan, "model_role", "") or plan.model_role == role)
                            and (str(getattr(plan, "provider", "") or "") == "claudexor"
                                 or (not getattr(plan, "provider", "") and provider_for_model(ctx.active_model, use_local=False) == "claudexor")))
            plan_pin = str(plan.account_pin) if plan_matches else None
            plan_prov = bool(plan_matches and getattr(plan, "account_pin_provisional", False))
            checked_is_prov = bool(getattr(checked, "unsettled_provisional", False))
            checked_prov = checked_is_prov or plan_prov
            prov_pin = str(checked) if checked_is_prov else (plan_pin if plan_prov else None)
            prov_restore = bool(getattr(checked, "restore_none", True)) if checked_is_prov else True

            class _StrictBind(Exception):
                pass

            def _ensure_prov_pin(res_role: str, res_acct: Any, *, wrap_none: bool = False, inherited_sup: bool = False) -> tuple[str, Any]:
                if not checked_prov:
                    return res_role, res_acct
                if res_acct is not None:
                    eff = str(res_acct)
                else:
                    lookup = follows_role if (inherited_sup and follows_role) else res_role
                    live_p = kept_route_binding(*route, lookup, overrides=overrides)
                    if not live_p:
                        ctx.checked_account = None
                        if pending_settlement_or_recovery(current_model_wait(), ctx.tools._ctx, res_role, lookup, route, carried_ignored_slot(ctx.tools._ctx, res_role, reconcile=False), getattr(ctx, "llm", None), overridden=overridden):
                            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=res_role)
                        raise _StrictBind(lookup)
                    eff = str(live_p[2])
                if eff != prov_pin or (plan_pin is not None and eff != plan_pin):
                    ctx.tools._ctx._account_fit_drifted = True
                    ctx.checked_account = None
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=res_role)
                if wrap_none and (res_acct is None or inherited_sup) and not overridden:
                    bound_pin = settings_pin(
                        prov_pin, (*route, prov_pin),
                        restore_none=(False if inherited_sup else prov_restore),
                        ignored_slot=carried_ignored_slot(ctx.tools._ctx, res_role, reconcile=False),
                        acting_pin=True)
                    ctx.checked_account = bound_pin
                    return res_role, bound_pin
                return res_role, res_acct

            if not overridden:
                from ouroboros.compatible_profiles import _plan_is_unverified
                carried = carried_excluded_pin(ctx.tools._ctx, role, route)
                role_ig = carried_ignored_slot(ctx.tools._ctx, role, reconcile=False)
                if role in (getattr(ctx.tools._ctx, "_unsettled_busy_entries", None) or {}):
                    if (prov := unsettled_provisional_pin(ctx.tools._ctx, role, route, reconcile=False)) is None or _pin_retry_after_held(ctx.tools._ctx, route, str(prov)):
                        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    _ensure_prov_pin(role, prov)
                    if ((checked is not None and not checked_is_prov and str(prov) != str(checked))
                            or (plan_pin is not None and str(prov) != plan_pin)):
                        ctx.tools._ctx._account_fit_drifted = True
                        ctx.checked_account = None
                        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    ctx.checked_account = prov
                    return role, prov
                if (getattr(ctx, "transport_continuation", None) is None and checked is not None
                        and not checked_prov and not pin_is_excluded(role, route, checked, role_ig)
                        and (verified_retry_pin_stands(checked, role)
                             or (getattr(checked, "settings_binding", None) is not None and exclusion_stands(checked, role)))):
                    if _plan_is_unverified(ctx.tools._ctx, role, route) or (plan_pin is not None and not _plan_pin_matches(plan, str(checked))):
                        ctx.tools._ctx._account_fit_drifted = True
                        ctx.checked_account = None
                        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    return role, checked
                if (checked is None or checked_prov) and carried is not None and not pin_is_excluded(role, route, carried, role_ig) and exclusion_stands(carried, role):
                    _ensure_prov_pin(role, carried)
                    if _plan_is_unverified(ctx.tools._ctx, role, route) or (plan_pin is not None and not _plan_pin_matches(plan, str(carried))):
                        ctx.tools._ctx._account_fit_drifted = True
                        ctx.checked_account = None
                        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    ctx.checked_account = carried
                    return role, carried
                if checked_is_prov:
                    checked = ctx.checked_account = None
            active_ignored = merge_exclusions(
                getattr(checked, "ignored_slot", ()),
                () if overridden else merge_exclusions(getattr(carried, "ignored_slot", ()), carried_ignored_slot(ctx.tools._ctx, role, reconcile=False)))
            bound = sent_as(ctx, ctx.tools, plan)
            role, account = bound["model_role"], bound["credential_profile_id"]
            inherited = bool(account is not None and not overridden and role == sup_role and follows_role)
            if ((account is None or inherited) and getattr(ctx, "transport_continuation", None) is None
                    and getattr(checked, "verified_retry", False)):
                ctx.checked_account = None
                if (role.startswith("fallback:") and (plan_pin is None or str(checked) == plan_pin)
                        and adopted_verified_pin_ok(ctx.tools._ctx, role, _exclusion_role(active_ignored, role), ctx.active_model, bool(ctx.active_use_local), str(checked), active_ignored)):
                    return role, settings_pin(str(checked), (*route, str(checked)), restore_none=bool(getattr(checked, "restore_none", False)), ignored_slot=active_ignored, acting_pin=True)
                adopted_same = (role.startswith("fallback:") and is_adopted_fallback(ctx.tools._ctx, role, ctx.active_model, bool(ctx.active_use_local))
                                and same_route_binding(kept_route_binding(*route, role), (*route, str(checked))))
                if (role.startswith("fallback:") and not adopted_same) or followed_route_moved(ctx.tools._ctx, getattr(ctx, "llm", None), ignored_slot=active_ignored, reconcile=False):
                    carry_excluded_pin(ctx.tools._ctx, role, route, checked)
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if getattr(checked, "settings_binding", None) is None:
                    return role, str(checked)
                foreign = slot_foreign_account(_exclusion_role(active_ignored, role), ctx.active_model, bool(ctx.active_use_local))
                if foreign:
                    pin = str(checked)
                elif inherited:
                    pin = account
                elif (live_v := kept_route_binding(ctx.active_model, ctx.active_use_local, role)):
                    pin = live_v[2]
                elif pending_settlement_or_recovery(current_model_wait(), ctx.tools._ctx, role, role, route, active_ignored, getattr(ctx, "llm", None), overridden=overridden):
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                else:
                    pin = route_binding(ctx.active_model, ctx.active_use_local, role)[2]
                if pin != str(checked) or pin_is_excluded(role, route, pin, active_ignored) or (plan_pin is not None and not _plan_pin_matches(plan, pin)):
                    if plan_pin is not None and not _plan_pin_matches(plan, pin): ctx.tools._ctx._account_fit_drifted = True
                    if not pin_is_excluded(role, route, checked, active_ignored):
                        carry_excluded_pin(ctx.tools._ctx, role, route, checked)
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                return role, settings_pin(pin, (ctx.active_model, bool(ctx.active_use_local), pin),
                                          restore_none=bool(getattr(checked, "restore_none", False)),
                                          ignored_slot=active_ignored)
            if inherited and checked is not None and str(account) != str(checked) and not slot_foreign_account(_exclusion_role(active_ignored, role), ctx.active_model, bool(ctx.active_use_local)):
                ctx.checked_account = None
                carry_excluded_pin(ctx.tools._ctx, role, route, checked)
                if (episode := getattr(ctx, "transport_continuation", None)) is not None:
                    episode.continuation_granted = False
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if followed_route_moved(ctx.tools._ctx, getattr(ctx, "llm", None), ignored_slot=active_ignored, reconcile=False):
                episode = getattr(ctx, "transport_continuation", None)
                if episode is not None and getattr(episode, "probe_binding", None):
                    episode.continuation_granted = False
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if ((account is None and getattr(checked or carried, "settings_binding", None) is not None)
                        or (inherited and (checked is not None or carried is not None))):
                    carry_excluded_pin(ctx.tools._ctx, role, route, checked or carried)
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if account is None:
                    route_binding(ctx.active_model, ctx.active_use_local, role)
                    if not role.startswith("fallback:") and (
                            (provider_for_model(ctx.active_model, use_local=bool(ctx.active_use_local)) == "claudexor"
                             and _live_followed_configured(ctx.tools._ctx))
                            or isinstance(getattr(ctx.tools._ctx, "_primary_trial_follows", None), tuple)):
                        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if (account is None or inherited) and active_ignored:
                foreign = slot_foreign_account(_exclusion_role(active_ignored, role), ctx.active_model, bool(ctx.active_use_local), any_dest=is_adopted_fallback(ctx.tools._ctx, role, ctx.active_model, bool(ctx.active_use_local)))
                keep_checked = (checked is not None and (not inherited or foreign) and not pin_is_excluded(role, route, checked, active_ignored)
                                and getattr(checked, "settings_binding", None) is not None
                                and _same_route_dest(checked.settings_binding, route))
                keep_carried = (not keep_checked and foreign and carried is not None and not pin_is_excluded(role, route, carried, active_ignored))
                a_pin = adopted_fallback_pin(ctx.tools._ctx, role, route) if not overridden else None
                keep_adopted = (not keep_checked and not keep_carried and foreign and a_pin is not None and not pin_is_excluded(role, route, a_pin, active_ignored))
                busy_role = role in (getattr(ctx.tools._ctx, "_unsettled_busy_entries", None) or {})
                if foreign and not keep_checked and not keep_carried and not keep_adopted and not inherited and is_adopted_fallback(ctx.tools._ctx, role, ctx.active_model, bool(ctx.active_use_local)):
                    if (rec_pin := resolve_adopted_foreign_pin(current_model_wait(), ctx.tools._ctx, role, ctx.active_model, bool(ctx.active_use_local), active_ignored, plan_pin=plan_pin)) is not None:
                        a_pin, keep_adopted = rec_pin, True
                        active_ignored = merge_exclusions(active_ignored, () if overridden else carried_ignored_slot(ctx.tools._ctx, role, reconcile=False))
                if keep_checked:
                    pin = str(checked)
                elif keep_carried:
                    pin = str(carried)
                elif keep_adopted:
                    pin = a_pin
                elif inherited:
                    pin = account
                elif (live_b := kept_route_binding(ctx.active_model, ctx.active_use_local, role)):
                    pin = live_b[2]
                elif pending_settlement_or_recovery(current_model_wait(), ctx.tools._ctx, role, role, route, active_ignored, getattr(ctx, "llm", None), overridden=overridden):
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                else:
                    pin = route_binding(ctx.active_model, ctx.active_use_local, role)[2]
                if pin_is_excluded(role, route, pin, active_ignored) or (not keep_checked and not keep_carried and not keep_adopted and (busy_role or _ignored_switch_stands(role, active_ignored))):
                    if a_pin is not None and not pin_is_excluded(role, route, a_pin, active_ignored):
                        pin = a_pin
                    elif pending_settlement_or_recovery(current_model_wait(), ctx.tools._ctx, role, role, route, active_ignored, getattr(ctx, "llm", None), overridden=overridden):
                        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    else:
                        raise ConnectionUnavailable(ctx.active_model[:120], "account_pinned_on_another_engine")
                src = checked if getattr(checked, "ignored_slot", ()) else carried
                wrapped = settings_pin(pin, (ctx.active_model, bool(ctx.active_use_local), pin),
                                       restore_none=(False if inherited else (True if src is None else bool(getattr(src, "restore_none", False)))),
                                       ignored_slot=active_ignored, acting_pin=True)
                _ensure_prov_pin(role, wrapped)
                if plan_pin is not None and not overridden and not _plan_pin_matches(plan, str(wrapped)):
                    ctx.tools._ctx._account_fit_drifted = True
                    ctx.checked_account = None
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                ctx.checked_account = wrapped
                carry_excluded_pin(ctx.tools._ctx, role, route, wrapped)
                return role, wrapped
            if account is None and not overridden and is_adopted_fallback(ctx.tools._ctx, role, ctx.active_model, bool(ctx.active_use_local)):
                if role in (getattr(ctx.tools._ctx, "_unsettled_busy_entries", None) or {}):
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if slot_foreign_account(role, ctx.active_model, bool(ctx.active_use_local), any_dest=True):
                    if (a_pin := resolve_adopted_foreign_pin(current_model_wait(), ctx.tools._ctx, role, ctx.active_model, bool(ctx.active_use_local), active_ignored, plan_pin=plan_pin)) is not None:
                        wrapped = settings_pin(a_pin, (*route, a_pin), restore_none=True, ignored_slot=carried_ignored_slot(ctx.tools._ctx, role, reconcile=False), acting_pin=True)
                        _ensure_prov_pin(role, wrapped)
                        if _plan_is_unverified(ctx.tools._ctx, role, route) or (plan_pin is not None and not _plan_pin_matches(plan, str(wrapped))):
                            ctx.tools._ctx._account_fit_drifted = True
                            ctx.checked_account = None
                            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                        ctx.checked_account = wrapped
                        return role, wrapped
                elif (live := kept_route_binding(*route, role)):
                    _ensure_prov_pin(role, live[2])
                    if _plan_is_unverified(ctx.tools._ctx, role, route):
                        ctx.tools._ctx._account_fit_drifted = True
                        ctx.checked_account = None
                        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    if plan_pin is not None:
                        if not _plan_pin_matches(plan, str(live[2])):
                            ctx.tools._ctx._account_fit_drifted = True
                            ctx.checked_account = None
                            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                        remember_adopted_fallback_pin(ctx.tools._ctx, role, route, live[2])
                        wrapped_live = settings_pin(
                            live[2], (*route, live[2]), restore_none=True,
                            ignored_slot=carried_ignored_slot(ctx.tools._ctx, role, reconcile=False), acting_pin=True)
                        ctx.checked_account = wrapped_live
                        return role, wrapped_live
                    remember_adopted_fallback_pin(ctx.tools._ctx, role, route, live[2])
            if not checked_prov and not overridden and not ctx.active_use_local and (account is None or inherited):
                lookup = follows_role if (inherited and follows_role) else role
                if _plan_is_unverified(ctx.tools._ctx, role, route):
                    if account is None:
                        route_binding(*route, lookup, overrides=overrides)
                    ctx.tools._ctx._account_fit_drifted = True
                    ctx.checked_account = None
                    raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                if plan_pin is not None:
                    from ouroboros.compatible_profiles import _plan_pin_matches
                    live_u = kept_route_binding(*route, lookup, overrides=overrides)
                    eff_u = str(account) if account is not None else (str(live_u[2]) if live_u else None)
                    if eff_u is not None and not _plan_pin_matches(plan, eff_u):
                        ctx.tools._ctx._account_fit_drifted = True
                        ctx.checked_account = None
                        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                    if _has_unsettled_wait(ctx.tools._ctx, role):
                        if eff_u != plan_pin:
                            ctx.tools._ctx._account_fit_drifted = True
                            ctx.checked_account = None
                            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                        bound_u = settings_pin(
                            plan_pin, (*route, plan_pin), restore_none=(False if inherited else True),
                            ignored_slot=carried_ignored_slot(ctx.tools._ctx, role, reconcile=False), acting_pin=True)
                        ctx.checked_account = bound_u
                        return role, bound_u
            try:
                return _ensure_prov_pin(role, account, wrap_none=True, inherited_sup=inherited)
            except _StrictBind as strict_err:
                route_binding(*route, strict_err.args[0], overrides=overrides)
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        except ConnectionUnavailable as error:
            return _handle_bind_send_unavailable(ctx, plan, error, route, checked, carried, follows_role, overridden)


def _handle_bind_send_unavailable(ctx: Any, plan: Any, error: Any, route: Any, checked: Any, carried: Any, follows_role: str, overridden: bool) -> None:
    from ouroboros.compatible_profiles import carry_excluded_pin
    from ouroboros.llm_claudexor_inputs import pending_settlement_or_recovery
    from ouroboros.llm_route_options import followed_route_moved
    from ouroboros.loop_llm_call import _LlmErrorContext, _init_call_round_usage, _record_llm_call_error
    from ouroboros.model_slots import task_model_role
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.observability import new_call_id
    from ouroboros.primary_route_observation import record_round_route_result
    from ouroboros.route_choice import ROUTE_MOVED_WAKE
    from ouroboros.subagent_bootstrap import is_configured_api_child

    role = task_model_role({"model_role": getattr(ctx, "model_role", ""),
                            "task_metadata": getattr(ctx.tools._ctx, "task_metadata", {})}, context_fit_plan=plan)
    episode = getattr(ctx, "transport_continuation", None)
    if episode is not None and getattr(episode, "probe_binding", None):
        episode.continuation_granted = False
        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=error) from error
    active_ignored = getattr(checked, "ignored_slot", ()) or getattr(carried, "ignored_slot", ())
    if followed_route_moved(ctx.tools._ctx, getattr(ctx, "llm", None), ignored_slot=active_ignored, reconcile=False):
        carry_excluded_pin(ctx.tools._ctx, role, route, checked or carried)
        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=error) from error
    if pending_settlement_or_recovery(current_model_wait(), ctx.tools._ctx, role, follows_role or role, route, active_ignored, getattr(ctx, "llm", None), overridden=overridden):
        raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role, cause=error) from error
    round_entry = getattr(ctx, "defer_resource_wait", None) is None
    if round_entry:
        ctx.accumulated_usage.pop("resource_refusal", None)
    ctx.tools._ctx._deferred_resource_refusal = None
    ctx.tools._ctx._usable_main_capture = None
    execution_id, round_id = _init_call_round_usage(ctx.accumulated_usage, ctx.round_idx)
    _record_llm_call_error(error, _LlmErrorContext(
        task_id=ctx.task_id, task_type=ctx.task_type, execution_id=execution_id,
        round_id=round_id, llm_call_id=new_call_id("llm"), round_idx=ctx.round_idx,
        attempt=0, model=ctx.active_model, use_local=bool(ctx.active_use_local),
        request_ref={}, drive_logs=ctx.drive_logs, event_queue=ctx.event_queue,
        accumulated_usage=ctx.accumulated_usage,
        task_attempt=ctx.accumulated_usage.get("_task_attempt"),
        configured_api_child=is_configured_api_child(ctx.tools._ctx),
        model_role=role, round_entry=round_entry,
    ))
    record_round_route_result(ctx, role, accepted=False)
    return None


def refusal_rebind_account(ctx: Any, role: str, plan: Any, account: Any, send_opts: Any, waiter: Any) -> Any:
    """Preserve the failed attempt's actual requested account through a refusal-time fit rebind."""
    if waiter is not None and isinstance(ov := (getattr(waiter, "overrides", None) or {}).get(role), dict) and "model_account_override" in ov:
        return ov["model_account_override"]
    from ouroboros.compatible_profiles import _same_route_dest
    route = (str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False)))
    prov_src = next((p for p in (account, getattr(ctx, "checked_account", None)) if getattr(p, "unsettled_provisional", False)), None)
    failure = (getattr(ctx, "accumulated_usage", None) or {}).get("_last_llm_failure")
    if (isinstance(failure, dict) and failure.get("round") == getattr(ctx, "round_idx", None)
            and (not failure.get("model_role") or failure.get("model_role") == role)
            and _same_route_dest((failure.get("model"), bool(failure.get("use_local"))), route)
            and isinstance(failure.get("requested_profile"), str)):
        rp = failure["requested_profile"].strip()
        return prov_src if (prov_src is not None and str(prov_src) == rp) else rp
    for cand in ((send_opts or {}).get("model_account_override") if isinstance(send_opts, dict) else None, account, getattr(ctx, "checked_account", None)):
        if cand is not None and not getattr(cand, "unresolved_hold", False):
            return cand
    if (role.startswith("fallback:") and plan is not None and hasattr(plan, "account_pin") and plan.account_pin is not None
            and not getattr(plan, "account_pin_unverified", False)
            and (not getattr(plan, "model", "") or _same_route_dest((plan.model, False), route))
            and (not getattr(plan, "model_role", "") or plan.model_role == role)):
        return str(plan.account_pin)
    return None


__all__ = ["LATE_ANSWER_NOTES_NAME", "PREDECESSOR_NOTES_NAME", "WORKING_NOTES_AT_FIELD", "WORKING_NOTES_FIELD",
           "bind_send", "late_answer_notes_message", "predecessor_notes_message", "publish_working_notes",
           "project_main_task_authority", "refusal_rebind_account", "retained_reader",
           "project_helper_predecessor_authority"]
